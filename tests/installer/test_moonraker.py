"""The installer with the real Moonraker, started in the temporary home: what it reads from it, the configuration that
it writes for it, and the component that Moonraker loads from the link. Only the restart of the services is played by
the test, as it needs systemd.

    SHAKETUNE_MOONRAKER_DIR=<checkout of Moonraker> pytest tests/installer/test_moonraker.py

The Python that runs the tests needs the requirements of Moonraker.
"""

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from conftest import HERE, V7_UPDATE, write

import install

STUB = 'shaketune/klipper_stub'


class Service:
    """A program that the test starts, stops and restarts as systemd does"""

    def __init__(self, *command):
        self.command = ['timeout', '300', sys.executable, *command]
        self.process = subprocess.Popen(
            self.command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
        )

    def stop(self):
        os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()

    def restart(self):
        self.stop()
        self.__init__(*self.command[3:])


@pytest.fixture
def printer(make_machine, monkeypatch):
    """A printer with version 7 whose Moonraker is the real one, connected to a stand-in for the host"""
    checkout = os.environ.get('SHAKETUNE_MOONRAKER_DIR')
    if checkout is None:
        pytest.skip('SHAKETUNE_MOONRAKER_DIR is not set to a checkout of Moonraker')
    machine = make_machine(start=False)
    shutil.rmtree(machine.home / 'moonraker')
    shutil.copytree(Path(checkout) / 'moonraker', machine.home / 'moonraker/moonraker')
    with socket.socket() as free:
        free.bind(('127.0.0.1', 0))
        machine.port = free.getsockname()[1]
    conf = [
        f'[server]\nhost: 127.0.0.1\nport: {machine.port}\nklippy_uds_address: {machine.data}/comms/klippy.sock\n',
        '[machine]\nprovider: none\n',
        '[update_manager]\nenable_auto_refresh: False\nenable_system_updates: False\n',
        '[announcements]\nenable_moonlight: False\n',
        '[include updates/*.conf]\n',
    ]
    write(machine.conf, '\n'.join(conf))
    write(machine.data / 'config/updates/shaketune.conf', V7_UPDATE.replace('\n', '\r\n'))
    (machine.data / 'logs').mkdir()

    services = {
        'klipper': Service(HERE / 'stand_in/klippy.py', machine.data / 'comms/klippy.sock', machine.printer_cfg),
        'moonraker': Service(machine.home / 'moonraker/moonraker/moonraker.py', '-d', machine.data),
    }
    call = install.call

    def call_with_systemd(sock, method, timeout=15, **params):
        if method == 'machine.services.restart':
            services[params['service']].restart()
            return 'ok'
        result = call(sock, method, timeout, **params)
        if method == 'machine.system_info':
            result['system_info']['available_services'] = list(services)
        return result

    try:
        deadline = time.monotonic() + 60
        while (install.try_call(machine.sock, 'printer.info') or {}).get('state') != 'ready':
            assert time.monotonic() < deadline, (machine.data / 'logs/moonraker.log').read_text()[-3000:]
            time.sleep(0.2)
        assert install.detect(machine.home)['units'] is None
        monkeypatch.setattr(install, 'call', call_with_systemd)
        yield machine
    finally:
        for service in services.values():
            service.stop()


def get(machine, path):
    try:
        return urllib.request.urlopen(f'http://127.0.0.1:{machine.port}{path}', timeout=10).status
    except urllib.error.HTTPError as error:
        return error.code


def test_what_the_installer_reads_from_moonraker(printer):
    found = install.detect(printer.home)

    assert found['components'] == printer.home / 'moonraker/moonraker/components'
    assert found['main_conf'] == printer.conf
    assert list(found['conf']) == [printer.conf, printer.data / 'config/updates/shaketune.conf']
    assert found['units'] == {'moonraker': 'moonraker', 'klipper': 'klipper'}
    assert found['running'] is None
    assert found['klipper']['state'] == 'ready' and found['klipper']['section'] and not found['klipper']['printing']
    assert found['klipper']['callers'] == ['gcode_macro CHECK_BELTS']
    assert found['klipper']['link'] == printer.klippy / 'extras/shaketune'
    # The socket asks for no login, and the http API of this Moonraker does
    assert get(printer, '/server/info') == 401


def test_to_version_8_and_back_with_the_real_moonraker(printer):
    before = {path: path.read_bytes() for path in install.detect(printer.home)['conf']}

    code, text = printer.install('--yes')

    assert code == 0, text
    info = install.call(printer.sock, 'server.info')
    assert 'shaketune' in info['components'] and info['failed_components'] == []
    assert not [warning for warning in info['warnings'] if 'shaketune' in warning.lower()]
    assert install.call(printer.sock, 'server.shaketune.propose') == {'version': '8.0.0'}
    assert get(printer, '/server/shaketune/') == 200 and get(printer, '/server/shaketune/propose') == 401
    assert os.path.realpath(printer.klippy / 'extras/shaketune') == str(printer.home / STUB)

    # Moonraker accepts the folder as a git repository that it can update, on the branch that was asked
    deadline = time.monotonic() + 60
    while 'shaketune' not in install.call(printer.sock, 'machine.update.status')['version_info']:
        assert time.monotonic() < deadline
        time.sleep(0.5)
    update = install.call(printer.sock, 'machine.update.status')['version_info']['shaketune']
    assert (update['is_valid'], update['branch'], update['detected_type']) == (True, 'stable', 'git_repo'), update

    code, text = printer.install('--back-to-v7', '--yes')

    assert code == 0, text
    assert {path: path.read_bytes() for path in before} == before
    assert 'shaketune' not in install.call(printer.sock, 'server.info')['components']
    assert get(printer, '/server/shaketune/') != 200
    assert os.readlink(printer.klippy / 'extras/shaketune') == '../../../klippain_shaketune/shaketune'
    assert not (printer.home / 'shaketune').exists() and not os.path.lexists(
        printer.home / 'moonraker/moonraker/components/shaketune'
    )
