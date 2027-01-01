"""A complete printer in a temporary home folder: the files of Klipper, Moonraker and Shake&Tune 7 that the installer
reads and changes, real git repositories, and the stand-in for Moonraker and the host. Nothing of the real home folder
is used: HOME is the temporary one, also for the programs that the tests start."""

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import dist
import pytest

import install

HERE = Path(__file__).parent
REPOSITORY = HERE.parent.parent
REAL_HOME = Path.home()
OUR_NAMES = ('shaketune', 'shaketune.new', '.shaketune-install')
# Not compared between two states of a home: what the stand-in and the installer keep for themselves
NOT_COMPARED = ('.stand-in', '.shaketune-install', 'comms', '__pycache__')
DATE = re.compile(r'\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(-\d+)?')

PRINTER_CFG = """[printer]
kinematics: corexy

[resonance_tester]
accel_chip: adxl345

[gcode_macro CHECK_BELTS]
gcode:
    G28
    COMPARE_BELTS_RESPONSES FREQ_END=150
"""
MOONRAKER_CONF = """[server]
host: 0.0.0.0

[update_manager]
channel: dev
"""
# As the installer of version 7 wrote it
V7_UPDATE = """
## Klippain Shake&Tune automatic update management
[update_manager Klippain-ShakeTune]
type: git_repo
origin: https://github.com/Frix-x/klippain-shaketune.git
path: ~/klippain_shaketune
virtualenv: ~/klippy-env
requirements: requirements.txt
system_dependencies: system-dependencies.json
primary_branch: main
managed_services: klipper
"""


def git(folder, *arguments):
    return subprocess.run(
        ['git', '-C', folder, *arguments], check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()


def write(path, text, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)


def release(origin, version):
    """Commit in the repository what a release branch has for the installer, with stand-ins for the built files"""
    shutil.copytree(REPOSITORY / 'klipper_stub', origin / 'klipper_stub', dirs_exist_ok=True)
    ignored = shutil.ignore_patterns('__pycache__')
    shutil.copytree(
        REPOSITORY / 'moonraker_component', origin / 'moonraker_component', ignore=ignored, dirs_exist_ok=True
    )
    write(origin / 'web/index.html', 'Shake&Tune\n')
    shutil.copy(REPOSITORY / 'install.py', origin / 'install.py')
    for processor in set(install.PROGRAMS.values()):
        write(origin / 'dist/bin' / processor / 'shaketune', '#!/bin/sh\necho \'{"event": "version"}\'\n', 0o755)
    dist.write_manifest(origin / 'dist', version, {})
    git(origin, 'add', '--all')
    git(origin, 'commit', '--quiet', '--message', f'Release {version}')


@pytest.fixture(scope='session')
def templates(tmp_path_factory):
    """The repository of Shake&Tune, with its branches, and a folder of version 7"""
    folder = tmp_path_factory.mktemp('templates')
    identity = {'GIT_AUTHOR_NAME': 'Test', 'GIT_AUTHOR_EMAIL': 'test@example.org', 'GIT_CONFIG_GLOBAL': os.devnull}
    identity.update(GIT_COMMITTER_NAME='Test', GIT_COMMITTER_EMAIL='test@example.org', GIT_CONFIG_NOSYSTEM='1')
    os.environ.update(identity)

    origin = folder / 'origin'
    origin.mkdir()
    git(origin, 'init', '--quiet', '--initial-branch', 'stable')
    release(origin, '8.0.0')
    git(origin, 'checkout', '--quiet', '-b', 'beta')
    release(origin, '8.1.0-beta1')
    git(origin, 'checkout', '--quiet', 'stable')

    v7 = folder / 'klippain_shaketune'
    write(v7 / 'shaketune/__init__.py', '# Shake&Tune 7\n')
    git(v7, 'init', '--quiet', '--initial-branch', 'main')
    git(v7, 'add', '--all')
    git(v7, 'commit', '--quiet', '--message', 'Version 7.1.0')
    git(v7, 'tag', 'v7.1.0')
    return folder


class Machine:
    def __init__(self, templates, root, v7='extras', section=True, kalico=False, printers=1):
        self.root = root
        self.home = root / 'home'
        self.data = self.home / 'printer_data'
        self.origin = root / 'origin'
        self.first = None
        self.klippy = self.home / 'klipper/klippy'
        self.components = self.home / 'moonraker/moonraker/components'
        self.conf = self.data / 'config/moonraker.conf'
        self.printer_cfg = self.data / 'config/printer.cfg'
        shutil.copytree(templates / 'origin', self.origin)

        for folder in (self.data / 'comms', self.klippy / 'extras', self.components, self.home / '.stand-in'):
            folder.mkdir(parents=True)
        if kalico:
            (self.klippy / 'plugins').mkdir()
        shutil.copy(HERE / 'stand_in/moonraker.py', self.components.parent / 'moonraker.py')
        write(self.printer_cfg, PRINTER_CFG + ('\n[shaketune]\nresult_folder: ~/results\n' if v7 and section else ''))
        write(self.conf, MOONRAKER_CONF + (V7_UPDATE if v7 else ''))
        if v7:
            shutil.copytree(templates / 'klippain_shaketune', self.home / 'klippain_shaketune')
            # A relative link, as "ln -frsn" of the installer of version 7 made it
            (self.klippy / v7 / 'shaketune').symlink_to('../../../klippain_shaketune/shaketune')
        for number in range(2, printers + 1):
            write(self.home / f'printer_{number}_data/config/moonraker.conf', MOONRAKER_CONF)
            write(self.home / f'printer_{number}_data/comms/moonraker.sock', '')
        with socket.socket() as free:
            free.bind(('127.0.0.1', 0))
            self.world(port=free.getsockname()[1])

    @property
    def sock(self):
        return self.data / 'comms/moonraker.sock'

    def world(self, **changes):
        """Change how the stand-in behaves"""
        path = self.home / '.stand-in/world.json'
        path.write_text(json.dumps({**(json.loads(path.read_text()) if path.exists() else {}), **changes}))

    def start(self, *arguments):
        command = [sys.executable, self.components.parent / 'moonraker.py', '-d', self.data, *arguments]
        self.first = subprocess.Popen(command, cwd=self.home)
        self.wait_for_moonraker()
        return self

    def wait_for_moonraker(self):
        deadline = time.monotonic() + 20
        while install.try_call(self.sock, 'server.info') is None:
            assert time.monotonic() < deadline, 'the stand-in does not answer'
            time.sleep(0.05)

    def stop(self):
        # After a restart the stand-in is another process than the one started here
        pid_file = self.home / '.stand-in/moonraker.pid'
        if self.first is not None:
            for pid in {self.first.pid, int(pid_file.read_text())}:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            self.first.wait()

    def events(self):
        log = self.home / '.stand-in/events.log'
        return log.read_text().splitlines() if log.exists() else []

    def snapshot(self, folder=None):
        """Every file, folder and link of the home, to compare two of its states"""
        state = {}
        for path in sorted((folder or self.home).rglob('*')):
            name = str(path.relative_to(self.home))
            if any(part in NOT_COMPARED for part in path.parts) or path.is_socket():
                continue
            if path.is_symlink():
                state[name] = f'link to {os.readlink(path)}'
            elif path.is_dir():
                state[name] = 'folder'
            else:
                state[name] = f'{oct(path.stat().st_mode)} {hashlib.sha256(path.read_bytes()).hexdigest()}'
        return state

    def install(self, *arguments):
        """Run the installer inside the test. Returns its exit code and what it showed, without the dates"""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = install.main(list(arguments))
        return code, DATE.sub('<date>', output.getvalue())

    def install_as_program(self, *arguments, **options):
        """Run the installer as users do, with no terminal"""
        command = [sys.executable, REPOSITORY / 'install.py', *arguments]
        options = {'stdout': subprocess.PIPE, 'stderr': subprocess.STDOUT, 'text': True, 'timeout': 120, **options}
        return subprocess.run(command, cwd=self.root, start_new_session=True, **options)

    def open_journals(self):
        return [
            run for run in (self.home / '.shaketune-install').glob('*') if install.find_open_journal(self.home) == run
        ]


def pytest_addoption(parser):
    parser.addoption('--write-screens', action='store_true', help='write the expected screens of the installer again')


@pytest.fixture
def check_screen(request):
    """Compare what the installer showed with the stored screen of this name"""

    def check(name, text):
        path = HERE / 'screens' / f'{name}.txt'
        if request.config.getoption('--write-screens'):
            path.write_text(text)
        assert text == path.read_text(), f'the screen changed: check it, then run pytest with --write-screens ({path})'

    return check


@pytest.fixture(autouse=True)
def real_home_is_never_touched():
    before = {name for name in OUR_NAMES if os.path.lexists(REAL_HOME / name)}
    yield
    assert {name for name in OUR_NAMES if os.path.lexists(REAL_HOME / name)} == before


@pytest.fixture
def make_machine(templates, monkeypatch):
    """Build a printer in a temporary home, which becomes the home of this test and of the programs that it starts"""
    machines = []
    # A short path, as the path of a unix socket is limited to about a hundred characters
    root = Path(tempfile.mkdtemp(prefix='st-'))

    def make(start=True, **options):
        machine = Machine(templates, root, **options)
        machines.append(machine)
        monkeypatch.setenv('HOME', str(machine.home))
        # git takes the repository of the test when it is asked for the one of GitHub: no test uses the network
        monkeypatch.setenv('GIT_CONFIG_COUNT', '1')
        monkeypatch.setenv('GIT_CONFIG_KEY_0', f'url.{machine.origin}.insteadOf')
        monkeypatch.setenv('GIT_CONFIG_VALUE_0', install.ORIGIN)
        return machine.start() if start else machine

    try:
        yield make
    finally:
        for machine in machines:
            machine.stop()
        shutil.rmtree(root)


@pytest.fixture
def machine(make_machine):
    """A printer with Shake&Tune 7, as its installer left it"""
    return make_machine()
