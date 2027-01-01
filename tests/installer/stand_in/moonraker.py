"""Stand-in for Moonraker and for the host, for the tests of the installer.

    python3 <home>/moonraker/moonraker/moonraker.py -d <data folder> [-c <moonraker.conf>]

It answers on the unix socket of Moonraker to the requests that the installer makes, and serves the page over http. What
it says comes from the files of the home folder, read as the real programs read them: the host is "ready" only when a
module answers to each [shaketune] section, and the component is loaded only when moonraker.conf and the link of the
component say so. A restart reads them again; for Moonraker it is a new process. <home>/.stand-in/world.json changes
its behaviour during a test:

    port                  of the page
    print                 state of the print: "standby", "printing" or "paused"
    moonraker_version
    services              false when Moonraker cannot restart the services
    klipper_error         message of the error that the host gets at its next start
    klipper_start_time    seconds that the host takes to be ready
    configuration         false when the host does not give its configuration
"""

import http.server
import json
import os
import re
import signal
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

HOME = Path(os.environ['HOME'])
DATA = Path(sys.argv[sys.argv.index('-d') + 1]) if '-d' in sys.argv else None
CONF = (
    Path(sys.argv[sys.argv.index('-c') + 1]).expanduser()
    if '-c' in sys.argv
    else DATA and DATA / 'config/moonraker.conf'
)
STATE = HOME / '.stand-in'
LIFETIME = 600  # seconds: a stand-in that a test forgot stops by itself


def read_world():
    return json.loads((STATE / 'world.json').read_text())


def note(event):
    with open(STATE / 'events.log', 'a') as file:
        file.write(event + '\n')


def read_config(path):
    """The sections of a configuration file and of the files that it includes, with their options"""
    sections, files = {}, [path]
    name = None
    for line in path.read_text(errors='replace').splitlines():
        header = re.match(r'\[([^\]]+)\]', line)
        option = re.match(r'(\w+)\s*[:=]\s*(.*)', line)
        if header and header.group(1).startswith('include '):
            for included in sorted(path.parent.glob(header.group(1).split(None, 1)[1])):
                more_sections, more_files = read_config(included)
                sections.update(more_sections)
                files += more_files
        elif header:
            name = header.group(1)
            sections[name] = {}
        elif option and name:
            sections[name][option.group(1)] = option.group(2)
        elif line.startswith((' ', '\t')) and name and sections[name]:
            sections[name][list(sections[name])[-1]] += '\n' + line.strip()
    return sections, files


def start_klipper():
    """What the host says after it read its configuration"""
    world = read_world()
    klippy = HOME / 'klipper/klippy'
    modules = [
        folder / 'shaketune' for folder in (klippy / 'extras', klippy / 'plugins') if (folder / 'shaketune').exists()
    ]
    state = {'state': 'ready', 'message': 'Printer is ready', 'module': None}
    if world.get('klipper_error'):
        state.update(state='error', message=world['klipper_error'])
    elif len(modules) > 1:
        state.update(state='error', message="Module 'shaketune' found in both extras and plugins!")
    elif 'shaketune' in read_config(DATA / 'config/printer.cfg')[0]:
        if modules and (modules[0] / '__init__.py').is_file():
            state['module'] = os.path.realpath(modules[0])
        else:
            state.update(state='error', message="Section 'shaketune' is not a valid config section")
    state['ready_at'] = time.time() + world.get('klipper_start_time', 0)
    (STATE / 'klipper.json').write_text(json.dumps(state))
    note(f'klipper started: {state["state"]} {state["module"]}')


def read_klipper():
    state = json.loads((STATE / 'klipper.json').read_text())
    if time.time() < state['ready_at']:
        state.update(state='startup', message='Printer is not ready')
    return state


class Moonraker:
    def __init__(self):
        self.sections, files = read_config(CONF)
        self.files = [{'filename': str(file.relative_to(CONF.parent)), 'sections': []} for file in files]
        component = Path(__file__).parent / 'components/shaketune'
        self.version = None
        if 'shaketune' in self.sections and (component / '__init__.py').is_file():
            manifest = Path(os.path.realpath(component)).parent.parent / 'dist/manifest.json'
            self.version = json.loads(manifest.read_text())['version']
        note(f'moonraker started: {self.version}')

    def answer(self, method, params):
        world = read_world()
        klipper = read_klipper()
        if method == 'server.info':
            loaded = ['shaketune'] if self.version else []
            failed = ['shaketune'] if 'shaketune' in self.sections and not self.version else []
            version = world.get('moonraker_version', 'v0.9.3-0-g1234567')
            return {'components': ['machine', *loaded], 'failed_components': failed, 'moonraker_version': version}
        if method == 'server.config':
            return {'config': {'server': {'host': '0.0.0.0', 'port': world['port']}}, 'files': self.files}
        if method == 'machine.system_info':
            services = ['klipper', 'moonraker'] if world.get('services', True) else []
            units = {'moonraker': 'moonraker', 'klipper': 'klipper'}
            return {'system_info': {'available_services': services, 'instance_ids': units}}
        if method == 'printer.info':
            path = str(HOME / 'klipper')
            return {'state': klipper['state'], 'state_message': klipper['message'], 'klipper_path': path}
        if method == 'printer.objects.query':
            status = {'print_stats': {'state': world.get('print', 'standby')}}
            if world.get('configuration', True):
                status['configfile'] = {'config': read_config(DATA / 'config/printer.cfg')[0]}
            return {'status': {name: status[name] for name in params['objects'] if name in status}}
        if method == 'server.shaketune.propose' and self.version:
            return {'version': self.version}
        if method == 'machine.services.restart' and params['service'] == 'klipper':
            start_klipper()
            return 'ok'
        if method == 'machine.services.restart' and params['service'] == 'moonraker':
            threading.Thread(target=restart_moonraker).start()
            return 'ok'
        raise LookupError('Method not found')


class Connection(socketserver.StreamRequestHandler):
    def handle(self):
        data = b''
        while b'\x03' not in data:
            chunk = self.request.recv(65536)
            if not chunk:
                return
            data += chunk
        request = json.loads(data.split(b'\x03')[0])
        # As the real one, which also sends to each client what it tells to all of them
        self.request.sendall(json.dumps({'jsonrpc': '2.0', 'method': 'notify_proc_stat_update'}).encode() + b'\x03')
        try:
            answer = {'result': moonraker.answer(request['method'], request.get('params', {}))}
        except LookupError as error:
            answer = {'error': {'code': -32601, 'message': str(error)}}
        self.request.sendall(json.dumps({'jsonrpc': '2.0', 'id': request['id'], **answer}).encode() + b'\x03')


class Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        found = self.path == '/server/shaketune/' and moonraker.version
        self.send_response(200 if found else 404)
        self.end_headers()

    def log_message(self, *arguments):
        pass


def restart_moonraker():
    """A new process takes the place of this one, as a restart of the service does"""
    time.sleep(0.1)
    rpc_server.server_close()
    page_server.server_close()
    os.unlink(DATA / 'comms/moonraker.sock')
    subprocess.Popen([sys.executable, *sys.argv])
    os._exit(0)


if __name__ == '__main__':
    signal.alarm(LIFETIME)
    (STATE / 'moonraker.pid').write_text(str(os.getpid()))
    if not (STATE / 'klipper.json').exists():
        start_klipper()
    moonraker = Moonraker()
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    page_server = socketserver.ThreadingTCPServer(('127.0.0.1', read_world()['port']), Page)
    threading.Thread(target=page_server.serve_forever, daemon=True).start()
    (DATA / 'comms/moonraker.sock').unlink(missing_ok=True)
    rpc_server = socketserver.ThreadingUnixStreamServer(str(DATA / 'comms/moonraker.sock'), Connection)
    rpc_server.serve_forever()
