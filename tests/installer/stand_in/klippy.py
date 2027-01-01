"""Stand-in for the host, for the test of the installer with the real Moonraker.

    python3 klippy.py <socket> <printer.cfg>

It answers on the API socket of the host to what Moonraker asks when it connects, as a printer that is ready, and gives
the sections of printer.cfg as its configuration.
"""

import json
import os
import signal
import socketserver
import sys
import time
from pathlib import Path

from moonraker import LIFETIME, read_config

SOCKET, CONFIG = Path(sys.argv[1]), Path(sys.argv[2])
ENDPOINTS = ['info', 'list_endpoints', 'objects/list', 'objects/query', 'objects/subscribe', 'gcode/subscribe_output']


def read_status():
    return {
        'webhooks': {'state': 'ready', 'state_message': 'Printer is ready'},
        'print_stats': {'state': 'standby'},
        'configfile': {'config': read_config(CONFIG)[0], 'settings': {}, 'warnings': []},
    }


def answer(method, params):
    if method == 'info':
        info = {'state': 'ready', 'state_message': 'Printer is ready', 'process_id': os.getpid()}
        info.update(klipper_path=str(Path(os.environ['HOME']) / 'klipper'), python_path=sys.executable)
        return {**info, 'config_file': str(CONFIG), 'software_version': 'v0.13.0-1-g1234567', 'hostname': 'test'}
    if method == 'list_endpoints':
        return {'endpoints': ENDPOINTS}
    if method == 'objects/list':
        return {'objects': list(read_status())}
    if method in ('objects/query', 'objects/subscribe'):
        status = read_status()
        return {
            'eventtime': time.monotonic(),
            'status': {name: status[name] for name in params['objects'] if name in status},
        }
    return {}


class Connection(socketserver.StreamRequestHandler):
    def handle(self):
        data = b''
        while True:
            chunk = self.request.recv(65536)
            if not chunk:
                return
            *messages, data = (data + chunk).split(b'\x03')
            for request in map(json.loads, messages):
                result = answer(request['method'], request.get('params', {}))
                self.request.sendall(json.dumps({'id': request['id'], 'result': result}).encode() + b'\x03')


signal.alarm(LIFETIME)
SOCKET.unlink(missing_ok=True)
socketserver.ThreadingUnixStreamServer(str(SOCKET), Connection).serve_forever()
