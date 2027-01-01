"""The real Moonraker in a temporary folder, with the component linked in it as the installer does, inside the folder of
a release made for the test: a page, built files and a stand-in for the program (fake_program.py).

    SHAKETUNE_MOONRAKER_DIR=<checkout of Moonraker> pytest tests/component

The Python that runs the tests needs the requirements of Moonraker. Nothing of the real home folder is used, and every
program that a test starts ends by itself after a few minutes.
"""

import contextlib
import gzip
import http.client
import importlib.util
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import dist

import install

HERE = Path(__file__).parent
REPOSITORY = HERE.parent.parent
COMPONENT = REPOSITORY / 'moonraker_component/shaketune'
PROCESSOR = install.PROGRAMS.get(platform.machine())
SECRET = 'nobody may read this'


def load_program_module():
    """program.py of the component, which needs nothing of Moonraker"""
    spec = importlib.util.spec_from_file_location('shaketune_program', COMPONENT / 'program.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def wait_for(condition, seconds=30, what='what the test waits for'):
    deadline = time.monotonic() + seconds
    while True:
        value = condition()
        if value:
            return value
        assert time.monotonic() < deadline, f'{what} did not come in {seconds} s'
        time.sleep(0.05)


def is_alive(pid):
    try:
        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    # A process that ended and that its parent did not read yet is not alive
    return state != 'Z'


class Refused(Exception):
    def __init__(self, error):
        super().__init__(str(error))
        self.code, self.message = error['code'], error['message']


class Client:
    """A client on the unix socket of Moonraker, which asks for no login. It keeps the events that it is notified of"""

    def __init__(self, sock):
        self.connection = socket.socket(socket.AF_UNIX)
        self.connection.settimeout(30)
        self.connection.connect(str(sock))
        self.received = b''
        self.notified = []
        self.requests = 0
        self.answers = {}

    def close(self):
        self.connection.close()

    def _read_message(self, timeout):
        self.connection.settimeout(timeout)
        while b'\x03' not in self.received:
            data = self.connection.recv(65536)
            if not data:
                raise ConnectionError('Moonraker closed the connection')
            self.received += data
        message, self.received = self.received.split(b'\x03', 1)
        message = json.loads(message)
        if message.get('method') == 'notify_shaketune':
            self.notified += message['params']
        elif 'id' in message:
            self.answers[message['id']] = message

    def send(self, method, **params):
        """Send a request without waiting for its answer, and give its id"""
        self.requests += 1
        request = {'jsonrpc': '2.0', 'method': method, 'params': params, 'id': self.requests}
        self.connection.sendall(json.dumps(request).encode() + b'\x03')
        return self.requests

    def answer(self, request):
        while request not in self.answers:
            self._read_message(30)
        answer = self.answers.pop(request)
        if 'error' in answer:
            raise Refused(answer['error'])
        return answer['result']

    def call(self, method, **params):
        return self.answer(self.send(method, **params))

    def listen(self, seconds):
        """Read what Moonraker sends for this time"""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            with contextlib.suppress(socket.timeout):
                self._read_message(max(deadline - time.monotonic(), 0.01))

    def events(self, run, until=None, seconds=30):
        """The events of a run, once the awaited one came: by default its last one, which the component adds"""
        until = until or (lambda event: event['event'] == 'end')
        deadline = time.monotonic() + seconds
        while True:
            events = [notification['event'] for notification in self.notified if notification['run'] == run]
            if any(until(event) for event in events):
                return events
            assert time.monotonic() < deadline, f'the awaited event did not come in {seconds} s: {events}'
            with contextlib.suppress(socket.timeout):
                self._read_message(1)


class Printer:
    def __init__(self, checkout, program=None, route_prefix=None):
        # A short path, as the path of a unix socket is limited to about a hundred characters
        self.root = Path(tempfile.mkdtemp(prefix='st-'))
        self.release = self.root / 'shaketune'
        self.data = self.root / 'printer_data'
        self.sock = self.data / 'comms/moonraker.sock'
        self.journal = self.data / 'misc/shaketune.journal'
        self.program = self.release / 'dist/bin' / PROCESSOR / 'shaketune'
        self.process = None
        self.clients = []

        shutil.copytree(Path(checkout) / 'moonraker', self.root / 'moonraker/moonraker')
        ignored = shutil.ignore_patterns('__pycache__')
        shutil.copytree(COMPONENT, self.release / 'moonraker_component/shaketune', ignore=ignored)
        (self.root / 'moonraker/moonraker/components/shaketune').symlink_to(
            self.release / 'moonraker_component/shaketune'
        )
        self.write('web/index.html', '<!doctype html><title>Shake&Tune</title><script type="module" src="main.js">')
        self.write('web/main.js', 'import "./app/store.mjs";\n')
        self.write('web/app/store.mjs', 'export const store = {};\n')
        self.write('web/style/tokens.css', ':root { --ink: #111; }\n')
        self.write('docs/issues/two_peaks.md', 'title: Two peaks\n')
        self.write('docs/images/banner.png', b'\x89PNG\r\n\x1a\n')
        self.write('dist/wasm/shaketune_wasm.js', 'export default function init() {}\n')
        # Larger than what is read from the disk at once, and not made smaller by its compression
        module = b'\0asm' + os.urandom(600_000)
        self.write('dist/wasm/shaketune_wasm_bg.wasm', module)
        self.write('dist/wasm/shaketune_wasm_bg.wasm.gz', gzip.compress(module, mtime=0))
        self.write('secret.txt', SECRET, folder=self.root)
        (self.release / 'web/outside.txt').symlink_to(self.root / 'secret.txt')
        (self.release / 'web/inside.js').symlink_to('main.js')
        if program is None:
            self.write(
                f'dist/bin/{PROCESSOR}/shaketune', f'#!{sys.executable}\n{(HERE / "fake_program.py").read_text()}'
            )
        else:
            self.program.parent.mkdir(parents=True)
            shutil.copy(program, self.program)
        self.program.chmod(0o755)
        dist.write_manifest(self.release / 'dist', '8.0.0', {})

        with socket.socket() as free:
            free.bind(('127.0.0.1', 0))
            self.port = free.getsockname()[1]
        conf = [
            f'[server]\nhost: 127.0.0.1\nport: {self.port}\nklippy_uds_address: {self.data}/comms/klippy.sock\n'
            + (f'route_prefix: {route_prefix}\n' if route_prefix else ''),
            '[machine]\nprovider: none\n',
            '[shaketune]\n',
        ]
        self.write('config/moonraker.conf', '\n'.join(conf), folder=self.data)
        (self.data / 'logs').mkdir()

    def write(self, name, content, folder=None):
        path = (folder or self.release) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)
        return path

    def start(self):
        # `timeout` ends Moonraker when the tests are killed. Its own end by a signal goes to the whole group, as
        # systemd does when it stops a service
        command = ['timeout', '600', sys.executable, self.root / 'moonraker/moonraker/moonraker.py', '-d', self.data]
        self.process = subprocess.Popen(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
        )
        wait_for(lambda: install.try_call(self.sock, 'server.info'), 60, f'Moonraker ({self.log()[-3000:]})')
        return self

    def log(self):
        path = self.data / 'logs/moonraker.log'
        return path.read_text() if path.exists() else ''

    @property
    def moonraker_pid(self):
        return install.server_process(self.sock)[0]

    def close_clients(self):
        for client in self.clients:
            client.close()
        self.clients.clear()

    def stop(self):
        self.close_clients()
        if self.process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        for entry in self.fake_log():
            with contextlib.suppress(ProcessLookupError):
                os.kill(entry['pid'], signal.SIGKILL)
        shutil.rmtree(self.root)

    def client(self):
        self.clients.append(Client(self.sock))
        return self.clients[-1]

    def get(self, path, **headers):
        """An http request with the path as it is given: nothing is cleaned in it"""
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        try:
            connection.putrequest('GET', path, skip_accept_encoding=True)
            for name, value in headers.items():
                connection.putheader(name.replace('_', '-'), value)
            connection.endheaders()
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def fake_log(self, what=None):
        path = self.data / 'fake.log'
        entries = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [entry for entry in entries if what in (None, entry['what'])]

    def set_world(self, **world):
        (self.data / 'fake.json').write_text(json.dumps(world))
