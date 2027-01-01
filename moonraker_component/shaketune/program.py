"""The program of this machine: which file of dist/ it is, whether it is the one that was released, and its start."""

import hashlib
import json
import platform
import subprocess

# The folder of dist/bin that has the program of each processor. install.py has the same table, and a test compares
PROGRAMS = {'aarch64': 'aarch64', 'armv7l': 'armv7', 'armv8l': 'armv7', 'x86_64': 'x86_64'}


class Refusal(Exception):
    """Why no program was started: a code that the page has a sentence for, and the values of this sentence"""

    def __init__(self, code, **values):
        super().__init__(code)
        self.code = code
        self.values = values

    def describe(self):
        return {'code': self.code, 'values': self.values}


def read_version(dist):
    """The version of Shake&Tune that dist/ was built for, or None without built files"""
    try:
        return str(json.loads((dist / 'manifest.json').read_bytes())['version'])
    except (OSError, ValueError, KeyError, TypeError):
        return None


class Program:
    """The program of dist/ for this processor. Its methods read files: they run in a thread, never in the event loop"""

    def __init__(self, dist):
        self.dist = dist
        # What the files were when they were last compared, and whether the program was the one of the manifest
        self.compared = None

    def find(self):
        """The path of the program, once it is the file that the manifest describes"""
        machine = platform.machine()
        manifest = self.dist / 'manifest.json'
        if not manifest.is_file():
            raise Refusal('not_built')
        name = f'bin/{PROGRAMS.get(machine)}/shaketune'
        try:
            state = [
                (status.st_ino, status.st_size, status.st_mtime_ns)
                for status in (manifest.stat(), (self.dist / name).stat())
            ]
        except OSError:
            raise Refusal('no_program', machine=machine) from None
        if self.compared is None or self.compared[0] != state:
            self.compared = (state, self._is_released(manifest, name))
        if not self.compared[1]:
            raise Refusal('program_changed', path=str(self.dist / name))
        return self.dist / name

    def _is_released(self, manifest, name):
        try:
            expected = json.loads(manifest.read_bytes())['files'][name]
            return hashlib.sha256((self.dist / name).read_bytes()).hexdigest() == expected
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def start(self, arguments, stdin):
        """Start the program. Its events come on its output, and nothing ever ends it but itself"""
        path = self.find()
        try:
            return subprocess.Popen([str(path), *arguments], stdin=stdin, stdout=subprocess.PIPE, bufsize=0)
        except OSError:
            raise Refusal('no_program', machine=platform.machine()) from None
