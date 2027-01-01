"""Gives the Python code of Shake&Tune 7.1 to the tools that compare the core with it.

The core must give the same results as this code, which is no longer on this branch. It is taken from a commit of the
history of the repository. Run as a program, this file prints the Python packages that this code needs:

    pip install -r <(python3 tools/v7.py)
"""

import atexit
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
# Version 7.1.0, with the correction of the resonances above the graph
COMMIT = '0ebf13e09379450b8459f1a1cecee59532b75438'


def read_git(*arguments):
    result = subprocess.run(['git', '-C', REPOSITORY, *arguments], capture_output=True)
    if result.returncode:
        raise SystemExit(
            f'The commit of version 7.1 cannot be read: {result.stderr.decode().strip()}\n'
            f'In a partial copy of the repository, run first: git fetch origin {COMMIT}'
        )
    return result.stdout


# Make "import shaketune" give the code of version 7.1, from a folder deleted when the program ends
def load():
    folder = tempfile.mkdtemp(prefix='shaketune-v7-')
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(read_git('archive', COMMIT, 'shaketune'))) as archive:
        archive.extractall(folder, filter='data')
    sys.path.insert(0, folder)
    sys.dont_write_bytecode = True


if __name__ == '__main__':
    sys.stdout.write(read_git('show', f'{COMMIT}:requirements.txt').decode())
