"""Tells which checks a change needs, from the files that it touches.

    python3 tools/changed_parts.py [<base commit> <head commit>]

It prints one line "<part>=true" or "<part>=false" for each part, in the format of the outputs of a GitHub job.
Without commits, every part is checked.
"""

import re
import subprocess
import sys

# For each part, the paths that can change its result, as a regular expression matched at their start
PARTS = {
    'core': r'core/|docs/issues/',
    'host': r'tests/host/|klipper_stub/|core/crates/(runner|cli)/',
    'installer': r'install\.py$|klipper_stub/|moonraker_component/|tests/installer/|tools/dist\.py$|pyproject\.toml$',
    'component': r'moonraker_component/|tests/component/|core/crates/(runner|cli)/|(install|tools/dist)\.py$',
    'tools': r'tools/|tests/tools/|pyproject\.toml$|.*\.py$',
    'documents': r'docs/|.*\.md$',
    'page': r'web/|docs/|core/|tools/(dist|result_types)\.py$',
    'references': r'tools/(references|compare|v7)\.py$|core/crates/core/tests/references/',
    'dist': r'tools/(dist|notices)\.py$|core/Cargo\.|core/\.cargo/|core/crates/wasm/|core/rust-toolchain\.toml$',
    'dependencies': r'core/Cargo\.lock$|core/deny\.toml$',
}
# A change of the checks themselves can break any of them
EVERYTHING = r'\.github/workflows/|tools/changed_parts\.py$'


def find_parts(files):
    everything = files is None or any(re.match(EVERYTHING, name) for name in files)
    return {part: everything or any(re.match(paths, name) for name in files) for part, paths in PARTS.items()}


def main():
    files = None
    if len(sys.argv) == 3:
        command = ['git', 'diff', '--name-only', f'{sys.argv[1]}...{sys.argv[2]}']
        files = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout.splitlines()
    for part, is_changed in find_parts(files).items():
        print(f'{part}={str(is_changed).lower()}')


if __name__ == '__main__':
    main()
