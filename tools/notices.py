"""Writes the licences of the crates that the programs of Shake&Tune contain.

    python3 tools/notices.py <file to write>

The crates only used to build the programs or to test them are left out.
"""

import json
import subprocess
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent / 'core'
NAME = 'THIRD-PARTY.md'
# The built packages, with the platforms they are built for
SHIPPED = {
    'shaketune-cli': ('aarch64-unknown-linux-musl', 'armv7-unknown-linux-musleabihf', 'x86_64-unknown-linux-musl'),
    'shaketune-wasm': ('wasm32-unknown-unknown',),
}
LICENCE_FILES = ('LICENSE', 'LICENCE', 'COPYING', 'NOTICE', 'UNLICENSE')
HEADER = """# Third-party software in Shake&Tune

The programs in `bin/` and the WebAssembly module in `wasm/` contain the code of the following projects. Shake&Tune
itself is under the GNU General Public License, version 3.

They also contain the standard library of Rust (MIT OR Apache-2.0, https://github.com/rust-lang/rust). The programs in
`bin/` contain the musl C library (MIT, https://musl.libc.org), copyright 2005-2020 Rich Felker and others.
"""


def read_metadata(platform):
    command = ['cargo', 'metadata', '--locked', '--format-version', '1', '--filter-platform', platform]
    return json.loads(subprocess.run(command, cwd=CORE, check=True, stdout=subprocess.PIPE).stdout)


# Third-party packages that end in the build of a package. A procedural macro only runs in the compiler
def find_shipped(metadata, root):
    packages = {package['id']: package for package in metadata['packages']}
    nodes = {node['id']: node for node in metadata['resolve']['nodes']}
    todo = [identifier for identifier, package in packages.items() if package['name'] == root]
    shipped = {}
    while todo:
        identifier = todo.pop()
        package = packages[identifier]
        if identifier in shipped or any('proc-macro' in target['kind'] for target in package['targets']):
            continue
        shipped[identifier] = package
        for dependency in nodes[identifier]['deps']:
            if any(kind['kind'] is None for kind in dependency['dep_kinds']):
                todo.append(dependency['pkg'])
    return [package for package in shipped.values() if package['source'] is not None]


def read_licences(package):
    folder = Path(package['manifest_path']).parent
    files = [
        path for path in sorted(folder.iterdir()) if path.is_file() and path.name.upper().startswith(LICENCE_FILES)
    ]
    return {path.name: path.read_text(errors='replace').strip() for path in files}


# The same text, such as the Apache licence, is written once for all the crates that have it
def render(packages, licences):
    lines = [HEADER, '| Crate | Version | Licence | Source |', '|---|---|---|---|']
    users = {}
    for package in packages:
        name = package['name']
        if not package['license'] or not licences[name]:
            raise SystemExit(f'{name} {package["version"]} has no licence that can be copied: check it by hand')
        lines.append(f'| {name} | {package["version"]} | {package["license"]} | {package["repository"] or ""} |')
        for filename, text in licences[name].items():
            users.setdefault(text, []).append(f'{name} ({filename})')
    for text, names in users.items():
        lines += ['', f'## {", ".join(names)}', '', '```text', text, '```']
    return '\n'.join(lines) + '\n'


def write(path):
    packages = {}
    for root, platforms in SHIPPED.items():
        for platform in platforms:
            for package in find_shipped(read_metadata(platform), root):
                packages[package['name'], package['version']] = package
    packages = [packages[key] for key in sorted(packages)]
    path.write_text(render(packages, {package['name']: read_licences(package) for package in packages}))


if __name__ == '__main__':
    write(Path(sys.argv[1]))
