"""Builds dist/, the folder of built files that the branches of the users have and that `next` does not have.

    python3 tools/dist.py --version 8.0.0 [--output dist] [--reuse <dist folder of the previous release>]
    python3 tools/dist.py --wasm                the core for the page only, to work on the page

It needs rustup and Node.js. Nothing is built when the previous release was made from the same files of core/: its programs are
copied, so that they only change when the core changes.

    bin/<aarch64|armv7|x86_64>/shaketune    the program, for each processor
    wasm/                                   the core for the page, and its .wasm file compressed as .gz
    THIRD-PARTY.md                          licences of what the programs contain
    manifest.json                           versions, and the SHA-256 of each file
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import notices

REPOSITORY = Path(__file__).resolve().parent.parent
CORE = REPOSITORY / 'core'
PROGRAMS = {
    'aarch64': 'aarch64-unknown-linux-musl',
    'armv7': 'armv7-unknown-linux-musleabihf',
    'x86_64': 'x86_64-unknown-linux-musl',
}
WASM_TARGET = 'wasm32-unknown-unknown'
BUILT_FOLDERS = ('bin', 'wasm')
# Folders of this computer, and the names that the built files have for them: the same sources then give the same files
# on every computer, and nothing tells where they were built
CARGO_HOME = Path(os.environ.get('CARGO_HOME') or Path.home() / '.cargo')
NEUTRAL_FOLDERS = {CARGO_HOME.resolve(): '/cargo', CORE: '/core'}


def run(*command, capture=False):
    flags = '\x1f'.join(f'--remap-path-prefix={folder}={name}' for folder, name in NEUTRAL_FOLDERS.items())
    environment = {**os.environ, 'CARGO_ENCODED_RUSTFLAGS': flags}
    output = subprocess.PIPE if capture else None
    return subprocess.run(command, cwd=CORE, check=True, stdout=output, text=True, env=environment).stdout


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Everything that can change a built file is in core/: the code, the versions of the crates and of the toolchain
def hash_sources():
    names = run('git', 'ls-files', '-z', capture=True).split('\0')
    digest = hashlib.sha256()
    for name in sorted(filter(None, names)):
        digest.update(f'{name}\0{sha256(CORE / name)}\n'.encode())
    return digest.hexdigest()


# The version of Rust that core/rust-toolchain.toml names, with what it needs to build for the other processors
def install_toolchain(targets):
    run('rustup', 'toolchain', 'install', '--no-self-update')
    run('rustup', 'target', 'add', *targets)


def build_programs(output):
    for name, target in PROGRAMS.items():
        run('cargo', 'build', '--locked', '--release', '--package', 'shaketune-cli', '--target', target)
        (output / 'bin' / name).mkdir(parents=True)
        shutil.copy(CORE / 'target' / target / 'release/shaketune', output / 'bin' / name / 'shaketune')


# The program that writes the JavaScript side must have the version of the wasm-bindgen crate
def find_wasm_bindgen():
    packages = json.loads(run('cargo', 'metadata', '--locked', '--format-version', '1', capture=True))['packages']
    version = next(package['version'] for package in packages if package['name'] == 'wasm-bindgen')
    tools = CORE / 'target/tools'
    program = tools / 'bin/wasm-bindgen'
    if not program.exists() or version not in run(program, '--version', capture=True).split():
        run('cargo', 'install', '--locked', '--root', tools, '--version', f'={version}', 'wasm-bindgen-cli')
    return program


def build_wasm(output):
    # wasm-bindgen reads a section of the module that the removal of all the symbols would delete
    keep_sections = 'profile.release.strip="debuginfo"'
    package = ('--package', 'shaketune-wasm', '--target', WASM_TARGET)
    run('cargo', 'build', '--locked', '--release', *package, '--config', keep_sections)
    module = CORE / 'target' / WASM_TARGET / 'release/shaketune_wasm.wasm'
    smaller = ('--remove-name-section', '--remove-producers-section')
    run(find_wasm_bindgen(), '--target', 'web', *smaller, '--out-dir', output / 'wasm', module)
    # The module is used as the page does before it is delivered
    run('node', CORE / 'crates/wasm/tests/page.mjs', output / 'wasm')
    for path in (output / 'wasm').glob('*.wasm'):
        # Without the time of the compression, the same file always gives the same .gz
        Path(f'{path}.gz').write_bytes(gzip.compress(path.read_bytes(), mtime=0))


# What the program says about itself: the version of the core, and what it reads and writes
def describe_core(sources):
    output = run(
        'cargo', 'run', '--locked', '--release', '--quiet', '--package', 'shaketune-cli', 'version', capture=True
    )
    description = json.loads(output)
    del description['event']
    return {'sources': sources, **description}


def list_files(folder):
    return sorted(path for path in folder.rglob('*') if path.is_file() and path.name != 'manifest.json')


def refuse_folders_of_this_computer(output, folders):
    for path in list_files(output):
        content = path.read_bytes()
        if any(os.fsencode(folder) in content for folder in folders):
            raise SystemExit(f'{path} contains the name of a folder of this computer')


def read_manifest(folder):
    return json.loads((folder / 'manifest.json').read_text())


def write_manifest(output, version, core):
    files = {path.relative_to(output).as_posix(): sha256(path) for path in list_files(output)}
    manifest = {'version': version, 'core': core, 'files': files}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


# Copy the built files of a previous release made from the same sources, and return what it said of the core
def reuse(previous, sources, output):
    if previous is None or not (previous / 'manifest.json').exists():
        return None
    manifest = read_manifest(previous)
    if manifest['core']['sources'] != sources:
        return None
    for name, digest in manifest['files'].items():
        if sha256(previous / name) != digest:
            raise SystemExit(f'{previous / name} is not the file that its manifest describes')
    for name in BUILT_FOLDERS:
        shutil.copytree(previous / name, output / name)
    shutil.copy(previous / notices.NAME, output / notices.NAME)
    return manifest['core']


def main():
    parser = argparse.ArgumentParser(description='Build the files that a release adds to the sources')
    parser.add_argument('--version', help='Version of Shake&Tune written in the manifest')
    parser.add_argument('--wasm', action='store_true', help='Only build the core for the page, in <output>/wasm')
    parser.add_argument('--output', type=Path, default=REPOSITORY / 'dist')
    parser.add_argument('--reuse', type=Path, help='dist folder of the previous release')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.wasm:
        install_toolchain([WASM_TARGET])
        shutil.rmtree(output / 'wasm', ignore_errors=True)
        build_wasm(output)
        return
    if args.version is None:
        parser.error('a release needs --version')
    if output.exists() and any(output.iterdir()):
        if not (output / 'manifest.json').exists():
            raise SystemExit(f'{output} is not a folder made by this program: it is not replaced')
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    sources = hash_sources()
    core = reuse(args.reuse, sources, output)
    if core is None:
        install_toolchain([*PROGRAMS.values(), WASM_TARGET])
        build_programs(output)
        build_wasm(output)
        refuse_folders_of_this_computer(output, [Path.home(), *NEUTRAL_FOLDERS])
        notices.write(output / notices.NAME)
        core = describe_core(sources)
    else:
        print(f'The core has not changed since {args.reuse}: its built files are used again', file=sys.stderr)
    write_manifest(output, args.version, core)


if __name__ == '__main__':
    main()
