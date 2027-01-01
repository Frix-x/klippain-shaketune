import hashlib
import json

import dist
import pytest


def make_dist(folder, sources):
    (folder / 'bin/armv7').mkdir(parents=True)
    (folder / 'wasm').mkdir()
    (folder / 'bin/armv7/shaketune').write_bytes(b'program')
    (folder / 'wasm/shaketune_wasm.js').write_text('module')
    (folder / 'THIRD-PARTY.md').write_text('licences')
    core = {'sources': sources, 'core_version': '1.2.3', 'schemas': {'belts': 1}, 'recording_format': 2}
    dist.write_manifest(folder, '8.0.0', core)
    return core


def test_the_manifest_has_the_versions_and_the_hash_of_each_file(tmp_path):
    core = make_dist(tmp_path, 'abc')

    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    assert manifest['version'] == '8.0.0'
    assert manifest['core'] == core
    assert list(manifest['files']) == ['THIRD-PARTY.md', 'bin/armv7/shaketune', 'wasm/shaketune_wasm.js']
    assert manifest['files']['bin/armv7/shaketune'] == hashlib.sha256(b'program').hexdigest()


def test_the_built_files_of_the_same_sources_are_used_again(tmp_path):
    previous, output = tmp_path / 'previous', tmp_path / 'output'
    core = make_dist(previous, 'abc')
    output.mkdir()

    assert dist.reuse(previous, 'abc', output) == core

    dist.write_manifest(output, '8.0.1', core)
    new, old = dist.read_manifest(output), dist.read_manifest(previous)
    assert (new['version'], new['core'], new['files']) == ('8.0.1', old['core'], old['files'])


def test_other_sources_need_a_build(tmp_path):
    previous, output = tmp_path / 'previous', tmp_path / 'output'
    make_dist(previous, 'abc')
    output.mkdir()

    assert dist.reuse(previous, 'abd', output) is None
    assert dist.reuse(tmp_path / 'missing', 'abc', output) is None
    assert dist.reuse(None, 'abc', output) is None
    assert list(output.iterdir()) == []


def test_a_previous_file_that_has_changed_is_refused(tmp_path):
    previous, output = tmp_path / 'previous', tmp_path / 'output'
    make_dist(previous, 'abc')
    (previous / 'bin/armv7/shaketune').write_bytes(b'another program')
    output.mkdir()

    with pytest.raises(SystemExit, match='shaketune is not the file'):
        dist.reuse(previous, 'abc', output)


def test_a_built_file_never_says_where_it_was_built(tmp_path):
    make_dist(tmp_path, 'abc')
    dist.refuse_folders_of_this_computer(tmp_path, ['/home/somebody'])
    (tmp_path / 'bin/armv7/shaketune').write_bytes(b'\0/home/somebody/.cargo/registry/serde.rs\0')
    with pytest.raises(SystemExit, match='shaketune contains the name of a folder'):
        dist.refuse_folders_of_this_computer(tmp_path, ['/home/somebody'])
