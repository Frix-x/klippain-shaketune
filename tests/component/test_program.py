"""The program is only started when it is the file that was released, for the processor of this machine."""

import platform
import time

import pytest
from real_moonraker import PROCESSOR, Refused, load_program_module

import install

program = load_program_module()


def refusal_of(client, method, **params):
    with pytest.raises(Refused) as refused:
        client.call(method, **params)
    return refused.value.code, refused.value.message


def test_the_program_of_a_processor_is_the_one_that_the_installer_checks():
    assert program.PROGRAMS == install.PROGRAMS


def test_a_program_that_is_not_the_released_one_is_never_started(printer, client):
    released = printer.program.read_bytes()
    runs = len(printer.fake_log())
    try:
        printer.program.write_bytes(released + b'\n# changed\n')

        state = client.call('server.shaketune.propose')
        assert state['error'] == {'code': 'program_changed', 'values': {'path': str(printer.program)}}
        assert state['version'] == '8.0.0' and state['proposals'] == []
        assert refusal_of(client, 'server.shaketune.start', test={}) == (409, 'program_changed')
        assert refusal_of(client, 'server.shaketune.restore') == (409, 'program_changed')
        assert len(printer.fake_log()) == runs
    finally:
        printer.program.write_bytes(released)

    # The place of a refused start is free again, and the file is compared again once it changed
    run = client.call('server.shaketune.start', test={'frames': 1})['run']
    assert client.events(run)[-1] == {'event': 'end', 'exit_code': 0}


def test_a_missing_program_is_told(printer, client):
    hidden = printer.program.with_name('hidden')
    printer.program.rename(hidden)
    try:
        state = client.call('server.shaketune.propose')
        assert state['error'] == {'code': 'no_program', 'values': {'machine': platform.machine()}}
        assert state['version'] == '8.0.0'
        assert refusal_of(client, 'server.shaketune.start', test={}) == (409, 'no_program')
    finally:
        hidden.rename(printer.program)
    assert client.call('server.shaketune.propose')['error'] is None


def test_a_program_that_cannot_be_started_is_told(printer, client):
    printer.program.chmod(0o644)
    try:
        assert client.call('server.shaketune.propose')['error']['code'] == 'no_program'
        assert refusal_of(client, 'server.shaketune.start', test={}) == (409, 'no_program')
    finally:
        printer.program.chmod(0o755)


def test_without_built_files_the_page_and_the_api_still_answer(make_printer):
    printer = make_printer()
    (printer.release / 'dist').rename(printer.release / 'hidden')
    client = printer.start().client()

    info = client.call('server.info')
    assert 'shaketune' in info['components'] and info['failed_components'] == []
    state = client.call('server.shaketune.propose')
    assert state['version'] is None and state['error'] == {'code': 'not_built', 'values': {}}
    assert state['proposals'] == [] and state['running'] is None and not state['needs_restore']
    assert refusal_of(client, 'server.shaketune.start', test={}) == (409, 'not_built')
    assert printer.get('/server/shaketune/')[0] == 200
    assert printer.get('/server/shaketune/core/shaketune_wasm.js')[0] == 404
    assert printer.get('/server/shaketune/manifest.json')[0] == 404

    # The version is the one that this Moonraker loaded: built files that come later do not change it
    (printer.release / 'hidden').rename(printer.release / 'dist')
    state = client.call('server.shaketune.propose')
    assert state['version'] is None and state['error'] is None and len(state['proposals']) == 2


def test_the_program_is_read_once_for_each_change_of_its_file(tmp_path, monkeypatch):
    folder = tmp_path / 'bin' / PROCESSOR
    folder.mkdir(parents=True)
    (folder / 'shaketune').write_bytes(b'program')
    install_manifest = program.hashlib.sha256(b'program').hexdigest()
    (tmp_path / 'manifest.json').write_text(
        f'{{"version": "8", "files": {{"bin/{PROCESSOR}/shaketune": "{install_manifest}"}}}}'
    )
    read = []
    sha256 = program.hashlib.sha256
    monkeypatch.setattr(program.hashlib, 'sha256', lambda content: read.append(len(content)) or sha256(content))
    found = program.Program(tmp_path)

    assert [found.find(), found.find(), found.find()] == [folder / 'shaketune'] * 3 and read == [7]

    time.sleep(0.01)
    (folder / 'shaketune').write_bytes(b'another')
    for _ in range(3):
        with pytest.raises(program.Refusal) as refusal:
            found.find()
        assert refusal.value.describe() == {'code': 'program_changed', 'values': {'path': str(folder / 'shaketune')}}
    assert read == [7, 7]


def test_a_manifest_that_cannot_be_read_gives_no_version_and_no_program(tmp_path):
    assert program.read_version(tmp_path) is None
    (tmp_path / 'manifest.json').write_text('[1, 2')
    assert program.read_version(tmp_path) is None
    folder = tmp_path / 'bin' / PROCESSOR
    folder.mkdir(parents=True)
    (folder / 'shaketune').write_bytes(b'program')

    with pytest.raises(program.Refusal) as refusal:
        program.Program(tmp_path).find()
    assert refusal.value.code == 'program_changed'
