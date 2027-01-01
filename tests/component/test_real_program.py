"""The component with the real program, which finds no host here: its commands and its request are the ones that the
program reads. What a test does on a printer is checked in core/crates/runner, against a fake host.

    SHAKETUNE_PROGRAM=core/target/release/shaketune SHAKETUNE_MOONRAKER_DIR=... pytest tests/component
"""

import os

import pytest


@pytest.fixture
def printer(make_printer):
    program = os.environ.get('SHAKETUNE_PROGRAM')
    if program is None:
        pytest.skip('SHAKETUNE_PROGRAM is not set to a built program')
    return make_printer(program=program).start()


def unreachable(printer):
    values = {'error': 'entity not found', 'socket': str(printer.data / 'comms/klippy.sock')}
    return {'code': 'host_unreachable', 'values': values}


def test_the_real_program_reads_what_the_component_gives_it(printer):
    client = printer.client()

    state = client.call('server.shaketune.propose')
    assert state['version'] == '8.0.0' and state['proposals'] == [] and state['error'] == unreachable(printer)

    run = client.call('server.shaketune.start', test={'kind': 'input_shaper', 'axis': 'x'})['run']
    assert client.events(run) == [
        {'event': 'status', 'step': 'reading'},
        {'event': 'error', **unreachable(printer)},
        {'event': 'end', 'exit_code': 1},
    ]

    run = client.call('server.shaketune.restore')['run']
    assert client.events(run) == [{'event': 'status', 'step': 'nothing_to_restore'}, {'event': 'end', 'exit_code': 0}]

    # A journal that was left needs the host: it is kept
    printer.journal.write_text('RESTORE_GCODE_STATE NAME=SHAKETUNE_1\n')
    run = client.call('server.shaketune.start', test={'kind': 'input_shaper', 'axis': 'x'})['run']
    assert client.events(run)[1] == {
        'event': 'error',
        'code': 'not_restored',
        'values': {'journal': str(printer.journal)},
    }
    run = client.call('server.shaketune.restore')['run']
    assert client.events(run)[0] == {'event': 'error', **unreachable(printer)}
    assert client.call('server.shaketune.propose')['needs_restore']


def test_the_real_program_stops_when_moonraker_does(printer):
    client = printer.client()
    run = client.call('server.shaketune.start', test={'kind': 'input_shaper', 'axis': 'x'})['run']
    assert client.events(run)[-1] == {'event': 'end', 'exit_code': 1}
    assert client.call('server.shaketune.stop') == {'run': None}
