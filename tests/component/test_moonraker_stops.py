"""Moonraker stops, restarts or dies during a test: the test stops, the printer is restored, and nothing of the component
ends the program before it is."""

import os
import signal
import time

import pytest
from real_moonraker import is_alive, wait_for

import install

LONG_TEST = {'frames': 100_000, 'interval': 0.05}


@pytest.fixture
def printer(make_printer):
    return make_printer().start()


def start_test(printer, **options):
    """Start a test that lasts, and give the process of its program once it measures"""
    client = printer.client()
    run = client.call('server.shaketune.start', test={**LONG_TEST, **options})['run']
    client.events(run, until=lambda event: event['event'] == 'measurement')
    assert printer.journal.exists()
    return printer.fake_log('run')[-1]['pid']


def wait_for_the_end(pid):
    wait_for(lambda: not is_alive(pid), what='the end of the program')


def test_moonraker_is_stopped_as_systemd_does(printer):
    program = start_test(printer)
    moonraker = printer.moonraker_pid

    # The signal goes to every process of the service
    os.killpg(printer.process.pid, signal.SIGTERM)

    wait_for_the_end(program)
    assert 'signal 15' in printer.fake_log('restoring')[-1]['reasons']
    assert printer.fake_log('restored') and not printer.journal.exists()
    wait_for_the_end(moonraker)


def test_moonraker_alone_is_asked_to_stop(printer):
    program = start_test(printer)
    moonraker = printer.moonraker_pid

    os.kill(moonraker, signal.SIGTERM)

    wait_for_the_end(program)
    assert printer.fake_log('restoring')[-1]['reasons'] == ['stop line']
    assert printer.fake_log('restored') and not printer.journal.exists()
    wait_for_the_end(moonraker)


def test_moonraker_is_killed(printer):
    program = start_test(printer)

    os.kill(printer.moonraker_pid, signal.SIGKILL)

    # Nobody reads the events of the program any more
    wait_for_the_end(program)
    assert printer.fake_log('restoring')[-1]['reasons'] == ['broken pipe']
    assert printer.fake_log('restored') and not printer.journal.exists()


def test_moonraker_restarts_itself_during_a_test(printer):
    program = start_test(printer)
    moonraker = printer.moonraker_pid
    client = printer.client()

    # It loads its components again, in the same process
    assert client.call('server.restart') == 'ok'

    wait_for_the_end(program)
    assert printer.fake_log('restoring')[-1]['reasons'] == ['stop line'] and not printer.journal.exists()
    # The new component knows nothing of the test of the one before it
    state = wait_for(
        lambda: (
            (install.try_call(printer.sock, 'server.shaketune.propose') or {}).get('last_run', 1) is None
            and install.call(printer.sock, 'server.shaketune.propose')
        ),
        what='Moonraker again',
    )
    assert printer.moonraker_pid == moonraker
    assert state['running'] is None and not state['needs_restore']
    client = printer.client()
    run = client.call('server.shaketune.start', test={'frames': 1})['run']
    assert client.events(run)[-1] == {'event': 'end', 'exit_code': 0}


def test_a_program_that_restores_for_long_is_left_alone_when_moonraker_stops(printer):
    # Longer than what Moonraker waits for before it leaves
    program = start_test(printer, restore_seconds=14)
    moonraker = printer.moonraker_pid
    started = time.monotonic()

    os.kill(moonraker, signal.SIGTERM)

    wait_for_the_end(moonraker)
    assert 8 < time.monotonic() - started < 14, 'Moonraker waits a moment for the program, and not for ever'
    assert is_alive(program) and printer.journal.exists()
    wait_for_the_end(program)
    assert printer.fake_log('restored') and not printer.journal.exists()


def test_a_program_that_obeys_nothing_stops_once_moonraker_left(printer):
    program = start_test(printer, ignores_stop=True)
    moonraker = printer.moonraker_pid
    started = time.monotonic()

    os.kill(moonraker, signal.SIGTERM)

    wait_for_the_end(moonraker)
    assert time.monotonic() - started < 14, 'Moonraker does not wait for ever'
    # It was not ended: it lost the reader of its events, and restored the printer
    wait_for_the_end(program)
    assert printer.fake_log('restoring')[-1]['reasons'] == ['broken pipe']
    assert printer.fake_log('restored') and not printer.journal.exists()


def test_a_journal_that_was_left_is_found_again_when_moonraker_starts(printer):
    client = printer.client()
    run = client.call('server.shaketune.start', test={'dies': True})['run']
    client.events(run)
    printer.close_clients()
    os.killpg(printer.process.pid, signal.SIGTERM)
    printer.process.wait()

    printer.start()

    client = printer.client()
    state = client.call('server.shaketune.propose')
    assert state['needs_restore'] and state['running'] is None and state['last_run'] is None
    restore = client.call('server.shaketune.restore')['run']
    assert client.events(restore)[0] == {'event': 'status', 'step': 'restored'}
    assert not client.call('server.shaketune.propose')['needs_restore']
