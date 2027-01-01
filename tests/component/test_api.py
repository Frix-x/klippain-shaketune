"""The API of the component: what it answers, what it starts, and the events that it relays."""

import os
import signal
import time

import pytest
from real_moonraker import Refused, is_alive

import install

STEPS_OF_A_TEST = ['reading', 'checking', 'preparing', 'measuring', 'restoring', 'restored', 'analyzing', 'done']
STOPPED = {'event': 'error', 'code': 'stopped', 'values': {}}


def steps(events):
    return [event['step'] for event in events if event['event'] == 'status']


def names(events):
    return [event['event'] for event in events]


def ended(code):
    return {'event': 'end', 'exit_code': code}


def failed(code):
    return {'event': 'error', 'code': 'program_ended', 'values': {'exit_code': code}}


def is_measuring(event):
    return event['event'] == 'measurement'


def test_moonraker_loads_the_component(printer, client):
    info = client.call('server.info')

    assert 'shaketune' in info['components'] and info['failed_components'] == []
    assert not [warning for warning in info['warnings'] if 'shaketune' in warning.lower()]
    roots = {root['name']: root['permissions'] for root in client.call('server.files.roots')}
    assert roots['shaketune_recordings'] == 'r'
    assert (printer.data / 'shaketune_recordings').is_dir()


def test_propose_gives_the_version_the_tests_and_the_state(printer, client):
    state = client.call('server.shaketune.propose')

    assert state == {
        'version': '8.0.0',
        'proposals': [
            {
                'event': 'proposal',
                'kind': 'input_shaper',
                'test': {'kind': 'input_shaper', 'axis': 'x'},
                'seconds': 100.0,
            },
            {'event': 'proposal', 'kind': 'belts', 'unavailable': 'kinematics_without_belts', 'values': {}},
        ],
        'error': None,
        'running': None,
        'last_run': state['last_run'],
        'needs_restore': False,
        'files': {'recordings': 'shaketune_recordings', 'results': 'config/ShakeTune_results'},
    }
    # The program was given the API socket of the host that Moonraker itself uses
    assert printer.fake_log('propose')[-1]['arguments'] == [str(printer.data / 'comms/klippy.sock')]


def test_propose_gives_the_version_when_the_printer_cannot_run_a_test(printer, client):
    refusal = {'event': 'error', 'code': 'host_unreachable', 'values': {'socket': 'klippy.sock'}}
    printer.set_world(propose={'events': [refusal], 'code': 1})

    state = client.call('server.shaketune.propose')

    assert state['version'] == '8.0.0' and state['proposals'] == []
    assert state['error'] == {'code': 'host_unreachable', 'values': {'socket': 'klippy.sock'}}


def test_propose_tells_when_the_program_fails_without_a_word(printer, client):
    printer.set_world(propose={'events': [], 'code': 3})

    assert client.call('server.shaketune.propose')['error'] == {'code': 'program_ended', 'values': {'exit_code': 3}}


def test_a_test_runs_and_its_events_are_relayed_as_they_are(printer, client):
    test = {'kind': 'input_shaper', 'axis': 'x', 'frames': 3}

    run = client.call('server.shaketune.start', test=test)['run']
    events = client.events(run)

    assert steps(events) == STEPS_OF_A_TEST
    assert names(events) == ['status', 'status', 'hello', 'status', 'status', 'measurement', 'status', 'status'] + [
        'status',
        'recording',
        'result',
        'status',
        'end',
    ]
    hello = {'event': 'hello', 'test': test, 'host': 'klipper', 'measurements': 1, 'seconds': 1.0, 'stop_seconds': 4.0}
    assert events[2] == hello and events[-1] == ended(0)
    # The request of the program: the socket of the host, and the folders of this printer
    assert printer.fake_log('run')[-1]['request'] == {
        'socket': str(printer.data / 'comms/klippy.sock'),
        'journal': str(printer.journal),
        'recordings': str(printer.data / 'shaketune_recordings'),
        'results': str(printer.data / 'config/ShakeTune_results'),
        'test': test,
    }
    # The last event is said once the place is free
    state = client.call('server.shaketune.propose')
    assert state['running'] is None and not state['needs_restore']
    assert state['last_run'] == {
        'run': run,
        'command': 'run',
        'test': test,
        'status': {'event': 'status', 'step': 'done'},
        'hello': hello,
        'measurement': {'event': 'measurement', 'name': 'axis_x', 'index': 1, 'count': 1, 'seconds': 1.0},
        'result': events[-3],
        'error': None,
    }


def test_a_test_can_start_as_soon_as_the_last_one_ended(printer, client):
    for _ in range(5):
        run = client.call('server.shaketune.start', test={'frames': 1, 'interval': 0})['run']
        assert client.events(run)[-1] == ended(0)


def test_a_page_that_arrives_during_a_test_gets_its_state(printer, client):
    proposals = client.call('server.shaketune.propose')['proposals']
    proposed = len(printer.fake_log('propose'))
    run = client.call('server.shaketune.start', test={'frames': 10_000})['run']
    client.events(run, until=is_measuring)

    late = printer.client()
    state = late.call('server.shaketune.propose')

    assert state['running']['run'] == run and state['running']['command'] == 'run'
    assert state['running']['test'] == {'frames': 10_000}
    assert state['running']['status'] == {'event': 'status', 'step': 'measuring'}
    assert state['running']['hello']['event'] == 'hello' and state['running']['measurement']['name'] == 'axis_x'
    assert state['running']['result'] is None and state['running']['error'] is None
    # The time since `hello`, for the time left of a test that is found running
    assert 0 <= state['running']['elapsed'] < 30
    time.sleep(0.3)
    # The clock of an event loop counts in milliseconds: the exact time that passed cannot be asked
    assert late.call('server.shaketune.propose')['running']['elapsed'] > state['running']['elapsed'] + 0.2
    # The journal of a test that runs is not one that was left, and no other program reads the host during a test
    assert not state['needs_restore'] and state['error'] is None
    assert state['proposals'] == proposals and len(printer.fake_log('propose')) == proposed

    assert late.call('server.shaketune.stop') == {'run': run}
    assert late.events(run)[-2:] == [STOPPED, ended(1)]


def test_no_time_is_told_before_the_program_said_hello(printer, client):
    printer.journal.write_text('RESTORE_GCODE_STATE NAME=FAKE\n')
    printer.set_world(restore={'events': [], 'code': 0, 'seconds': 2})
    run = client.call('server.shaketune.restore')['run']

    running = client.call('server.shaketune.propose')['running']

    assert running['run'] == run and running['hello'] is None and running['elapsed'] is None
    assert client.events(run) == [ended(0)]
    printer.journal.unlink()


def test_a_second_program_is_refused_while_one_runs(printer, client):
    run = client.call('server.shaketune.start', test={'frames': 10_000})['run']

    for method, params in (('server.shaketune.start', {'test': {}}), ('server.shaketune.restore', {})):
        with pytest.raises(Refused) as refused:
            client.call(method, **params)
        assert (refused.value.code, refused.value.message) == (409, 'busy')

    client.call('server.shaketune.stop')
    assert client.events(run)[-2] == STOPPED
    assert len(printer.fake_log('run')) == len({entry['pid'] for entry in printer.fake_log('run')})


def test_stop_ends_the_test_and_the_printer_is_restored(printer, client):
    run = client.call('server.shaketune.start', test={'frames': 10_000})['run']
    client.events(run, until=is_measuring)

    assert client.call('server.shaketune.stop') == {'run': run}
    # A second press has nothing more to say to the program
    assert client.call('server.shaketune.stop') == {'run': run}
    events = client.events(run)

    assert steps(events)[-2:] == ['restoring', 'restored']
    # The program said why it ended: the component adds no error
    assert events[-2:] == [STOPPED, ended(1)]
    assert printer.fake_log('restoring')[-1]['reasons'] == ['stop line']
    state = client.call('server.shaketune.propose')
    assert state['running'] is None and state['last_run']['error'] == STOPPED and not state['needs_restore']
    assert client.call('server.shaketune.stop') == {'run': None}


def test_a_stop_that_comes_while_the_program_is_started_is_not_lost(printer, client):
    for _ in range(5):
        start = client.send('server.shaketune.start', test={'frames': 10_000})
        stop = client.send('server.shaketune.stop')

        run = client.answer(start)['run']
        assert client.answer(stop) == {'run': run}
        assert client.events(run)[-2:] == [STOPPED, ended(1)]


def test_start_needs_a_test_and_lets_the_program_judge_it(printer, client):
    with pytest.raises(Refused) as refused:
        client.call('server.shaketune.start')
    assert refused.value.code == 400

    run = client.call('server.shaketune.start', test='not a test')['run']
    assert client.events(run)[-2]['code'] == 'invalid_parameter'


def test_a_program_that_is_killed_is_told_and_its_journal_is_restored(printer, client):
    run = client.call('server.shaketune.start', test={'dies': True})['run']
    events = client.events(run)

    assert events[-2:] == [failed(-signal.SIGKILL), ended(-signal.SIGKILL)]
    state = client.call('server.shaketune.propose')
    assert state['running'] is None and state['needs_restore']
    assert state['last_run']['error'] == failed(-signal.SIGKILL)
    assert state['last_run']['status'] == {'event': 'status', 'step': 'measuring'}

    # The program refuses a test while the journal is there
    refused = client.call('server.shaketune.start', test={})['run']
    assert client.events(refused)[-2]['code'] == 'not_restored'

    restore = client.call('server.shaketune.restore')['run']
    assert client.events(restore) == [{'event': 'status', 'step': 'restored'}, ended(0)]
    assert printer.fake_log('restore')[-1]['arguments'] == [
        str(printer.data / 'comms/klippy.sock'),
        str(printer.journal),
    ]
    state = client.call('server.shaketune.propose')
    assert not state['needs_restore'] and not printer.journal.exists()
    assert state['last_run'] == {
        'run': restore,
        'command': 'restore',
        'test': None,
        'status': {'event': 'status', 'step': 'restored'},
        'hello': None,
        'measurement': None,
        'result': None,
        'error': None,
    }


def test_a_restore_that_fails_keeps_the_journal(printer, client):
    printer.journal.write_text('RESTORE_GCODE_STATE NAME=FAKE\n')
    refusal = {'event': 'error', 'code': 'host_not_ready', 'values': {}}
    printer.set_world(restore={'events': [refusal], 'code': 1})

    run = client.call('server.shaketune.restore')['run']

    assert client.events(run) == [refusal, ended(1)]
    assert client.call('server.shaketune.propose')['needs_restore']
    printer.journal.unlink()


def test_a_program_that_ends_in_the_middle_of_a_line(printer, client):
    run = client.call('server.shaketune.start', test={'half_line': 3})['run']
    events = client.events(run)

    assert names(events) == ['status', 'status', 'hello', 'error', 'end']
    assert events[-2:] == [failed(3), ended(3)]


def test_a_program_that_fails_without_a_word(printer, client):
    run = client.call('server.shaketune.start', test={'fails_silently': 7})['run']

    assert client.events(run)[-2:] == [failed(7), ended(7)]


def test_a_program_that_ends_well_owes_no_last_word(printer, client):
    run = client.call('server.shaketune.start', test={'fails_silently': 0})['run']

    assert names(client.events(run)) == ['status', 'status', 'hello', 'end']


def test_frames_are_only_relayed_to_who_asked_for_them(make_printer):
    # Its own printer: no lease of another test holds
    printer = make_printer().start()
    client = printer.client()
    run = client.call('server.shaketune.start', test={'frames': 40})['run']
    assert names(client.events(run)).count('frame') == 0

    assert client.call('server.shaketune.watch') == {'seconds': 30.0}
    run = client.call('server.shaketune.start', test={'frames': 40})['run']
    frames = [event for event in client.events(run) if event['event'] == 'frame']
    assert [frame['frame']['left'] for frame in frames] == list(range(40, 0, -1))
    assert frames[0]['frame']['psd'] == [0.125] * 400


@pytest.mark.parametrize('is_watched', [False, True])
def test_a_flood_of_frames_and_a_line_without_end_do_not_stop_moonraker(printer, client, is_watched):
    if is_watched:
        client.call('server.shaketune.watch')
    run = client.call('server.shaketune.start', test={'frames': 20_000, 'interval': 0, 'long_line': True})['run']
    client.events(run, until=is_measuring)

    other = printer.client()
    slowest = 0
    while ended(0) not in [notification['event'] for notification in client.notified[-5:]]:
        started = time.monotonic()
        other.call('server.info')
        slowest = max(slowest, time.monotonic() - started)
        client.listen(0.05)

    # The events that follow a line of 2 MB are still read
    assert steps(client.events(run)) == STEPS_OF_A_TEST
    assert slowest < 5, f'Moonraker took {slowest:.1f} s to answer during the flood'


def test_a_program_that_hangs_blocks_nothing_and_is_never_ended_by_the_component(printer, client):
    run = client.call('server.shaketune.start', test={'ignores_stop': True, 'frames': 2000, 'interval': 0.05})['run']
    client.events(run, until=is_measuring)
    pid = printer.fake_log('run')[-1]['pid']

    assert client.call('server.shaketune.stop') == {'run': run}
    client.listen(1.5)

    assert is_alive(pid) and client.call('server.shaketune.propose')['running']['run'] == run
    assert client.call('server.shaketune.stop') == {'run': run}
    assert install.call(printer.sock, 'server.info')['components']
    os.kill(pid, signal.SIGTERM)
    assert client.events(run)[-2:] == [failed(-signal.SIGTERM), ended(-signal.SIGTERM)]
    printer.journal.unlink()
