"""A stand-in for the program `shaketune`, which the tests put in dist/bin: it has its commands and its events, obeys
"stop" and the signals as the real one does, and can go wrong in the ways that the `test` of its request asks for.

What it does is written in <data folder>/fake.log, one JSON object per line. <data folder>/fake.json, when it exists,
gives the events, the duration and the exit code of `propose` and `restore`.
"""

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

PROPOSALS = [
    {'event': 'proposal', 'kind': 'input_shaper', 'test': {'kind': 'input_shaper', 'axis': 'x'}, 'seconds': 100.0},
    {'event': 'proposal', 'kind': 'belts', 'unavailable': 'kinematics_without_belts', 'values': {}},
]
FRAME = {'measurement': 'axis_x', 'seconds': 1.0, 'freqs': {'start': 0, 'step': 0.5, 'len': 400}, 'psd': [0.125] * 400}

data = None
# Why the test must stop. A signal can come at any instant: its handler only adds to this list
reasons = []


def log(what, **details):
    with open(data / 'fake.log', 'a') as file:
        file.write(json.dumps({'what': what, 'pid': os.getpid(), **details}) + '\n')


def emit(event=None, text=None):
    """Write an event. False when nobody reads the events any more"""
    try:
        os.write(1, (json.dumps(event, separators=(',', ':')) + '\n').encode() if text is None else text)
        return True
    except BrokenPipeError:
        return False


def play(world, default):
    """`propose` and `restore`: the events and the exit code that the test asked for"""
    for event in world.get('events', default):
        emit(event)
    time.sleep(world.get('seconds', 0))
    return world.get('code', 0)


def restore(journal):
    if not journal.exists():
        emit({'event': 'status', 'step': 'nothing_to_restore'})
        return 0
    journal.unlink()
    emit({'event': 'status', 'step': 'restored'})
    return 0


def run(request):
    test, journal = request['test'], Path(request['journal'])
    log('run', request=request)
    emit({'event': 'status', 'step': 'reading'})
    if journal.exists():
        emit({'event': 'error', 'code': 'not_restored', 'values': {'journal': str(journal)}})
        return 1
    if not isinstance(test, dict):
        emit({'event': 'error', 'code': 'invalid_parameter', 'values': {}})
        return 1
    if not test.get('ignores_stop'):
        for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(number, lambda number, frame: reasons.append(f'signal {number}'))
        threading.Thread(target=read_input, daemon=True).start()
    emit({'event': 'status', 'step': 'checking'})
    emit({'event': 'hello', 'test': test, 'host': 'klipper', 'measurements': 1, 'seconds': 1.0, 'stop_seconds': 4.0})
    if 'half_line' in test:
        emit(text=b'{"event":"status","st')
        return test['half_line']
    if 'fails_silently' in test:
        return test['fails_silently']
    journal.write_text('RESTORE_GCODE_STATE NAME=FAKE\n')
    emit({'event': 'status', 'step': 'preparing'})
    emit({'event': 'status', 'step': 'measuring'})
    emit({'event': 'measurement', 'name': 'axis_x', 'index': 1, 'count': 1, 'seconds': 1.0})
    if test.get('long_line'):
        emit(text=b'{"event":"frame","frame":"' + b'x' * 2**21 + b'"}\n')

    frames = test.get('frames', 3)
    while frames > 0 and not reasons:
        if not emit({'event': 'frame', 'frame': {**FRAME, 'left': frames}}):
            reasons.append('broken pipe')
        if test.get('dies'):
            os.kill(os.getpid(), signal.SIGKILL)
        frames -= 1
        time.sleep(test.get('interval', 0.02))

    log('restoring', reasons=list(reasons))
    emit({'event': 'status', 'step': 'restoring'})
    time.sleep(test.get('restore_seconds', 0))
    journal.unlink()
    log('restored')
    emit({'event': 'status', 'step': 'restored'})
    if reasons:
        emit({'event': 'error', 'code': 'stopped', 'values': {}})
        return 1
    emit({'event': 'status', 'step': 'analyzing'})
    emit({'event': 'recording', 'path': str(Path(request['recordings']) / 'fake.stdata')})
    emit({'event': 'result', 'path': str(Path(request['results']) / 'fake.json'), 'summary': {'main_resonance': 50.0}})
    emit({'event': 'status', 'step': 'done'})
    return 0


def read_input():
    for line in sys.stdin:
        if line.strip() == 'stop':
            reasons.append('stop line')


def main():
    global data
    # No test leaves a program behind
    signal.alarm(120)
    command, arguments = sys.argv[1], sys.argv[2:]
    if command == 'run':
        request = json.loads(arguments[0])
        data = Path(request['journal']).parent.parent
        return run(request)
    data = Path(arguments[0]).parent.parent
    world = json.loads((data / 'fake.json').read_text()) if (data / 'fake.json').exists() else {}
    log(command, arguments=arguments)
    if command == 'propose':
        return play(world.get('propose', {}), PROPOSALS)
    if command == 'restore' and 'restore' not in world:
        return restore(Path(arguments[1]))
    return play(world[command], [])


if __name__ == '__main__':
    code = main()
    # The output may have no reader any more: nothing is written to it at the end
    os._exit(code)
