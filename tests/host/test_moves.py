"""The moves of every test, as `shaketune moves` writes them, in the real planner of the host: it must make the
commanded segments, in the same time, and stay in the announced room"""

import json
import subprocess

import pytest

SWEEP = {
    'min_freq': 5,
    'max_freq': 135,
    'accel_per_hz': 60,
    'hz_per_sec': 1,
    'sweeping_accel': 400,
    'sweeping_period': 1.2,
}
SHORT_SWEEP = {**SWEEP, 'max_freq': 45, 'hz_per_sec': 4}
PAUSE = 2.0  # seconds between two rows of moves, longer than any rest inside of one
# The same tolerances as the program, which compares the moves during a test: core/crates/runner/src/follow.rs
SHORTEST = 2e-5
TIME_TOLERANCE = (2e-3, 1e-4)
DURATION_TOLERANCE = (1e-4, 1e-3)
SPEED_TOLERANCE = 0.5
ACCEL_TOLERANCE = (1.0, 1e-3)


CASES = {
    'input shaper on X, CoreXY': (
        'corexy',
        250,
        {'kind': 'input_shaper', 'axis': 'x', 'accelerometer': 'adxl345', 'place': [125, 125, 20], **SWEEP},
    ),
    'belts, CoreXY': (
        'corexy',
        250,
        {'kind': 'belts', 'accelerometer': 'adxl345', 'place': [100, 140, 30], **SHORT_SWEEP},
    ),
    'belts, CoreXZ': (
        'corexz',
        250,
        {
            'kind': 'belts',
            'accelerometer': 'adxl345',
            'place': [125, 125, 60],
            **SHORT_SWEEP,
            'accel_per_hz': 8,
            'sweeping_accel': 50,
        },
    ),
    'weakest belts, CoreXZ with a slow Z axis': (
        'corexz',
        250,
        {
            'kind': 'belts',
            'accelerometer': 'adxl345',
            'place': [125, 125, 60],
            **SWEEP,
            'max_freq': 60,
            'hz_per_sec': 2,
            'accel_per_hz': 3.1,
            'sweeping_accel': 20,
        },
    ),
    'input shaper on Y without slow movement, small cartesian': (
        'cartesian',
        120,
        {
            'kind': 'input_shaper',
            'axis': 'y',
            'accelerometer': 'adxl345',
            'place': [60, 60, 10],
            **SHORT_SWEEP,
            'sweeping_accel': 0,
        },
    ),
    'sensor, cartesian': (
        'cartesian',
        250,
        {
            'kind': 'axes_map',
            'accelerometer': 'adxl345',
            'place': [110, 110, 20],
            'distance': 30,
            'speed': 80,
            'accel': 1500,
            'current_axes_map': None,
        },
    ),
    'held frequency on a belt, CoreXY': (
        'corexy',
        250,
        {
            'kind': 'static_frequency',
            'axis': 'a',
            'accelerometer': 'adxl345',
            'place': [125, 125, 20],
            'frequency': 37.5,
            'seconds': 4,
            'accel_per_hz': 60,
        },
    ),
    'vibrations profile, CoreXY': (
        'corexy',
        250,
        {
            'kind': 'vibrations_profile',
            'angles': [{'angle': 45, 'accelerometer': 'adxl345'}, {'angle': 135, 'accelerometer': 'adxl345'}],
            'place': [125, 125, 20],
            'size': 100,
            'min_speed': 2,
            'max_speed': 200,
            'speed_increment': 22,
            'accel': 3000,
        },
    ),
    'vibrations profile, small CoreXZ': (
        'corexz',
        120,
        {
            'kind': 'vibrations_profile',
            'angles': [{'angle': 0, 'accelerometer': 'adxl345'}, {'angle': 90, 'accelerometer': 'adxl345 bed'}],
            'place': [60, 60, 20],
            'size': 60,
            'min_speed': 5,
            'max_speed': 120,
            'speed_increment': 23,
            'accel': 3000,
        },
    ),
    'input shaper on X, limited cartesian': (
        'limited_cartesian',
        250,
        {'kind': 'input_shaper', 'axis': 'x', 'accelerometer': 'adxl345', 'place': [125, 125, 20], **SHORT_SWEEP},
    ),
    'belts, limited CoreXY': (
        'limited_corexy',
        250,
        {'kind': 'belts', 'accelerometer': 'adxl345', 'place': [125, 125, 20], **SHORT_SWEEP},
    ),
    'belts, limited CoreXZ': (
        'limited_corexz',
        250,
        {
            'kind': 'belts',
            'accelerometer': 'adxl345',
            'place': [125, 125, 60],
            **SHORT_SWEEP,
            'accel_per_hz': 8,
            'sweeping_accel': 50,
        },
    ),
}


def machine(kinematics, size):
    """The printer of printer.cfg, with the limits that the tests set"""
    return {
        'kinematics': kinematics,
        'axis_minimum': [0, 0, 0],
        'axis_maximum': [size, size, size],
        'max_velocity': 300,
        'max_accel': 5000,
        'max_z_velocity': 30,
        'max_z_accel': 300,
        'square_corner_velocity': 5,
    }


def joined(entries):
    """Entries (time, duration, start speed, acceleration) where a tiny one is added to the one before it, and the ones
    that continue each other are joined"""
    result = []
    for time, duration, speed, accel in entries:
        if speed == 0 and accel == 0:
            continue
        if duration < SHORTEST:
            if result:
                result[-1] = (*result[-1][:1], result[-1][1] + duration, *result[-1][2:])
            continue
        if result:
            last_time, last_duration, last_speed, last_accel = result[-1]
            same_accel = abs(last_accel - accel) <= ACCEL_TOLERANCE[0] + ACCEL_TOLERANCE[1] * abs(last_accel)
            follows = abs(last_time + last_duration - time) < SHORTEST
            if same_accel and follows and abs(last_speed + last_accel * last_duration - speed) < SPEED_TOLERANCE:
                result[-1] = (last_time, last_duration + duration, last_speed, last_accel)
                continue
        result.append((time, duration, speed, accel))
    return result


def commanded(step):
    entries, time = [], 0.0
    for speed, accel, duration in step['segments']:
        entries.append((time, duration, speed, accel))
        time += duration
    return joined(entries)


def planned(moves, direction):
    """The phases of the moves of the planner, with their speeds along the direction of the step"""
    entries = []
    for move in moves:
        way = sum(part * wanted for part, wanted in zip(move[7:10], direction))
        assert abs(abs(way) - 1) < 1e-3, f'a move goes along {move[7:10]} instead of {direction}'
        sign = 1 if way > 0 else -1
        time = move.print_time
        for duration, speed, accel in (
            (move.accel_time, move.start_speed, move.accel),
            (move.cruise_time, move.cruise_speed, 0.0),
            (move.decel_time, move.cruise_speed, -move.accel),
        ):
            entries.append((time, duration, sign * speed, sign * accel))
            time += duration
    return joined(entries)


def reach(step):
    """Lowest and highest position of the commanded moves, on each axis"""
    position, positions = 0.0, [0.0]
    for speed, accel, duration in step['segments']:
        if accel and 0 < -speed / accel < duration:
            positions.append(position - speed * speed / (2 * accel))
        position += (speed + accel * duration / 2) * duration
        positions.append(position)
    ends = [
        [start + extreme * part for start, part in zip(step['start'], step['direction'])]
        for extreme in (min(positions), max(positions))
    ]
    return [min(axis) for axis in zip(*ends)], [max(axis) for axis in zip(*ends)]


@pytest.mark.parametrize('name', CASES)
def test_the_planner_makes_the_commanded_moves(name, program, run_gcode, has_limited_kinematics):
    kinematics, size, test = CASES[name]
    if kinematics.startswith('limited_') and not has_limited_kinematics:
        pytest.skip('this host has no limit for each axis')
    start = (size / 2, size / 2, 15)
    request = {'machine': machine(kinematics, size), 'position': start, 'test': test}
    output = subprocess.run([program, 'moves', json.dumps(request)], capture_output=True, text=True)
    events = [json.loads(line) for line in output.stdout.splitlines()]
    assert events[-1]['event'] == 'checked', events[-1]
    steps = events[:-1]

    # What the program changes before the moves of a test
    lines = [
        'G90',
        'M220 S100',
        'SET_VELOCITY_LIMIT VELOCITY=300 ACCEL=5000 MINIMUM_CRUISE_RATIO=0 SQUARE_CORNER_VELOCITY=5',
    ]
    if kinematics.startswith('limited_'):
        lines.append('SET_KINEMATICS_LIMIT X_ACCEL=20000 Y_ACCEL=20000 X_VELOCITY=600 Y_VELOCITY=600 SCALE=0')
    for step in steps:
        lines += [*step['lines'], 'M400', f'G4 P{PAUSE * 1000}']
    moves = run_gcode(*lines, kinematics=kinematics, size=size, start=start)

    # A pause separates the moves of each step
    rows = [[]]
    for move in moves:
        if rows[-1] and move.print_time - rows[-1][-1].end_time > PAUSE - 0.5:
            rows.append([])
        rows[-1].append(move)
    assert len(rows) == len(steps)

    worst = {'time': 0.0, 'duration': 0.0, 'speed': 0.0, 'accel': 0.0}
    for step, row in zip(steps, rows):
        low, high = reach(step)
        for move in row:
            for position in (move[4:7], move.end):
                assert all(a - 1e-3 <= value <= b + 1e-3 for a, value, b in zip(low, position, high)), (
                    step['measurement'],
                    position,
                    low,
                    high,
                )
                assert all(1 - 1e-3 <= value <= size - 1 + 1e-3 for value in position) or step['measurement'] is None

        wanted, made = commanded(step), planned(row, step['direction'])
        assert len(made) == len(wanted), step['measurement']
        first = made[0][0] - wanted[0][0]
        for (time, duration, speed, accel), (made_time, made_duration, made_speed, made_accel) in zip(wanted, made):
            differences = {
                'time': (abs(made_time - first - time), TIME_TOLERANCE[0] + TIME_TOLERANCE[1] * time),
                'duration': (abs(made_duration - duration), DURATION_TOLERANCE[0] + DURATION_TOLERANCE[1] * duration),
                'speed': (abs(made_speed - speed), SPEED_TOLERANCE),
                'accel': (abs(made_accel - accel), ACCEL_TOLERANCE[0] + ACCEL_TOLERANCE[1] * abs(accel)),
            }
            for what, (difference, tolerance) in differences.items():
                assert difference <= tolerance, (
                    step['measurement'],
                    what,
                    time,
                    (duration, speed, accel),
                    (made_duration, made_speed, made_accel),
                )
                worst[what] = max(worst[what], difference / tolerance)
        total = made[-1][0] + made[-1][1] - made[0][0]
        assert total == pytest.approx(wanted[-1][0] + wanted[-1][1] - wanted[0][0], rel=2e-5, abs=1e-4)
    # The tolerances of the program are at least ten times what the planner does
    assert max(worst.values()) < 0.1, worst
