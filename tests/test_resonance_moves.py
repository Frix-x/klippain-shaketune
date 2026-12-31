import math
from types import SimpleNamespace

import pytest

from shaketune.helpers.resonance_test import ResonanceTestManager, SweepingVibrationGenerator

START_POSITION = [100.0, 110.0, 20.0, 3.0, 7.0, -2.0]  # X, Y, Z, E and two extra G-code axes
MAX_ACCEL = 5000.0
SEQUENCE_START = 100.0


class FakeToolhead:
    def __init__(self, first_segment_time):
        self.first_segment_time = first_segment_time
        self.reactor = SimpleNamespace(monotonic=lambda: 0.0, pause=lambda waketime: waketime)
        self.position = list(START_POSITION)
        self.accel = None
        self.moves = []
        self.dwell_time = 0.0
        self._junction_speed = math.inf

    def get_position(self):
        return list(self.position)

    def set_acceleration(self, gcode, accel):
        assert accel != 0.0, 'the host rejects a null acceleration'
        self.accel = abs(accel)

    def limit_next_junction_speed(self, speed):
        self._junction_speed = speed

    def get_last_move_time(self):
        return SEQUENCE_START + self.execution_time()

    # The host calls it with the end time of the last queued move
    def register_lookahead_callback(self, callback):
        callback(SEQUENCE_START + self.first_segment_time)

    def dwell(self, delay):
        self.dwell_time += delay

    def move(self, position, speed):
        assert speed > 0.0, 'the host divides by the speed'
        assert position[1:] == START_POSITION[1:]
        move = {'distance': position[0] - self.position[0], 'accel': self.accel}
        self.moves.append({**move, 'entry_speed': min(speed, self._junction_speed)})
        self.position = list(position)
        self._junction_speed = math.inf

    # Time needed to execute the moves, after checking that each one can reach the entry speed of the next one
    def execution_time(self):
        total_time = self.dwell_time
        speed = 0.0
        for move, next_move in zip(self.moves, [*self.moves[1:], None]):
            assert move['entry_speed'] == pytest.approx(speed, abs=1e-6) or speed == 0.0
            distance = abs(move['distance'])
            reversing = next_move is None or move['distance'] * next_move['distance'] < 0.0
            end_speed = 0.0 if reversing else next_move['entry_speed']
            if abs(end_speed - speed) > 1e-6:
                assert abs(end_speed**2 - speed**2) == pytest.approx(2.0 * move['accel'] * distance, abs=1e-5)
            total_time += 2.0 * distance / (speed + end_speed)
            speed = end_speed
        return total_time


def run_sequence(sequence):
    toolhead = FakeToolhead(sequence[0][0])
    compat = SimpleNamespace(set_toolhead_acceleration=toolhead.set_acceleration, can_limit_junction_speed=lambda: True)
    manager = ResonanceTestManager(toolhead, None, None, compat)
    start_time, end_time = manager._queue_moves((1, 0, 0), sequence, MAX_ACCEL)
    assert start_time == pytest.approx(SEQUENCE_START)
    assert end_time == pytest.approx(SEQUENCE_START + sequence[-1][0])
    return toolhead


# Integrate the accelerations, then stop the toolhead at the maximum acceleration
def expected_motion(sequence):
    position = velocity = last_time = 0.0
    for time, accel, _ in sequence:
        duration = time - last_time
        position += velocity * duration + 0.5 * accel * duration**2
        velocity += accel * duration
        last_time = time
    return position + 0.5 * velocity * abs(velocity) / MAX_ACCEL, last_time + abs(velocity) / MAX_ACCEL


@pytest.mark.parametrize(
    'sequence',
    [
        pytest.param([(0.1, 100.0, 5.0), (0.2, -100.0, 5.0)], id='ends at rest'),
        pytest.param([(0.1, 100.0, 5.0), (0.3, -100.0, 5.0)], id='ends with a negative velocity'),
        pytest.param([(0.1, -100.0, 5.0), (0.3, 100.0, 5.0)], id='ends with a positive velocity'),
        pytest.param([(0.1, 100.0, 5.0), (0.2, 0.0, 5.0), (0.3, -100.0, 5.0)], id='constant velocity'),
        pytest.param([(0.1, 0.0, 5.0), (0.2, 100.0, 5.0), (0.3, -100.0, 5.0)], id='zero acceleration at rest'),
        pytest.param(list(SweepingVibrationGenerator(5.0, 30.0, 80.0, 1.0).gen_test()), id='sweeping'),
    ],
)
def test_moves_follow_the_sequence_and_end_at_rest(sequence):
    toolhead = run_sequence(sequence)
    displacement, duration = expected_motion(sequence)
    assert toolhead.position[0] - START_POSITION[0] == pytest.approx(displacement, abs=1e-6)
    assert toolhead.execution_time() == pytest.approx(duration, abs=1e-6)
