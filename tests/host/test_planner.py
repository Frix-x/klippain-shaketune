"""What the tests of Shake&Tune need from the planner of the host, when their moves are sent as plain G-code"""

import pytest

SETUP = ['G90', 'SET_VELOCITY_LIMIT VELOCITY=400 ACCEL=10000 MINIMUM_CRUISE_RATIO=0 SQUARE_CORNER_VELOCITY=5']


def test_a_line_is_one_move_with_the_given_speed_and_acceleration(run_gcode):
    moves = run_gcode(*SETUP, 'M204 S2000', 'G1 X145 F6000')

    assert len(moves) == 1
    move = moves[0]
    assert (move.start_x, move.start_y, move.start_z) == (125, 125, 20)
    assert (move.direction_x, move.direction_y, move.direction_z) == (1, 0, 0)
    assert (move.start_speed, move.cruise_speed, move.accel) == pytest.approx((0, 100, 2000))
    # 2.5 mm to reach 100 mm/s, and as much to stop
    assert (move.accel_time, move.cruise_time, move.decel_time) == pytest.approx((0.05, 0.15, 0.05))


def test_a_line_can_hold_an_acceleration_and_its_deceleration(run_gcode):
    moves = run_gcode(*SETUP, 'M204 S4000', 'G1 X126 F60000')

    assert len(moves) == 1
    # The speed of the line is never reached: 0.5 mm to accelerate, 0.5 mm to stop
    assert moves[0].cruise_speed == pytest.approx((4000 * 1.0) ** 0.5)
    assert moves[0].cruise_time == pytest.approx(0)
    assert moves[0].accel_time == moves[0].decel_time == pytest.approx(moves[0].cruise_speed / 4000)


def test_lines_in_the_same_direction_follow_each_other_without_a_pause(run_gcode):
    moves = run_gcode(*SETUP, 'M204 S2000', 'G1 X135 F6000', 'M204 S5000', 'G1 X155 F12000', 'G1 X165 F6000')

    assert len(moves) == 3
    for move, next_move in zip(moves, moves[1:]):
        assert next_move.print_time == pytest.approx(move.end_time, abs=1e-9)
        assert next_move.start_speed == pytest.approx(move.end_speed)
    assert [move.accel for move in moves] == pytest.approx([2000, 5000, 5000])
    assert [move.cruise_speed for move in moves] == pytest.approx([100, 200, 100])
    assert moves[-1].end_speed == pytest.approx(0)


# Between two lines in the same direction, the planner only slows down to the speed of the slower line
def test_a_tiny_line_holds_the_lowest_speed_between_two_lines(run_gcode):
    fast_lines = ['G1 X135 F6000', 'G1 X145 F6000']
    moves = run_gcode(*SETUP, 'M204 S2000', *fast_lines)
    assert moves[0].end_speed == pytest.approx(100)

    moves = run_gcode(*SETUP, 'M204 S2000', fast_lines[0], 'G1 X135.000004 F1200', fast_lines[1])
    assert len(moves) == 3
    assert moves[0].end_speed == pytest.approx(20)
    assert (moves[1].start_speed, moves[1].cruise_speed, moves[1].end_speed) == pytest.approx((20, 20, 20))
    assert moves[1].end_time - moves[1].print_time == pytest.approx(0.000004 / 20)
    assert moves[2].start_speed == pytest.approx(20)


def test_a_direction_of_a_belt_is_planned_as_an_axis(run_gcode):
    moves = run_gcode(*SETUP, 'M204 S2000', 'G1 X135 Y115 F6000')

    assert len(moves) == 1
    assert (moves[0].direction_x, moves[0].direction_y) == pytest.approx((0.5**0.5, -(0.5**0.5)))
    assert (moves[0].cruise_speed, moves[0].accel) == pytest.approx((100, 2000))
