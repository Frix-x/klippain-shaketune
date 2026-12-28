from types import SimpleNamespace

import pytest

from shaketune.helpers.recorder import find_axis_accelerometer


@pytest.mark.parametrize(
    'chips, expected',
    [
        ([('xy', 'head'), ('z', '')], {'x': 'head', 'y': 'head', 'xy': 'head'}),
        ([('x', 'head'), ('y', 'bed')], {'x': 'head', 'y': 'bed', 'xy': None}),
        ([('xy', 'first'), ('xy', 'second')], {'x': 'first', 'y': 'first', 'xy': 'first'}),
        ([('xyz', 'head')], {'x': 'head', 'y': 'head', 'xy': 'head'}),
        ([('y', 'bed'), ('xz', 'head')], {'x': 'head', 'y': 'bed', 'xy': None}),
        ([('z', 'bed')], {'x': None, 'corexz_x': None}),
    ],
)
def test_chip_measures_all_the_requested_axes(chips, expected):
    printer = SimpleNamespace(lookup_object=lambda name: SimpleNamespace(accel_chip_names=chips))
    assert {axis: find_axis_accelerometer(printer, axis) for axis in expected} == expected
