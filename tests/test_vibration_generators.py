import types

import pytest

from shaketune.helpers.resonance_test import (
    BaseVibrationGenerator,
    StaticFrequencyVibrationGenerator,
    SweepingVibrationGenerator,
)

GENERATORS = [
    BaseVibrationGenerator(5.0, 130.0, 60.0, 1.0),
    SweepingVibrationGenerator(5.0, 130.0, 60.0, 1.0, 400.0, 1.2),
    SweepingVibrationGenerator(5.0, 130.0, 60.0, 1.0, 400.0, 0.0),
    StaticFrequencyVibrationGenerator(40.0, 60.0, 10.0),
]


@pytest.mark.parametrize('generator', GENERATORS)
def test_segments_are_generated_one_by_one_within_the_announced_limit(generator):
    segments = generator.gen_test()
    assert isinstance(segments, types.GeneratorType)
    times, accels, _ = zip(*segments)
    assert all(a < b for a, b in zip(times, times[1:]))
    highest = max(abs(accel) for accel in accels)
    assert 0.98 * generator.get_max_accel() <= highest <= generator.get_max_accel() + 0.001


def test_sweep_covers_the_frequency_range_at_the_requested_rate():
    segments = list(BaseVibrationGenerator(5.0, 130.0, 60.0, 1.0).gen_test())
    assert segments[0][2] == 5.0
    assert segments[-1][2] == pytest.approx(130.0, abs=0.02)
    assert segments[-1][0] == pytest.approx(125.0, abs=0.1)
