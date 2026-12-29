import numpy as np
import pytest

from shaketune.helpers.console_output import ConsoleOutput
from shaketune.helpers.lost_samples import fill_lost_samples, repair_measurements

SAMPLE_RATE = 3200
BLOCK_SIZE = 32  # samples lost together when a message is lost


def sine(freq, duration=20.0):
    times = 100.0 + np.arange(int(duration * SAMPLE_RATE)) / SAMPLE_RATE
    vibration = 1000.0 * np.sin(2 * np.pi * freq * times)
    return np.column_stack([times, vibration, 0 * times, 0 * times + 9800.0])


def lose_blocks(samples, share):
    blocks = np.arange(len(samples)) // BLOCK_SIZE
    lost = np.random.default_rng(1).random(blocks[-1] + 1) < share
    lost[[0, -1]] = False
    return samples[~lost[blocks]]


def main_frequency(samples):
    spectrum = np.abs(np.fft.rfft(samples[:, 1] * np.hanning(len(samples))))
    sample_rate = (len(samples) - 1) / (samples[-1, 0] - samples[0, 0])
    return np.fft.rfftfreq(len(samples), 1 / sample_rate)[np.argmax(spectrum)]


@pytest.fixture
def messages(monkeypatch):
    messages = []
    monkeypatch.setattr(ConsoleOutput, 'print', messages.append)
    return messages


def test_complete_samples_are_not_modified():
    samples = sine(70.0)
    samples[:, 0] += np.random.default_rng(1).normal(0.0, 0.05 / SAMPLE_RATE, len(samples))
    repaired, count = fill_lost_samples(samples)
    assert repaired is samples
    assert count == 0


@pytest.mark.parametrize('share', [0.02, 0.1])
def test_lost_samples_do_not_change_the_frequency(share):
    samples = sine(70.0)
    damaged = lose_blocks(samples, share)
    repaired, count = fill_lost_samples(damaged)

    assert main_frequency(damaged) < 70.0 * (1 - share / 2)
    assert main_frequency(repaired) == pytest.approx(70.0, abs=0.05)
    assert count == len(samples) - len(damaged)
    np.testing.assert_allclose(repaired[:, 0], samples[:, 0], atol=0.01 / SAMPLE_RATE)
    assert np.isin(damaged[:, 0], repaired[:, 0]).all()


def test_mostly_lost_samples_are_an_error():
    samples = sine(70.0, duration=1.0)
    samples[-1, 0] += 3600.0
    with pytest.raises(ValueError, match='More than half'):
        fill_lost_samples(samples)


@pytest.mark.parametrize('stuck_from', [0, 10 * SAMPLE_RATE], ids=['always', 'halfway'])
def test_stuck_accelerometer_is_an_error(stuck_from):
    samples = sine(70.0)
    samples[stuck_from:, 1:] = samples[stuck_from, 1:]
    with pytest.raises(ValueError, match='stopped measuring during belt_A'):
        repair_measurements([{'name': 'belt_A', 'samples': samples}])


def test_measurement_without_samples_is_an_error():
    with pytest.raises(ValueError, match='belt_A does not have any accelerometer sample'):
        repair_measurements([{'name': 'belt_A', 'samples': np.empty((0, 4))}])


def test_short_constant_part_is_accepted():
    samples = sine(70.0)
    samples[: SAMPLE_RATE // 2, 1:] = 0.0
    repair_measurements([{'name': 'belt_A', 'samples': samples}])


def test_user_is_warned_once_for_all_the_measurements(messages):
    measurements = [{'name': f'vib_{index}', 'samples': lose_blocks(sine(70.0), 0.05)} for index in range(3)]
    measurements[1]['sensor'] = {'overflows': 4}
    assert [measurement['name'] for measurement in repair_measurements(measurements)] == ['vib_0', 'vib_1', 'vib_2']
    lost, overflows = messages
    assert 'of the accelerometer samples were lost' in lost
    assert 'was not read fast enough 4 times' in overflows


def test_no_warning_for_good_measurements(messages):
    repair_measurements([{'name': 'belt_A', 'samples': sine(70.0), 'sensor': {'overflows': 0}}])
    assert messages == []
