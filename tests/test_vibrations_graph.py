from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib import pyplot as plt

from shaketune.graph_creators.computations import vibrations_computation
from shaketune.graph_creators.computations.vibrations_computation import VibrationsComputation
from shaketune.graph_creators.plotters.vibrations_plotter import VibrationsPlotter

FREQS = np.linspace(0, 200, 201)
SPEEDS = np.arange(0.0, 100.0)


def resonance(freq):
    return np.exp(-(((FREQS - freq) / 5) ** 2))


@pytest.fixture
def computation():
    return VibrationsComputation([], 'corexy', 3000, 200.0, None, 'test')


def test_motor_profiles_are_weighted_by_the_energy_at_their_angle(computation):
    psds = {45: {100.0: resonance(60)}, 135: {100.0: resonance(120)}}
    all_angles = np.linspace(0, 360, 720)
    # Only the 45 degrees motor vibrates
    all_angles_energy = np.where(np.abs(all_angles - 45) < 5, 1.0, 0.0)

    profiles, combined = computation._compute_motor_profiles(FREQS, psds, all_angles, all_angles_energy, [45, 135])

    assert combined == pytest.approx(profiles[45])


def test_good_speeds_are_sorted_from_best_to_worse(computation):
    ranges = [(10, 20, 30.0), (40, 60, 10.0), (80, 90, 20.0)]
    result = computation._filter_and_split_ranges(SPEEDS, ranges, {50.0: 50}, 3)
    assert result == [(40, 47, 10.0), (54, 60, 10.0), (80, 90, 20.0), (10, 20, 30.0)]


def test_no_good_speed_is_left_when_a_peak_covers_the_only_range(computation):
    assert computation._filter_and_split_ranges(SPEEDS, [(48, 52, 10.0)], {50.0: 50}, 3) == []


def test_graph_is_created_without_any_good_speed(monkeypatch):
    # The energy of each measurement is given by its first sample
    monkeypatch.setattr(vibrations_computation, 'get_shaper_calibrate_module', lambda: (None, None))
    monkeypatch.setattr(
        vibrations_computation,
        'process_accelerometer_data_compat',
        lambda _, data: SimpleNamespace(freq_bins=FREQS, psd_sum=data[0, 1] * resonance(60)),
    )
    monkeypatch.setattr(vibrations_computation, 'identify_low_energy_zones', lambda *args: [])
    measurements = [
        {'name': f'vib_an{angle}_00sp{speed}_00_20261227_170000', 'samples': [[0.0, 1.0 + speed / angle, 0.0, 0.0]]}
        for angle in (45, 135)
        for speed in range(20, 60, 5)
    ]

    result = VibrationsComputation(measurements, 'corexy', 3000, 200.0, None, 'test').compute()
    fig = VibrationsPlotter().plot(result)
    labels = [text.get_text() for ax in fig.axes if ax.get_legend() for text in ax.get_legend().get_texts()]
    plt.close(fig)

    assert result.good_speeds == []
    assert not any(label.startswith('Zone') for label in labels)


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('vib_an45_00sp3_50_20261227_170000', (45.0, 3.5)),
        ('vib_an45_00sp3_00_20261227_170000', (45.0, 3.0)),
        ('vib_an22_50sp120_25', (22.5, 120.25)),
    ],
)
def test_angle_and_speed_keep_their_decimals(computation, name, expected):
    assert computation._extract_angle_and_speed(name) == expected


def test_symmetry_of_unrelated_motors_is_a_number(computation):
    angles = np.linspace(0, 360, 720)
    speeds = np.linspace(0, 1, 50)
    spectrogram = np.where(((angles > 0) & (angles < 90))[:, None], speeds, 1 - speeds)
    symmetry = computation._compute_symmetry_analysis(angles, spectrogram, [45, 135])
    assert 0 <= symmetry <= 100


@pytest.mark.parametrize('period_length', [0.2, 2.0], ids=['shorter than a window', 'several windows'])
def test_only_the_constant_speed_phases_are_analyzed(computation, period_length):
    sample_rate = 3200
    times = 100.0 + np.arange(0, 2 * period_length + 1.5, 1 / sample_rate)
    periods = [[100.5, 100.5 + period_length], [101.0 + period_length, 101.0 + 2 * period_length]]
    steady = np.any([(times >= start) & (times < end) for start, end in periods], axis=0)
    vibration = 300.0 * np.sin(2 * np.pi * 80.0 * times)
    samples = np.column_stack([times, np.where(steady, vibration, 50000.0), vibration * 0, times * 0 + 9800.0])

    freqs, psd = computation._compute_steady_psd(samples, periods)

    assert freqs[np.argmax(psd)] == pytest.approx(80.0, abs=1.0)
    assert np.sum(psd) * freqs[1] == pytest.approx(300.0**2 / 2, rel=0.02)


def test_missing_samples_at_constant_speed_are_an_error(computation):
    samples = np.column_stack([np.linspace(0.0, 1.0, 100)] * 4)
    with pytest.raises(ValueError, match='at constant speed'):
        computation._compute_steady_psd(samples, [[5.0, 6.0]])
