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
    assert result == [(40, 46, 10.0), (54, 60, 10.0), (80, 90, 20.0), (10, 20, 30.0)]


def test_single_good_speed_beside_a_peak_is_kept(computation):
    result = computation._filter_and_split_ranges(SPEEDS, [(46, 54, 10.0)], {50.0: 50}, 3)
    assert result == [(46, 46, 10.0), (54, 54, 10.0)]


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
    signal = np.full_like(times, 50000.0)
    for (start, end), freq, amplitude in zip(periods, (80.0, 300.0), (300.0, 200.0)):
        steady = (times >= start) & (times < end)
        signal[steady] = amplitude * np.sin(2 * np.pi * freq * times[steady])
    samples = np.column_stack([times, signal, times * 0, times * 0 + 9800.0])

    freqs, psd = computation._compute_steady_psd(samples, periods)

    # Each phase is half of the average, and the energy of a sine is half of its squared amplitude
    energies = [np.sum(psd[np.abs(freqs - freq) < 50]) * freqs[1] for freq in (80.0, 300.0)]
    assert energies == pytest.approx([300.0**2 / 4, 200.0**2 / 4], rel=0.02)
    assert np.sum(psd) * freqs[1] == pytest.approx(sum(energies), rel=0.02)


def test_missing_samples_at_constant_speed_are_an_error(computation):
    samples = np.column_stack([np.linspace(0.0, 1.0, 100)] * 4)
    with pytest.raises(ValueError, match='at constant speed'):
        computation._compute_steady_psd(samples, [[5.0, 6.0]])


def compute_energies(computation, energies):
    speeds = sorted({speed for curve in energies.values() for speed in curve})
    return computation._compute_dir_speed_spectrogram(speeds, energies, 'corexy', [45, 135])[2]


def test_energies_are_never_negative(computation):
    curve = {20.0: 1.0, 30.0: 4.0, 40.0: 9.0}
    assert compute_energies(computation, {45: curve, 135: curve}).min() >= 0.0


def test_speed_missing_on_one_motor_is_interpolated(computation):
    curve = {20.0: 10.0, 30.0: 20.0, 40.0: 30.0}
    without = {speed: energy for speed, energy in curve.items() if speed != 30.0}
    complete = compute_energies(computation, {45: curve, 135: curve})
    assert compute_energies(computation, {45: without, 135: curve}) == pytest.approx(complete)


def test_motor_profiles_are_flat_up_to_both_ends(computation):
    psds = {45: {100.0: np.ones_like(FREQS)}, 135: {100.0: np.ones_like(FREQS)}}
    angles = np.linspace(0, 360, 720)
    profiles, _ = computation._compute_motor_profiles(FREQS, psds, angles, np.ones_like(angles), [45, 135])
    assert profiles[45] == pytest.approx(np.ones_like(FREQS))
