import numpy as np
import pytest

from shaketune.helpers.common_func import compute_mechanical_parameters, detect_peaks, identify_low_energy_zones
from shaketune.helpers.spectrogram import compute_spectrogram

SAMPLE_RATE = 3200


def test_spectrogram_finds_the_frequency_of_a_sine():
    time = np.arange(SAMPLE_RATE * 4) / SAMPLE_RATE
    data = np.column_stack([time, 1000.0 * np.sin(2 * np.pi * 50.0 * time), np.zeros_like(time), np.zeros_like(time)])
    pdata, _, freqs = compute_spectrogram(data)
    assert freqs[np.argmax(pdata.mean(axis=1))] == pytest.approx(50.0, abs=freqs[1])


def test_spectrogram_rejects_short_recordings():
    data = np.column_stack([np.arange(100) / SAMPLE_RATE, np.zeros((100, 3))])
    with pytest.raises(ValueError):
        compute_spectrogram(data)


def test_detect_peaks_ignores_peaks_below_threshold():
    freqs = np.linspace(0, 200, 401)
    psd = np.exp(-(((freqs - 45) / 3) ** 2)) + 0.6 * np.exp(-(((freqs - 90) / 3) ** 2))
    psd += 0.02 * np.exp(-(((freqs - 150) / 3) ** 2))
    count, _, peak_freqs = detect_peaks(psd, freqs, 0.05)
    assert count == 2
    assert peak_freqs == pytest.approx([45, 90], abs=1.0)


def test_curve_without_any_peak():
    freqs = np.linspace(0, 80, 161)
    count, peaks, peak_freqs = detect_peaks(freqs**2, freqs, 0.05)
    assert count == 0
    assert (freqs**2)[peaks].size == peak_freqs.size == 0


def test_psd_window_overestimates_a_narrow_damping_ratio():
    damping = 0.01
    frequency = 60.0
    time = np.arange(SAMPLE_RATE * 4) / SAMPLE_RATE
    omega = 2 * np.pi * frequency
    ring = np.exp(-damping * omega * time) * np.sin(omega * np.sqrt(1 - damping**2) * time)
    data = np.column_stack([time, ring, np.zeros_like(time), np.zeros_like(time)])
    pdata, _, freqs = compute_spectrogram(data)
    _, zeta, _, _ = compute_mechanical_parameters(pdata.sum(axis=1), freqs)
    # The Kaiser window is wider than this peak, so peak / sqrt(2) still estimates high.
    assert zeta == pytest.approx(0.01827, abs=0.00005)
    assert zeta > damping


def test_mechanical_parameters_of_a_flat_signal_have_no_damping_ratio():
    freqs = np.linspace(0, 200, 401)
    _, zeta, _, _ = compute_mechanical_parameters(np.ones_like(freqs), freqs)
    assert zeta is None


def test_width_of_a_resonance_is_measured_beyond_the_maximum_frequency():
    freqs = np.linspace(0, 400, 801)
    psd = 1 / ((1 - (freqs / 98) ** 2) ** 2 + (0.1 * freqs / 98) ** 2) + 500 * np.exp(-(((freqs - 300) / 2) ** 2))
    fr, zeta, _, _ = compute_mechanical_parameters(psd, freqs, max_freq=100.0)
    assert fr == pytest.approx(98.0, abs=0.5)
    assert zeta == pytest.approx(compute_mechanical_parameters(psd[freqs < 200], freqs[freqs < 200])[1])


@pytest.mark.parametrize('index', [4, 8, 390])
def test_detect_peaks_near_the_ends_of_the_curve(index):
    freqs = np.linspace(0, 200, 401)
    psd = np.exp(-(((np.arange(401) - index) / 3) ** 2))
    _, peaks, _ = detect_peaks(psd, freqs, 0.05, window_size=5, vicinity=15)
    assert list(peaks) == [index]


@pytest.mark.parametrize(
    ('power', 'zones'),
    [([9, 1, 1, 1, 9], [(1, 3)]), ([9, 9, 1, 1, 1], [(2, 4)]), ([9, 9, 9, 9, 1], [(4, 4)])],
    ids=['middle', 'end', 'last point'],
)
def test_low_energy_zones_contain_their_first_and_last_points(power, zones):
    result = identify_low_energy_zones(np.array(power, dtype=float), 0.7)
    assert [(start, end) for start, end, _ in result] == zones
    assert result[0][2] == pytest.approx(100 / 9)
