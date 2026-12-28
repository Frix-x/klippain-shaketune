import numpy as np
import pytest

from shaketune.helpers.common_func import compute_mechanical_parameters, detect_peaks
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


def test_damping_ratio_from_half_power_bandwidth():
    freqs = np.linspace(40, 80, 4001)
    damping = 0.05
    ratio = freqs / 60
    # Power response of a single damped oscillator driven by white noise
    psd = 1 / ((1 - ratio**2) ** 2 + (2 * damping * ratio) ** 2)
    _, zeta, _, _ = compute_mechanical_parameters(psd, freqs)
    assert zeta == pytest.approx(damping, rel=0.001)


def test_mechanical_parameters_of_a_flat_signal_have_no_damping_ratio():
    freqs = np.linspace(0, 200, 401)
    _, zeta, _, _ = compute_mechanical_parameters(np.ones_like(freqs), freqs)
    assert zeta is None


@pytest.mark.parametrize('index', [4, 8, 390])
def test_detect_peaks_near_the_ends_of_the_curve(index):
    freqs = np.linspace(0, 200, 401)
    psd = np.exp(-(((np.arange(401) - index) / 3) ** 2))
    _, peaks, _ = detect_peaks(psd, freqs, 0.05, window_size=5, vicinity=15)
    assert list(peaks) == [index]
