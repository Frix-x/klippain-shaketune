from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib import pyplot as plt

from shaketune.graph_creators.computation_results import SignalData
from shaketune.graph_creators.computations import belts_computation
from shaketune.graph_creators.computations.belts_computation import BeltsComputation
from shaketune.graph_creators.plotters.belts_plotter import BeltsPlotter


def create_computation():
    return BeltsComputation([], 'corexy', 40.0, None, None, 'test')


def test_offset_table_compares_the_peaks_of_both_belts():
    freqs = np.arange(5) * 10.0
    paired_peaks = [((1, 10.0, 100.0), (3, 30.0, 60.0))]
    belt_a = SignalData(freqs, np.array([0.0, 100.0, 0.0, 5.0, 0.0]), np.array([1]), paired_peaks, [])
    belt_b = SignalData(freqs, np.array([0.0, 5.0, 0.0, 60.0, 0.0]), np.array([3]), paired_peaks, [])

    data = {
        'signal1': belt_a,
        'signal2': belt_b,
        'signal1_belt': 'A',
        'signal2_belt': 'B',
        'max_freq': 40.0,
        'max_scale': None,
    }

    fig, ax = plt.subplots()
    BeltsPlotter()._plot_psd_signals(ax, data)
    cells = ax.tables[0].get_celld()
    plt.close(fig)

    assert [cells[1, column].get_text().get_text() for column in (1, 2)] == ['20.0 Hz', '40.0 %']


def test_belts_without_any_similarity_get_the_worst_health():
    freqs = np.arange(5) * 10.0
    belt_a = SignalData(freqs, np.array([0.0, 100.0, 0.0, 0.0, 0.0]), np.array([1]), [], [1])
    belt_b = SignalData(freqs, np.array([0.0, 0.0, 0.0, 100.0, 0.0]), np.array([3]), [], [3])
    computation = create_computation()

    assert computation._compute_mhi(0.0, belt_a, belt_b) == 'Mechanical health: 0% -- Mechanical issue detected'


@pytest.mark.parametrize(
    ('amplitude', 'health'),
    [
        (1.05, '99% -- Excellent'),
        (1.2, '93% -- Excellent'),
        (1.3, '86% -- Good'),
        (1.5, '71% -- Acceptable'),
        (2.0, '43% -- Likely a mechanical issue'),
    ],
)
def test_health_decreases_when_a_belt_is_stronger(amplitude, health):
    freqs = np.linspace(0, 200, 500)
    psd = 1 / ((1 - (freqs / 100) ** 2) ** 2 + (0.1 * freqs / 100) ** 2)
    belts = [SignalData(freqs, psd * ratio, np.array([250]), [], []) for ratio in (1.0, amplitude**2)]
    computation = create_computation()
    concordance = computation._compute_concordance(belts[0].psd, belts[1].psd) * 100

    assert computation._compute_mhi(concordance, *belts) == f'Mechanical health: {health}'


@pytest.mark.parametrize(
    ('amplitude', 'text'),
    [(1.05, 'with the same strength'), (2.0, 'but belt B is 2.00x stronger'), (0.5, 'but belt A is 2.00x stronger')],
)
def test_belts_strength(amplitude, text):
    assert create_computation()._describe_strength(['A', 'B'], [100.0, 100.0 * amplitude**2]) == text


def test_concordance_decreases_when_a_belt_is_stronger():
    psd = np.exp(-((np.linspace(-5, 5, 200)) ** 2))
    concordances = [create_computation()._compute_concordance(psd, psd * ratio) for ratio in (1.0, 1.5, 4.0)]
    assert concordances[0] == pytest.approx(1.0)
    assert concordances[0] > concordances[1] > concordances[2] > 0.0
    assert create_computation()._compute_concordance(psd, -psd) == 0.0


# The third pair and the unpaired peak each remove 30% of their height
@pytest.mark.parametrize(
    ('third_pair', 'unpaired', 'health'), [(10.0, 50.0, '82% -- Good'), (40.0, 60.0, '70% -- Acceptable')]
)
def test_unexpected_peaks_lower_the_health_according_to_their_height(third_pair, unpaired, health):
    freqs = np.arange(6) * 10.0
    psd = np.array([0.0, 100.0, 80.0, third_pair, unpaired, 0.0])
    pairs = [((index, freqs[index], psd[index]),) * 2 for index in (3, 1, 2)]
    belts = [SignalData(freqs, psd, np.array([1, 2, 3, 4]), pairs, [4]), SignalData(freqs, psd, np.array([]), pairs, [])]

    assert create_computation()._compute_mhi(100.0, *belts) == f'Mechanical health: {health}'


def test_belt_without_any_vibration_is_an_error(monkeypatch):
    freqs = np.linspace(0, 40, 50)
    monkeypatch.setattr(belts_computation, 'get_shaper_calibrate_module', lambda: (None, None))
    monkeypatch.setattr(
        belts_computation,
        'process_accelerometer_data_compat',
        lambda _, data: SimpleNamespace(freq_bins=freqs, get_psd=lambda axis: data[0, 0] * np.ones(50)),
    )
    measurements = [{'name': f'belt_{belt}_1', 'samples': [[energy]]} for belt, energy in (('A', 1.0), ('B', 0.0))]
    with pytest.raises(ValueError, match='did not measure any vibration on belt B'):
        BeltsComputation(measurements, 'corexy', 40.0, None, None, 'test').compute()
