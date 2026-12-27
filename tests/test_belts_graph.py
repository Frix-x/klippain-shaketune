import numpy as np
from matplotlib import pyplot as plt

from shaketune.graph_creators.computation_results import SignalData
from shaketune.graph_creators.computations.belts_computation import BeltsComputation
from shaketune.graph_creators.plotters.belts_plotter import BeltsPlotter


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
    computation = BeltsComputation([], 'corexy', 40.0, None, None, 'test')

    assert computation._compute_mhi(0.0, belt_a, belt_b) == 'Mechanical issue detected'
