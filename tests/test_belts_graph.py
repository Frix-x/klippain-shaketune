import numpy as np
import pytest
from matplotlib import pyplot as plt

from shaketune.graph_creators.computation_results import SignalData
from shaketune.graph_creators.computations.belts_computation import BeltsComputation
from shaketune.graph_creators.plotters.belts_plotter import BeltsPlotter
from shaketune.helpers.common_func import detect_peaks

FREQS = np.linspace(0, 200, 500)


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


def resonance(frequency):
    return 1 / ((1 - (FREQS / frequency) ** 2) ** 2 + (0.1 * FREQS / frequency) ** 2)


def gaussian(frequency, height=1.0):
    return height * np.exp(-(((FREQS - frequency) / 4) ** 2))


def bumps(**heights):
    return sum(gaussian(int(name[1:]), height) for name, height in heights.items())


def create_signal(psd):
    return SignalData(FREQS, psd, detect_peaks(psd, FREQS, 0.1 * psd.max(), window_size=20, vicinity=15)[1])


def compute_health(psd1, psd2):
    computation = create_computation()
    signals = create_signal(psd1), create_signal(psd2)
    return computation._compute_health(*signals, computation._pair_peaks(*signals).mismatch)


def health(psd1, psd2):
    return create_computation()._describe_health(compute_health(psd1, psd2))


@pytest.mark.parametrize(
    ('amplitude', 'expected'),
    [
        (1.0, '100% -- Excellent'),
        (1.05, '95% -- Excellent'),
        (1.2, '82% -- Good'),
        (1.4, '68% -- Acceptable'),
        (1.6, '56% -- Potential signs of a mechanical issue'),
        (2.0, '40% -- Likely a mechanical issue'),
        (3.0, '20% -- Mechanical issue detected'),
    ],
)
def test_health_decreases_when_a_belt_is_stronger(amplitude, expected):
    psd = resonance(100)
    assert health(psd, psd * amplitude**2) == health(psd * amplitude**2, psd) == f'Mechanical health: {expected}'


@pytest.mark.parametrize(
    ('heights', 'expected'),
    [
        ({'f50': 1.0}, '100% -- Excellent'),
        ({'f30': 0.8, 'f60': 1.0}, '100% -- Excellent'),
        ({'f30': 0.8, 'f60': 1.0, 'f100': 0.2}, '99% -- Excellent'),
        ({'f30': 0.8, 'f60': 1.0, 'f100': 0.5}, '96% -- Excellent'),
        ({'f30': 1.0, 'f60': 1.0, 'f100': 1.0}, '85% -- Good'),
        ({'f30': 1.0, 'f60': 1.0, 'f100': 1.0, 'f140': 1.0}, '70% -- Acceptable'),
    ],
)
def test_more_than_two_pairs_of_peaks_lower_the_health_of_identical_belts(heights, expected):
    psd = bumps(**heights)
    assert health(psd, psd) == f'Mechanical health: {expected}'


@pytest.mark.parametrize('height', [0.2, 0.5, 0.9])
def test_peak_on_one_belt_lowers_the_health_more_than_the_same_peak_on_both(height):
    belt, belt_with_peak = bumps(f30=1.0, f60=1.0), bumps(f30=1.0, f60=1.0, f100=height)
    overlap = create_computation()._compute_overlap(belt, belt_with_peak)
    assert compute_health(belt_with_peak, belt_with_peak) == pytest.approx(100 - 15 * height**2, abs=0.2)
    assert compute_health(belt, belt_with_peak) == pytest.approx(overlap - 27.5 * height**2, abs=0.2)


def test_health_changes_smoothly_with_the_height_of_a_peak_on_one_belt():
    belt = bumps(f30=1.0, f60=1.0)
    scores = [compute_health(belt, belt + bumps(f100=height)) for height in np.linspace(0, 1, 101)]
    assert scores == sorted(scores, reverse=True)
    assert np.max(-np.diff(scores)) < 1.5


def test_health_changes_smoothly_with_the_distance_between_two_peaks():
    distances = np.arange(0, 40, 0.1)
    scores = [compute_health(gaussian(30) + gaussian(80, 0.5), gaussian(30) + gaussian(80 + d, 0.5)) for d in distances]
    assert np.max(np.abs(np.diff(scores))) < 3


def test_health_decreases_with_the_distance_between_the_peaks():
    computation = create_computation()
    overlaps = [computation._compute_overlap(resonance(60), resonance(60 + distance)) for distance in (0, 1, 3, 10, 60)]
    assert overlaps[0] == pytest.approx(100.0)
    assert overlaps == sorted(overlaps, reverse=True)
    assert overlaps[-1] < 25


@pytest.mark.parametrize(
    ('amplitude', 'text'),
    [
        (1.05, None),
        (2.0, 'Belt B vibrates 2.0x more than the other one'),
        (0.5, 'Belt A vibrates 2.0x more than the other one'),
    ],
)
def test_belts_strength(amplitude, text):
    assert create_computation()._describe_strength(['A', 'B'], [100.0, 100.0 * amplitude**2]) == text


@pytest.mark.parametrize(
    ('belt_a', 'belt_b', 'pairs', 'unpaired'),
    [
        ({'f37': 0.7, 'f53': 1.0}, {'f39': 0.7, 'f56': 1.0}, [(37, 39), (53, 56)], ([], [])),
        ({'f50': 1.0}, {'f65': 1.0}, [(50, 65)], ([], [])),
        ({'f50': 1.0}, {'f80': 1.0}, [], ([50], [80])),
        ({'f100': 1.0}, {'f125': 1.0}, [(100, 125)], ([], [])),
        ({'f37': 0.7, 'f53': 1.0}, {'f53': 1.0}, [(53, 53)], ([37], [])),
        ({'f40': 1.0, 'f60': 1.0}, {'f50': 1.0, 'f70': 1.0}, [(40, 50), (60, 70)], ([], [])),
    ],
    ids=['small_shift', 'large_shift', 'too_far', 'high_frequency', 'missing_peak', 'not_the_closest_peak'],
)
def test_peaks_are_paired_with_the_best_overall_match(belt_a, belt_b, pairs, unpaired):
    signals = create_signal(bumps(**belt_a)), create_signal(bumps(**belt_b))
    result = create_computation()._pair_peaks(*signals)
    assert [(peak1[1], peak2[1]) for peak1, peak2 in result.paired_peaks] == [pytest.approx(p, abs=0.5) for p in pairs]
    assert FREQS[np.array(result.unpaired_peaks1, dtype=int)] == pytest.approx(unpaired[0], abs=0.5)
    assert FREQS[np.array(result.unpaired_peaks2, dtype=int)] == pytest.approx(unpaired[1], abs=0.5)
