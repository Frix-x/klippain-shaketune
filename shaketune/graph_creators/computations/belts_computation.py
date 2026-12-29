# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: belts_computation.py
# Description: Computation implementation for belts comparison analysis

from typing import Any, List, NamedTuple, Optional, Tuple

import numpy as np

from ...helpers.stdata import Measurement
from ...helpers.common_func import detect_peaks
from ...helpers.console_output import ConsoleOutput
from .. import get_shaper_calibrate_module, process_accelerometer_data_compat
from ..base_models import GraphMetadata
from ..computation_results import BeltsResult, SignalData

PEAKS_DETECTION_THRESHOLD = 0.1  # Threshold to detect peaks in the PSD signal (10% of max)
MAX_PEAK_DISTANCE = 0.4  # Two peaks further apart than this part of their frequency are not the same peak
EXPECTED_PEAKS = 2  # A belt normally has one or two peaks
EXTRA_PEAK_PENALTY = 15  # Score lost when both belts have an extra peak as high as the main one
PEAK_MISMATCH_PENALTY = 20  # Score lost when a peak as high as the main one is only on one belt
SAME_STRENGTH_RATIO = 1.1  # Amplitude ratio under which the difference between the belts is not significant


class PeakPairingResult(NamedTuple):
    """Result from peak pairing algorithm"""

    paired_peaks: List[Tuple[Tuple[int, float, float], Tuple[int, float, float]]]
    unpaired_peaks1: List[int]
    unpaired_peaks2: List[int]
    mismatch: float  # 0 when both belts have the same peaks, plus 1 for each main peak that is only on one belt


class BeltsComputation:
    """Computation for belts comparison analysis"""

    def __init__(
        self,
        measurements: List[Measurement],
        kinematics: Optional[str],
        max_freq: float,
        test_params: Optional[Any],
        max_scale: Optional[int],
        st_version: str,
    ):
        self.measurements = measurements
        self.kinematics = kinematics
        self.max_freq = max_freq
        self.test_params = test_params
        self.max_scale = max_scale
        self.st_version = st_version

    def compute(self) -> BeltsResult:
        """Perform belts comparison computation"""
        if len(self.measurements) != 2:
            raise ValueError(
                f'This tool needs 2 measurements to work with (one for each belt)! Currently, it has {len(self.measurements)} '
                f'measurements named {[meas.get("name", "unknown") for meas in self.measurements]}'
            )

        datas = [np.asarray(m['samples']) for m in self.measurements if m['samples'] is not None]

        # Get belt names for labels
        belt_info = {'A': ' (axis 1,-1)', 'B': ' (axis 1, 1)'}
        belts = [measurement['name'].split('_')[1] for measurement in self.measurements]
        signal1_belt, signal2_belt = [belt + belt_info.get(belt, '') for belt in belts]

        # Compute calibration data
        common_freqs = np.linspace(0, self.max_freq, 500)
        signal1 = self._compute_signal_data(datas[0], common_freqs, self.max_freq)
        signal2 = self._compute_signal_data(datas[1], common_freqs, self.max_freq)
        del datas

        # Pair peaks
        pairing_result = self._pair_peaks(signal1, signal2)
        signal1 = SignalData(
            freqs=signal1.freqs,
            psd=signal1.psd,
            peaks=signal1.peaks,
            paired_peaks=pairing_result.paired_peaks,
            unpaired_peaks=pairing_result.unpaired_peaks1,
        )
        signal2 = SignalData(
            freqs=signal2.freqs,
            psd=signal2.psd,
            peaks=signal2.peaks,
            paired_peaks=pairing_result.paired_peaks,
            unpaired_peaks=pairing_result.unpaired_peaks2,
        )

        # Compute the belts score if needed (for symmetric kinematics)
        score_text = None
        if self.kinematics in {'limited_corexy', 'corexy', 'limited_corexz', 'corexz'}:
            score_text = self._describe_score(self._compute_score(signal1, signal2, pairing_result.mismatch))
            ConsoleOutput.print(score_text)
            strength = self._describe_strength(belts, [signal1.psd.sum(), signal2.psd.sum()])
            if strength is not None:
                ConsoleOutput.print(strength)

        # Create metadata
        metadata = GraphMetadata(
            title='RELATIVE BELTS CALIBRATION TOOL',
            version=self.st_version,
            additional_info={
                'kinematics': self.kinematics,
                'test_params': self.test_params,
            },
        )

        return BeltsResult(
            metadata=metadata,
            measurements=self.measurements,
            signal1=signal1,
            signal2=signal2,
            signal1_belt=signal1_belt,
            signal2_belt=signal2_belt,
            kinematics=self.kinematics,
            test_params=self.test_params,
            max_freq=self.max_freq,
            max_scale=self.max_scale,
            score_text=score_text,
        )

    def _compute_signal_data(self, data: np.ndarray, common_freqs: np.ndarray, max_freq: float) -> SignalData:
        """Compute signal data from raw measurements"""
        shaper_calibrate, _ = get_shaper_calibrate_module()
        calibration_data = process_accelerometer_data_compat(shaper_calibrate, data)

        freqs = calibration_data.freq_bins[calibration_data.freq_bins <= max_freq]
        psd = calibration_data.get_psd('all')[calibration_data.freq_bins <= max_freq]

        # Re-interpolate the PSD signal to a common frequency range
        interp_psd = np.interp(common_freqs, freqs, psd)

        _, peaks, _ = detect_peaks(
            interp_psd,
            common_freqs,
            PEAKS_DETECTION_THRESHOLD * interp_psd.max(),
            window_size=20,
            vicinity=15,
        )

        return SignalData(freqs=common_freqs, psd=interp_psd, peaks=peaks)

    def _pair_peaks(self, signal1: SignalData, signal2: SignalData) -> PeakPairingResult:
        """Find the pairs of peaks that give the smallest mismatch, in the order of their frequencies"""
        peaks1, peaks2 = [np.sort(signal.peaks) for signal in (signal1, signal2)]
        freqs1, freqs2 = signal1.freqs[peaks1], signal2.freqs[peaks2]
        heights1, heights2 = [s.psd[peaks] / s.psd.max() for s, peaks in ((signal1, peaks1), (signal2, peaks2))]

        # An unpaired peak is compared to a peak without any height, so its mismatch is the square of its height. The
        # mismatch of a pair goes from the difference of height, at the same frequency, to the one of two unpaired peaks
        distances = np.abs(np.subtract.outer(freqs1, freqs2)) / (MAX_PEAK_DISTANCE * np.add.outer(freqs1, freqs2) / 2)
        differences = np.minimum(distances**2, 1)
        pair_mismatches = np.subtract.outer(heights1, heights2) ** 2 + 2 * np.outer(heights1, heights2) * differences

        # Smallest mismatch between the first peaks of each belt, for all the numbers of peaks
        mismatches = np.zeros((len(peaks1) + 1, len(peaks2) + 1))
        mismatches[1:, 0] = np.cumsum(heights1**2)
        mismatches[0, 1:] = np.cumsum(heights2**2)
        for i, j in np.ndindex(pair_mismatches.shape):
            mismatches[i + 1, j + 1] = min(
                mismatches[i, j] + pair_mismatches[i, j],
                mismatches[i, j + 1] + heights1[i] ** 2,
                mismatches[i + 1, j] + heights2[j] ** 2,
            )

        # Follow the smallest mismatches backwards to find the pairs
        pairs = []
        i, j = len(peaks1), len(peaks2)
        while i > 0 and j > 0:
            if np.isclose(mismatches[i, j], mismatches[i - 1, j] + heights1[i - 1] ** 2):
                i -= 1
            elif np.isclose(mismatches[i, j], mismatches[i, j - 1] + heights2[j - 1] ** 2):
                j -= 1
            else:
                i, j = i - 1, j - 1
                pairs.insert(0, (peaks1[i], peaks2[j]))

        return PeakPairingResult(
            paired_peaks=[
                ((p1, signal1.freqs[p1], signal1.psd[p1]), (p2, signal2.freqs[p2], signal2.psd[p2])) for p1, p2 in pairs
            ],
            unpaired_peaks1=[peak for peak in peaks1 if peak not in [pair[0] for pair in pairs]],
            unpaired_peaks2=[peak for peak in peaks2 if peak not in [pair[1] for pair in pairs]],
            mismatch=float(mismatches[-1, -1]),
        )

    def _compute_overlap(self, psd1: np.ndarray, psd2: np.ndarray) -> float:
        """Compute how much the curves overlap, in %: their common area, compared to their mean area"""
        return 100 * 2 * np.minimum(psd1, psd2).sum() / (psd1.sum() + psd2.sum())

    def _describe_strength(self, belts: List[str], energies: List[float]) -> Optional[str]:
        """Compare the vibration amplitude of the belts, which is the square root of their energy"""
        ratio = np.sqrt(max(energies) / min(energies))
        if ratio < SAME_STRENGTH_RATIO:
            return None
        return f'Belt {belts[int(np.argmax(energies))]} vibrates {ratio:.1f}x more than the other one'

    def _compute_score(self, signal1: SignalData, signal2: SignalData, mismatch: float) -> float:
        """Compute the belts score: the overlap of the curves, lowered by the unexpected peaks"""
        extra_peaks = 0.0
        for signal in (signal1, signal2):
            heights = np.sort(signal.psd[signal.peaks] / signal.psd.max())[::-1]
            extra_peaks += np.sum(heights[EXPECTED_PEAKS:] ** 2) / 2  # Mean of both belts
        penalty = EXTRA_PEAK_PENALTY * extra_peaks + PEAK_MISMATCH_PENALTY * mismatch
        return max(0.0, self._compute_overlap(signal1.psd, signal2.psd) - penalty)

    def _describe_score(self, score: float) -> str:
        """Describe the belts score, which depends on the tension of the belts and on the mechanics"""
        ranges = [
            (90, 'Excellent'),
            (80, 'Good'),
            (65, 'Acceptable'),
            (45, 'Possible tension or mechanical problem'),
            (25, 'Likely a tension or mechanical problem'),
        ]
        description = next((text for lower, text in ranges if score > lower), 'Tension or mechanical problem detected')
        return f'Belts score: {score:.0f}% -- {description}'
