//! Comparison of the vibrations of both belts

use serde::{Deserialize, Serialize};

use super::{Summary, check_max_freq, check_sweep, compute_spectrum, find_kinematics};
use crate::Error;
use crate::compact;
use crate::dsp::numeric::{interp_all, max};
use crate::dsp::{Grid, PeakDetection, detect_peaks};
use crate::limits::{
    BELTS_ACCEPTABLE, BELTS_EXCELLENT, BELTS_GOOD, BELTS_LIKELY_PROBLEM, BELTS_POSSIBLE_PROBLEM, BELTS_SAME_STRENGTH,
    BELTS_TOO_WEAK,
};
use crate::recording::{Belt, Measurement, Recording, Subject};

const GRAPH_POINTS: usize = 500;
const PEAKS_DETECTION_THRESHOLD: f64 = 0.1; // relative to the highest value of the spectrum
/// Two peaks further apart than this part of their frequency are not the same peak
const MAX_PEAK_DISTANCE: f64 = 0.4;
/// A belt normally has one or two peaks
const EXPECTED_PEAKS: usize = 2;
/// Score lost when both belts have an extra peak as high as the main one
const EXTRA_PEAK_PENALTY: f64 = 15.0;
/// Score lost when a peak as high as the main one is only on one belt
const PEAK_MISMATCH_PENALTY: f64 = 20.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Parameters {
    /// The belts can only be compared when the kinematics is symmetric
    pub kinematics: Option<String>,
    pub max_freq: f64,
}

impl Default for Parameters {
    fn default() -> Self {
        Self { kinematics: None, max_freq: 200.0 }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Data {
    pub freqs: Grid,
    pub belts: [BeltSpectrum; 2],
    /// Same peaks on both belts, in the order of their frequencies
    pub paired_peaks: Vec<PeakPair>,
    /// Where both belts are under this value, they are too weak to be compared
    pub weak_threshold: f64,
    /// Missing when the belts are not expected to be similar with this kinematics
    pub comparison: Option<Comparison>,
}

#[derive(Clone, Debug, Serialize)]
pub struct BeltSpectrum {
    pub belt: Belt,
    #[serde(serialize_with = "compact::curve")]
    pub psd: Vec<f64>,
    /// Positions of the peaks in `freqs`
    pub peaks: Vec<usize>,
    pub unpaired_peaks: Vec<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PeakPair {
    /// Positions of the peak of each belt in `freqs`
    pub positions: [usize; 2],
    pub freq_delta: f64,
    /// Difference between the heights, in percent of the highest value of both spectrums
    pub amplitude_delta: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Comparison {
    /// Tells if both belts behave in the same way with clean resonances, in percent
    pub score: f64,
    pub score_level: ScoreLevel,
    /// Common area of both curves, compared to their mean area, in percent
    pub overlap: f64,
    /// 0 when both belts have the same peaks, plus 1 for each main peak that is only on one belt
    pub mismatch: f64,
    /// Vibration amplitude of the strongest belt relative to the other one
    pub strength_ratio: f64,
    /// Missing when the difference is not significant
    pub stronger_belt: Option<Belt>,
    pub good_zone: GoodZone,
}

/// Limit of the good values when the spectrum of a belt is drawn against the other one: `x + height * exp(-x / decay)`
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct GoodZone {
    pub height: f64,
    pub decay: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreLevel {
    Excellent,
    Good,
    Acceptable,
    PossibleProblem,
    LikelyProblem,
    ProblemDetected,
}

pub fn compute(recording: &mut Recording, parameters: &Parameters) -> Result<Data, Error> {
    check_max_freq(parameters.max_freq)?;
    let mut belts = Vec::new();
    while let Some(measurement) = recording.next_measurement()? {
        check_sweep(&measurement, &recording.context.test)?;
        belts.push(analyze_belt(&measurement, parameters.max_freq)?);
    }
    let mut belts: [BeltSpectrum; 2] = belts
        .try_into()
        .map_err(|belts: Vec<BeltSpectrum>| Error::WrongMeasurementCount { expected: 2, found: belts.len() })?;

    let freqs = Grid::between(0.0, parameters.max_freq, GRAPH_POINTS);
    let highest = max(&belts[0].psd).max(max(&belts[1].psd));
    let (positions, mismatch) = pair_peaks(&freqs, &belts);
    for (belt, side) in belts.iter_mut().zip([0, 1]) {
        belt.unpaired_peaks.retain(|peak| !positions.iter().any(|pair| pair[side] == *peak));
    }
    let describe_pair = |&[first, second]: &[usize; 2]| PeakPair {
        positions: [first, second],
        freq_delta: (freqs.value(second) - freqs.value(first)).abs(),
        amplitude_delta: (belts[1].psd[second] - belts[0].psd[first]).abs() / highest * 100.0,
    };
    let paired_peaks = positions.iter().map(describe_pair).collect();
    let is_symmetric = matches!(
        find_kinematics(recording, &parameters.kinematics),
        Some("corexy" | "limited_corexy" | "corexz" | "limited_corexz")
    );
    let comparison = is_symmetric.then(|| compare(&belts, mismatch, highest));
    Ok(Data { freqs, belts, paired_peaks, weak_threshold: BELTS_TOO_WEAK * highest, comparison })
}

fn analyze_belt(measurement: &Measurement, max_freq: f64) -> Result<BeltSpectrum, Error> {
    let freqs = Grid::between(0.0, max_freq, GRAPH_POINTS);
    let Subject::Belt(belt) = measurement.subject else {
        return Err(Error::UnexpectedMeasurement(measurement.name.clone()));
    };
    let mut spectrum = compute_spectrum(measurement)?;
    spectrum.truncate(max_freq);
    let psd = interp_all(&freqs.values(), &spectrum.freqs.values(), &spectrum.sum);
    let detection = PeakDetection {
        threshold: PEAKS_DETECTION_THRESHOLD * max(&psd),
        relative_height: None,
        window_size: 20,
        vicinity: 15,
    };
    let peaks = detect_peaks(&psd, &detection);
    Ok(BeltSpectrum { belt, psd, unpaired_peaks: peaks.clone(), peaks })
}

/// Find the pairs of peaks that give the smallest mismatch, in the order of their frequencies
fn pair_peaks(freqs: &Grid, belts: &[BeltSpectrum; 2]) -> (Vec<[usize; 2]>, f64) {
    let [first, second] = belts.each_ref().map(|belt| {
        let highest = max(&belt.psd);
        let mut peaks = belt.peaks.clone();
        peaks.sort_unstable();
        peaks
            .into_iter()
            .map(|index| Peak { index, freq: freqs.value(index), height: belt.psd[index] / highest })
            .collect()
    });
    let (first, second): (Vec<Peak>, Vec<Peak>) = (first, second);

    // Smallest mismatch between the first peaks of each belt, for all the numbers of peaks. An unpaired peak is compared
    // to a peak without any height, so its mismatch is the square of its height
    let mut mismatches = vec![vec![0.0; second.len() + 1]; first.len() + 1];
    for (i, peak) in first.iter().enumerate() {
        mismatches[i + 1][0] = mismatches[i][0] + peak.height.powi(2);
    }
    for (j, peak) in second.iter().enumerate() {
        mismatches[0][j + 1] = mismatches[0][j] + peak.height.powi(2);
    }
    for (i, peak1) in first.iter().enumerate() {
        for (j, peak2) in second.iter().enumerate() {
            mismatches[i + 1][j + 1] = (mismatches[i][j] + peak1.mismatch(peak2))
                .min(mismatches[i][j + 1] + peak1.height.powi(2))
                .min(mismatches[i + 1][j] + peak2.height.powi(2));
        }
    }

    // Follow the smallest mismatches backwards to find the pairs
    let mut pairs = Vec::new();
    let (mut i, mut j) = (first.len(), second.len());
    while i > 0 && j > 0 {
        if is_close(mismatches[i][j], mismatches[i - 1][j] + first[i - 1].height.powi(2)) {
            i -= 1;
        } else if is_close(mismatches[i][j], mismatches[i][j - 1] + second[j - 1].height.powi(2)) {
            j -= 1;
        } else {
            (i, j) = (i - 1, j - 1);
            pairs.push([first[i].index, second[j].index]);
        }
    }
    pairs.reverse();
    (pairs, mismatches[first.len()][second.len()])
}

/// Peak of a belt, with its height relative to the highest one
struct Peak {
    index: usize,
    freq: f64,
    height: f64,
}

impl Peak {
    /// It goes from the difference of height, at the same frequency, to the mismatch of two unpaired peaks
    fn mismatch(&self, other: &Peak) -> f64 {
        let distance = (self.freq - other.freq).abs() / (MAX_PEAK_DISTANCE * (self.freq + other.freq) / 2.0);
        (self.height - other.height).powi(2) + 2.0 * self.height * other.height * distance.powi(2).min(1.0)
    }
}

/// Same tolerance as `numpy.isclose`
fn is_close(value: f64, expected: f64) -> bool {
    (value - expected).abs() <= 1e-8 + 1e-5 * expected.abs()
}

fn compare(belts: &[BeltSpectrum; 2], mismatch: f64, highest: f64) -> Comparison {
    let [first, second] = belts;
    let [energy1, energy2] = [first, second].map(|belt| belt.psd.iter().sum::<f64>());
    let strength_ratio = (energy1.max(energy2) / energy1.min(energy2)).sqrt();
    let strongest = if energy1 >= energy2 { first } else { second };

    let common: f64 = first.psd.iter().zip(&second.psd).map(|(power1, power2)| power1.min(*power2)).sum();
    let overlap = 100.0 * 2.0 * common / (energy1 + energy2);
    let extra_peaks = (extra_peaks(first) + extra_peaks(second)) / 2.0;
    let score = (overlap - EXTRA_PEAK_PENALTY * extra_peaks - PEAK_MISMATCH_PENALTY * mismatch).max(0.0);
    Comparison {
        score,
        score_level: score_level(score),
        overlap,
        mismatch,
        strength_ratio,
        stronger_belt: (strength_ratio >= BELTS_SAME_STRENGTH).then_some(strongest.belt),
        good_zone: GoodZone { height: 0.35 * highest, decay: 0.6 * highest },
    }
}

/// The highest peaks are expected. The other ones count with the square of their height, to ignore the small ones
fn extra_peaks(belt: &BeltSpectrum) -> f64 {
    let highest = max(&belt.psd);
    let mut heights: Vec<f64> = belt.peaks.iter().map(|&peak| belt.psd[peak] / highest).collect();
    heights.sort_by(|a, b| b.total_cmp(a));
    heights.iter().skip(EXPECTED_PEAKS).map(|height| height.powi(2)).sum()
}

fn score_level(score: f64) -> ScoreLevel {
    match score {
        score if score > BELTS_EXCELLENT => ScoreLevel::Excellent,
        score if score > BELTS_GOOD => ScoreLevel::Good,
        score if score > BELTS_ACCEPTABLE => ScoreLevel::Acceptable,
        score if score > BELTS_POSSIBLE_PROBLEM => ScoreLevel::PossibleProblem,
        score if score > BELTS_LIKELY_PROBLEM => ScoreLevel::LikelyProblem,
        _ => ScoreLevel::ProblemDetected,
    }
}

impl Data {
    pub fn summary(&self) -> Summary {
        let mut summary = Summary::new();
        if let Some(comparison) = &self.comparison {
            summary.insert("belts_strength_ratio", comparison.strength_ratio);
            summary.insert("belts_score", comparison.score);
        }
        summary
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_level_starts_above_its_limit() {
        let levels = [
            (100.0, ScoreLevel::Excellent),
            (90.0, ScoreLevel::Good),
            (80.0, ScoreLevel::Acceptable),
            (65.0, ScoreLevel::PossibleProblem),
            (45.0, ScoreLevel::LikelyProblem),
            (25.0, ScoreLevel::ProblemDetected),
        ];
        for pair in levels.windows(2) {
            let ((_, above), (limit, level)) = (pair[0], pair[1]);
            assert_eq!((score_level(limit + 0.01), score_level(limit)), (above, level), "{limit}");
        }
        assert_eq!(score_level(0.0), ScoreLevel::ProblemDetected);
    }
}
