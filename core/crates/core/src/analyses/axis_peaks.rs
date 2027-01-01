//! Peaks of an axis that can move the part, and the resonances behind them

use serde::{Deserialize, Serialize};

use crate::dsp::numeric::max;
use crate::dsp::{Grid, refine_top, separate_tops};
use crate::limits::{PEAK_MIN_FREQ, PEAK_MIN_HEIGHT, PEAK_VALLEY};
use crate::ringing::Resonance;

/// The damping ratio of version 7 is read at 71% of the height of the peak. This gives the one at half of it, which is
/// the damping ratio of the machine
const TO_HALF_POWER: f64 = 1.553_773_974_030_037_3; // 1 / sqrt(sqrt(2) - 1)

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Peak {
    /// Frequency of its top, which is between two points of the spectrum
    pub freq: f64,
    /// Closest position in the spectrum
    pub index: usize,
}

/// Peaks of the spectrum of the three axes together, from the lowest frequency
pub fn find(psd: &[f64], freqs: &Grid) -> Vec<Peak> {
    let first = (0..freqs.len).find(|&index| freqs.value(index) >= PEAK_MIN_FREQ).unwrap_or(freqs.len);
    let tops = separate_tops(psd, first, PEAK_MIN_HEIGHT * max(psd), PEAK_VALLEY);
    tops.into_iter().map(|index| Peak { freq: freqs.start + refine_top(psd, index) * freqs.step, index }).collect()
}

/// Where the resonances come from
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// Read on the spectrum: one resonance for each peak, with a gain from its height. They all have the damping ratio
    /// of the main peak, and none moves against another
    SpectrumEstimate,
}

/// What moves the toolhead after a corner
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Resonances {
    pub origin: Origin,
    /// False when the width of the main peak could not be measured: the damping ratios are then a usual value
    pub damping_measured: bool,
    pub list: Vec<PeakResonance>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeakResonance {
    #[serde(flatten)]
    pub resonance: Resonance,
    /// Position of its peak in the list of the peaks
    pub peak: usize,
}

/// One resonance for each peak. The damping ratio is the one of version 7, or nothing when it could not be measured
pub fn estimate_resonances(psd: &[f64], peaks: &[Peak], damping_ratio: Option<f64>, usual_damping: f64) -> Resonances {
    let weight = |peak: &Peak| psd[peak.index].sqrt() / peak.freq;
    let total: f64 = peaks.iter().map(weight).sum();
    let resonance = |(position, peak): (usize, &Peak)| PeakResonance {
        resonance: Resonance {
            freq: peak.freq,
            damping_ratio: damping_ratio.map_or(usual_damping, |ratio| (ratio * TO_HALF_POWER).min(0.99)),
            gain: weight(peak) / total,
        },
        peak: position,
    };
    Resonances {
        origin: Origin::SpectrumEstimate,
        damping_measured: damping_ratio.is_some(),
        list: peaks.iter().enumerate().map(resonance).collect(),
    }
}
