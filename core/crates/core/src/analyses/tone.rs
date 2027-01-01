//! A tone that stays at one frequency during a whole test, as a fan makes. The test vibrates at each frequency for a
//! short time only, so the median over the time of a frequency is what was there without the test.

use serde::Serialize;

use super::Confidence;
use crate::dsp::Grid;
use crate::dsp::numeric::median;
use crate::limits::{FAN_CLEAR_RATIO, FAN_MIN_RATIO, FAN_NEAR_PEAK};

/// Frequencies on each side of a tone that its window of analysis fills
const GUARD: usize = 1;
/// Frequencies on each side that a tone is compared with. A resonance is wider than them, and a tone is not
const NEIGHBOURS: usize = 4;
/// Fewer spectrums cannot tell a constant tone from the test
const MIN_SPECTRUMS: usize = 8;

/// The strongest constant tone of a test
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Tone {
    pub freq: f64,
    /// Its level compared to the one of its neighbour frequencies
    pub ratio: f64,
    /// How sure it is that something turns, such as a fan. Missing when the tone is too weak to say so
    pub fan: Option<Confidence>,
    /// It is close enough to the main peak to change its height
    pub near_main_peak: bool,
}

/// `history` has the spectrum at each time
pub fn find(history: &[Vec<f64>], freqs: &Grid, main_resonance: f64) -> Option<Tone> {
    if history.len() < MIN_SPECTRUMS || freqs.len <= 2 * NEIGHBOURS {
        return None;
    }
    let level = |index: usize| median(&history.iter().filter_map(|row| row.get(index).copied()).collect::<Vec<f64>>());
    let levels: Vec<f64> = (0..freqs.len).map(level).collect();
    let ratio = |index: usize| {
        let around = [&levels[index - NEIGHBOURS..index - GUARD], &levels[index + GUARD + 1..=index + NEIGHBOURS]];
        levels[index] / median(&around.concat())
    };
    let (index, ratio) = (NEIGHBOURS..freqs.len - NEIGHBOURS)
        .map(|index| (index, ratio(index)))
        .filter(|(_, ratio)| ratio.is_finite())
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let freq = freqs.value(index);
    let fan = match ratio {
        ratio if ratio >= FAN_CLEAR_RATIO => Some(Confidence::Medium),
        ratio if ratio >= FAN_MIN_RATIO => Some(Confidence::Low),
        _ => None,
    };
    Some(Tone { freq, ratio, fan, near_main_peak: (freq - main_resonance).abs() < FAN_NEAR_PEAK })
}
