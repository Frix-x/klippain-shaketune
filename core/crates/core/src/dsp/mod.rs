//! Signal processing on plain numbers. Nothing here knows what a printer, a test or a file is.

pub mod numeric;
mod peaks;
mod welch;

pub use peaks::{
    PeakDetection, Resonance, Zone, detect_peaks, find_resonance, identify_low_energy_zones, refine_top, separate_tops,
};
pub use welch::{Spectrum, Welch, sample_rate, window_size};

use serde::{Deserialize, Serialize};

/// Time in seconds, then accelerations on X, Y and Z in mm/s²
pub type Sample = [f64; 4];

/// Regularly spaced values, such as the frequencies of a spectrum, stored without their list
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    pub start: f64,
    pub step: f64,
    pub len: usize,
}

impl Grid {
    /// The given number of values from the first one to the last one, both included
    pub fn between(first: f64, last: f64, len: usize) -> Self {
        Self { start: first, step: (last - first) / len.saturating_sub(1).max(1) as f64, len }
    }

    pub fn value(&self, index: usize) -> f64 {
        index as f64 * self.step + self.start
    }

    pub fn values(&self) -> Vec<f64> {
        (0..self.len).map(|index| self.value(index)).collect()
    }

    /// Only keep the values up to this one
    pub fn truncate(&mut self, last: f64) {
        self.len = (0..self.len).take_while(|&index| self.value(index) <= last).count();
    }
}
