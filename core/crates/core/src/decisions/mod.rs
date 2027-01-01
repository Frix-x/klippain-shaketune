//! What depends on a result and on settings, the ones of the printer or the ones that a user tries: the words, the
//! levels and the advice. The inputs are parts of the stored results, under the same names, and numbers that the
//! simulation of the page measured. Nothing here is a sentence: an answer is numbers and identifiers.

mod accel;
mod filters;
mod history;
mod ringing;
mod settings;
mod speed;

use serde::{Deserialize, Serialize};

pub use accel::{AccelAdvice, AccelQuestion, AccelReason, advise_accel};
pub use filters::{
    AxisResult, FilterAdvice, FilterNote, FilterRow, Filters, Recommended, ShaperEffect, TestedShaper, advise_filter,
    describe_shaper, list_filters, shaper_response, vibrations_left,
};
pub use history::{AxisChange, AxisReason, AxisState, Change, Quantity, compare_axes, compare_values};
pub use ringing::{Ringing, Varied, alike, ringing, ringing_curve, wall};
pub use settings::{Pair, RingingPair, SettingsAnswer, SettingsQuestion, compare_settings};
pub use speed::{Motors, SpeedAdvice, SpeedState, advise_speed, noise_at};

use crate::Error;
use crate::analyses::axis_peaks::PeakResonance;
use crate::shapers::{self, Pulses};

/// Name of the shaper of an axis that has none
pub const NO_SHAPER: &str = "none";

/// An axis as it was measured: `host`, `damping_ratio` and `resonances.list` of the result of its test
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Axis {
    pub host: String,
    pub damping_ratio: f64,
    pub resonances: Vec<PeakResonance>,
}

/// The input shaper of an axis
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Filter {
    /// "none" without a shaper
    pub shaper: String,
    pub freq: f64,
    /// The one of the configuration of the printer. When it is missing, the one of the measurement is used, as
    /// Shake&Tune advises to write it
    #[serde(default)]
    pub damping_ratio: Option<f64>,
}

/// How a comparison ends
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Word {
    /// The values that are shown are the same
    Same,
    /// The method cannot tell them apart
    TooClose,
    Better,
    Worse,
}

impl Filter {
    fn has_shaper(&self) -> bool {
        self.shaper != NO_SHAPER
    }

    /// The pulses as the host applies them to the movements of this axis
    pub fn pulses(&self, axis: &Axis) -> Result<Pulses, Error> {
        if !self.has_shaper() {
            return Ok(Pulses::none());
        }
        let damping_ratio = self.damping_ratio.unwrap_or(axis.damping_ratio);
        if !(self.freq.is_finite() && self.freq > 0.0) {
            return Err(Error::InvalidParameter("freq".to_string()));
        }
        if !(0.0..1.0).contains(&damping_ratio) {
            return Err(Error::InvalidParameter("damping_ratio".to_string()));
        }
        let pulses = shapers::of_host(Some(&axis.host)).pulses(&self.shaper, self.freq, damping_ratio);
        Ok(pulses.ok_or_else(|| Error::InvalidParameter("shaper".to_string()))?.centered())
    }
}
