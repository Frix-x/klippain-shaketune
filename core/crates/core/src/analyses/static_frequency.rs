//! Vibrations while the printer is excited at a single frequency, to find which part is vibrating

use serde::{Deserialize, Serialize};

use super::{check_max_freq, compute_spectrogram};
use crate::Error;
use crate::compact::{self, Map};
use crate::dsp::Grid;
use crate::dsp::numeric::trapezoid;
use crate::recording::{Recording, Subject};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Parameters {
    pub max_freq: f64,
}

impl Default for Parameters {
    fn default() -> Self {
        Self { max_freq: 200.0 }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Data {
    pub subject: Subject,
    pub freqs: Grid,
    pub times: Grid,
    /// Power spectral density for each time then each frequency
    pub spectrogram: Map,
    /// Energy at each time, including the frequencies above `max_freq`
    #[serde(serialize_with = "compact::curve")]
    pub energy: Vec<f64>,
}

pub fn compute(recording: &mut Recording, parameters: &Parameters) -> Result<Data, Error> {
    check_max_freq(parameters.max_freq)?;
    let measurement = recording.single_measurement()?;
    let (mut spectrum, times, mut history) = compute_spectrogram(&measurement)?;
    let freqs = spectrum.freqs.values();
    let energy = history.iter().map(|powers| trapezoid(powers, &freqs)).collect();
    spectrum.truncate(parameters.max_freq);
    history.iter_mut().for_each(|powers| powers.truncate(spectrum.freqs.len));
    Ok(Data {
        subject: measurement.subject,
        freqs: spectrum.freqs,
        times,
        spectrogram: Map::from_rows(&history),
        energy,
    })
}
