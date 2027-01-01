//! One module per type of test, each one with its `Parameters`, its `Data` and a `compute` function. The two enums
//! below are the list of the tests: the compiler then shows every place that must know a new one.

pub mod axes_map;
pub mod axis_peaks;
pub mod belts;
pub mod input_shaper;
pub mod static_frequency;
pub mod tone;
pub mod vibrations_profile;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Error;
use crate::dsp::numeric::max;
use crate::dsp::{Grid, Sample, Spectrum, Welch, sample_rate, window_size};
use crate::recording::{Measurement, Recording};

/// How sure an observation is. This says nothing about its cause
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    High,
    Medium,
    Low,
}

/// What to compute, and how
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Parameters {
    AxesMap(axes_map::Parameters),
    Belts(belts::Parameters),
    InputShaper(input_shaper::Parameters),
    StaticFrequency(static_frequency::Parameters),
    VibrationsProfile(vibrations_profile::Parameters),
}

/// What was computed
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Data {
    AxesMap(Box<axes_map::Data>),
    Belts(belts::Data),
    InputShaper(input_shaper::Data),
    StaticFrequency(static_frequency::Data),
    VibrationsProfile(vibrations_profile::Data),
}

/// Run the computation chosen by the parameters
pub fn compute(recording: &mut Recording, parameters: &Parameters) -> Result<Data, Error> {
    Ok(match parameters {
        Parameters::AxesMap(p) => Data::AxesMap(Box::new(axes_map::compute(recording, p)?)),
        Parameters::Belts(p) => Data::Belts(belts::compute(recording, p)?),
        Parameters::InputShaper(p) => Data::InputShaper(input_shaper::compute(recording, p)?),
        Parameters::StaticFrequency(p) => Data::StaticFrequency(static_frequency::compute(recording, p)?),
        Parameters::VibrationsProfile(p) => Data::VibrationsProfile(vibrations_profile::compute(recording, p)?),
    })
}

/// The schema of the results of each test, by the name of the test. The one of a test increases when a field of its
/// result is removed or changes its meaning; adding a field does not change it
pub const SCHEMAS: [(&str, u32); 5] =
    [("axes_map", 1), ("belts", 1), ("input_shaper", 1), ("static_frequency", 1), ("vibrations_profile", 2)];

/// Main values of a result, kept in the history
pub type Summary = BTreeMap<&'static str, f64>;

impl Data {
    /// Name of the test, as in the parameters and in the result
    pub fn kind(&self) -> &'static str {
        match self {
            Data::AxesMap(_) => "axes_map",
            Data::Belts(_) => "belts",
            Data::InputShaper(_) => "input_shaper",
            Data::StaticFrequency(_) => "static_frequency",
            Data::VibrationsProfile(_) => "vibrations_profile",
        }
    }

    pub fn summary(&self) -> Summary {
        match self {
            Data::AxesMap(data) => data.summary(),
            Data::Belts(data) => data.summary(),
            Data::InputShaper(data) => data.summary(),
            Data::StaticFrequency(_) => Summary::new(),
            Data::VibrationsProfile(data) => data.summary(),
        }
    }
}

/// Above the half of the rate of the fastest accelerometer (4500 Hz), where nothing can be measured
const MAX_FREQ: f64 = 2500.0;

fn check_max_freq(max_freq: f64) -> Result<(), Error> {
    if (1.0..=MAX_FREQ).contains(&max_freq) { Ok(()) } else { Err(Error::InvalidParameter("max_freq".to_string())) }
}

/// Part of a sweep that can be missing, as a recording can end with its sweep and lose its last samples
const SWEEP_END_MARGIN: f64 = 0.01;

/// Refuse a sweep that was stopped before its last frequency, as the end of the recording would look like a resonance
fn check_sweep(measurement: &Measurement, test: &Map<String, Value>) -> Result<(), Error> {
    let setting = |name: &str| test.get(name).and_then(Value::as_f64);
    let is_complete = match (setting("min_freq"), setting("max_freq"), setting("hz_per_sec")) {
        (Some(min_freq), Some(max_freq), Some(hz_per_sec)) if hz_per_sec > 0.0 => {
            let sweep_time = (max_freq - min_freq) / hz_per_sec;
            duration(&measurement.samples) >= sweep_time * (1.0 - SWEEP_END_MARGIN)
        }
        // The settings of the test are missing before version 7.1, and when the recording was cut before its end
        _ => measurement.is_complete,
    };
    if is_complete { Ok(()) } else { Err(Error::IncompleteTest(measurement.name.clone())) }
}

/// The kinematics given in the parameters, or the one saved in the recording
fn find_kinematics<'a>(recording: &'a Recording, parameter: &'a Option<String>) -> Option<&'a str> {
    let saved = || recording.context.printer.get("kinematics").and_then(Value::as_str);
    parameter.as_deref().or_else(saved)
}

/// Average spectrum of a whole measurement
fn compute_spectrum(measurement: &Measurement) -> Result<Spectrum, Error> {
    Ok(run_welch(measurement, false)?.0)
}

/// Average spectrum of a whole measurement, with its evolution: the spectrum at each time
fn compute_spectrogram(measurement: &Measurement) -> Result<(Spectrum, Grid, Vec<Vec<f64>>), Error> {
    let (spectrum, welch, sample_rate) = run_welch(measurement, true)?;
    let (times, history) = welch.into_history(sample_rate);
    Ok((spectrum, times, history))
}

fn run_welch(measurement: &Measurement, with_history: bool) -> Result<(Spectrum, Welch, f64), Error> {
    let samples = &measurement.samples;
    if samples.is_empty() {
        return Err(Error::NoSamples(measurement.name.clone()));
    }
    let sample_rate = sample_rate(samples.len(), duration(samples))?; // as the hosts, one more than the real number
    let size = window_size(sample_rate);
    let too_short = Error::TooShort { samples: samples.len(), needed: size + 1 };
    if samples.len() <= size {
        return Err(too_short);
    }
    let mut welch = Welch::new(size);
    if with_history {
        welch = welch.with_history();
    }
    welch.push(samples);
    let spectrum = welch.spectrum(sample_rate).ok_or(too_short)?;
    Ok((check_spectrum(&measurement.name, spectrum)?, welch, sample_rate))
}

/// Refuse the spectrums without any vibration, or with accelerations that are too high to be computed
fn check_spectrum(name: &str, spectrum: Spectrum) -> Result<Spectrum, Error> {
    if !spectrum.sum.iter().all(|power| power.is_finite()) {
        return Err(Error::InvalidSamples);
    }
    if max(&spectrum.sum) == 0.0 {
        return Err(Error::NoVibration(name.to_string()));
    }
    Ok(spectrum)
}

fn duration(samples: &[Sample]) -> f64 {
    samples.first().zip(samples.last()).map_or(0.0, |(first, last)| last[0] - first[0])
}
