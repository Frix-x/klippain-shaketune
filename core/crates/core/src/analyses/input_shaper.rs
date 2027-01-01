//! Resonances of an axis, and the input shapers that remove them

use serde::{Deserialize, Serialize};

use super::axis_peaks::{self, Peak, Resonances};
use super::tone::{self, Tone};
use super::{Summary, check_max_freq, check_sweep, compute_spectrogram};
use crate::Error;
use crate::compact::{self, Map};
use crate::dsp::numeric::{interp_all, max};
use crate::dsp::{Grid, PeakDetection, detect_peaks, find_resonance};
use crate::limits::{MAX_VIBRATIONS, PEAK_MIN_HEIGHT};
use crate::recording::{Recording, Subject};
use crate::shapers::{self, Calibration, Choice, FittedShaper, find_best_shaper};

const PEAKS_DETECTION_THRESHOLD: f64 = 0.05; // relative to the highest value of the spectrum
const DEFAULT_DAMPING_RATIO: f64 = 0.1; // when it cannot be measured

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Parameters {
    pub max_freq: f64,
    pub square_corner_velocity: f64,
    pub max_smoothing: Option<f64>,
    /// "klipper" or "kalico", for the recordings where the host is not saved
    pub host: Option<String>,
}

impl Default for Parameters {
    fn default() -> Self {
        Self { max_freq: 200.0, square_corner_velocity: 5.0, max_smoothing: None, host: None }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Data {
    pub subject: Subject,
    pub freqs: Grid,
    #[serde(serialize_with = "compact::curve")]
    pub psd_sum: Vec<f64>,
    #[serde(serialize_with = "compact::curve")]
    pub psd_x: Vec<f64>,
    #[serde(serialize_with = "compact::curve")]
    pub psd_y: Vec<f64>,
    #[serde(serialize_with = "compact::curve")]
    pub psd_z: Vec<f64>,
    /// Positions of the peaks in the spectrum
    pub peaks: Vec<usize>,
    pub detection_threshold: f64,
    /// Only the peaks above it have a visible effect
    pub effect_threshold: f64,
    /// Peaks that can move the part, from the lowest frequency. They are read on the spectrum itself, so two close
    /// ones are not merged as in `peaks`
    pub effect_peaks: Vec<Peak>,
    /// Position of the highest one in `effect_peaks`
    pub main_peak: Option<usize>,
    pub resonances: Resonances,
    /// Missing when the test is too short to find one
    pub constant_tone: Option<Tone>,
    /// Frequency of the highest peak of the graph
    pub main_resonance: f64,
    pub damping_ratio: f64,
    /// Host whose shapers were used
    pub host: &'static str,
    /// True when the pulses saved by the host confirm that our definitions are the same
    pub host_verified: bool,
    pub shapers: Vec<Shaper>,
    pub recommendations: Vec<Recommendation>,
    pub times: Grid,
    /// Power spectral density for each time then each frequency
    pub spectrogram: Map,
}

#[derive(Clone, Debug, Serialize)]
pub struct Shaper {
    pub name: &'static str,
    pub freq: f64,
    /// Part of the vibrations left, from 0 to 1
    pub vibrations: f64,
    pub smoothing: f64,
    pub max_accel: f64,
    /// What the host minimizes to choose a shaper
    pub score: f64,
    pub choice: Choice,
    /// Frequencies of the response, which are not always the ones of the spectrum
    pub freqs: Grid,
    /// Part of the vibrations left at each frequency, from 0 to 1
    #[serde(serialize_with = "compact::curve")]
    pub response: Vec<f64>,
    /// Spectrum of the three axes together with this shaper
    #[serde(serialize_with = "compact::curve")]
    pub filtered_psd: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Recommendation {
    pub purpose: Purpose,
    pub shaper: &'static str,
    pub freq: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
    Best,
    LowVibrations,
    Performance,
}

pub fn compute(recording: &mut Recording, parameters: &Parameters) -> Result<Data, Error> {
    check_max_freq(parameters.max_freq)?;
    let measurement = recording.single_measurement()?;
    if matches!(measurement.subject, Subject::Speed { .. }) {
        return Err(Error::UnexpectedMeasurement(measurement.name));
    }
    let context = &recording.context;
    check_sweep(&measurement, &context.test)?;
    let host = parameters.host.as_deref().or(context.host.as_deref());
    let (set, host_verified) = shapers::select(host, &context.shapers_probe);

    let (mut spectrum, times, mut history) = compute_spectrogram(&measurement)?;
    spectrum.normalize_to_frequencies();
    let resonance = find_resonance(&spectrum.sum, &spectrum.freqs.values(), 0.0..=parameters.max_freq);
    let resonance = resonance.ok_or(Error::InvalidSamples)?;
    let damping_ratio = resonance.damping_ratio.unwrap_or(DEFAULT_DAMPING_RATIO);

    let calibration = Calibration {
        set,
        spectrum: &spectrum,
        damping_ratio,
        square_corner_velocity: parameters.square_corner_velocity,
        max_smoothing: parameters.max_smoothing,
        max_freq: parameters.max_freq,
    };
    let selection = find_best_shaper(&calibration);
    let recommendations = recommend(&selection.shapers, selection.best);
    let describe = |(shaper, choice)| describe_shaper(&calibration, shaper, choice);
    let shapers = selection.shapers.iter().zip(selection.choices).map(describe).collect();

    spectrum.truncate(parameters.max_freq);
    history.iter_mut().for_each(|powers| powers.truncate(spectrum.freqs.len));
    let highest = max(&spectrum.sum);
    let detection_threshold = PEAKS_DETECTION_THRESHOLD * highest;
    let detection =
        PeakDetection { threshold: detection_threshold, relative_height: None, window_size: 5, vicinity: 3 };
    let effect_peaks = axis_peaks::find(&spectrum.sum, &spectrum.freqs);
    let main_peak = (0..effect_peaks.len())
        .rev()
        .max_by(|&a, &b| spectrum.sum[effect_peaks[a].index].total_cmp(&spectrum.sum[effect_peaks[b].index]));
    let resonances =
        axis_peaks::estimate_resonances(&spectrum.sum, &effect_peaks, resonance.damping_ratio, DEFAULT_DAMPING_RATIO);
    let [psd_x, psd_y, psd_z] = spectrum.axes;
    Ok(Data {
        subject: measurement.subject,
        freqs: spectrum.freqs,
        peaks: detect_peaks(&spectrum.sum, &detection),
        psd_sum: spectrum.sum,
        psd_x,
        psd_y,
        psd_z,
        detection_threshold,
        effect_threshold: PEAK_MIN_HEIGHT * highest,
        effect_peaks,
        main_peak,
        resonances,
        constant_tone: tone::find(&history, &spectrum.freqs, resonance.freq),
        main_resonance: resonance.freq,
        damping_ratio,
        host: set.host,
        host_verified,
        shapers,
        recommendations,
        times,
        spectrogram: Map::from_rows(&history),
    })
}

fn describe_shaper(calibration: &Calibration, shaper: &FittedShaper, choice: Choice) -> Shaper {
    let (mut freqs, mut response) = calibration.response_curve(shaper);
    let mut graph_freqs = calibration.spectrum.freqs;
    graph_freqs.truncate(calibration.max_freq);
    let on_graph = interp_all(&graph_freqs.values(), &freqs.values(), &response);
    let filtered_psd = calibration.spectrum.sum.iter().zip(on_graph).map(|(power, left)| power * left).collect();
    freqs.truncate(calibration.max_freq);
    response.truncate(freqs.len);
    Shaper {
        name: shaper.name,
        freq: shaper.freq,
        vibrations: shaper.vibrations,
        smoothing: shaper.smoothing,
        max_accel: shaper.max_accel,
        score: shaper.score,
        choice,
        freqs,
        response,
        filtered_psd,
    }
}

/// The choice of the host is good for low vibrations. Another shaper can allow higher accelerations with a bit more of
/// them, so both are recommended
fn recommend(shapers: &[FittedShaper], best: usize) -> Vec<Recommendation> {
    let recommendation =
        |purpose, shaper: &FittedShaper| Recommendation { purpose, shaper: shaper.name, freq: shaper.freq };
    let best = &shapers[best];
    let mut fastest: Option<&FittedShaper> = None;
    for shaper in shapers.iter().filter(|shaper| shaper.vibrations < MAX_VIBRATIONS) {
        if shaper.max_accel > fastest.map_or(0.0, |fastest| fastest.max_accel) {
            fastest = Some(shaper);
        }
    }
    match fastest {
        Some(fastest) if fastest.name != best.name && fastest.max_accel >= best.max_accel => {
            vec![recommendation(Purpose::Performance, fastest), recommendation(Purpose::LowVibrations, best)]
        }
        _ => vec![recommendation(Purpose::Best, best)],
    }
}

impl Data {
    pub fn summary(&self) -> Summary {
        Summary::from([("main_resonance", self.main_resonance), ("damping_ratio", self.damping_ratio)])
    }
}
