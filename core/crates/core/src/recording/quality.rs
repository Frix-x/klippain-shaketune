//! Checks the samples and repairs the ones that are missing. The computations expect a constant sample rate, so they
//! would find frequencies lower than the real ones.

use serde::Serialize;
use serde_json::{Map, Value};

use crate::Error;
use crate::dsp::numeric::median;
use crate::dsp::{Grid, Sample};

const MAX_CONSTANT_TIME: f64 = 1.0; // seconds
const MAX_LOST_SAMPLES: f64 = 0.001; // relative to all the samples
/// 1000 g, far above what an accelerometer measures. Higher values would not fit in the numbers of the results
const MAX_ACCELERATION: f64 = 1e7; // mm/s²

/// Quality of the measurements read so far
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Quality {
    /// Number of samples after the repair
    pub total: usize,
    pub lost: usize,
    /// Number of times when the accelerometer was not read fast enough, according to the host
    pub overflows: u64,
    /// Number of measurements that the analysis did not need
    pub unused_measurements: usize,
}

/// Problem that makes the result less reliable
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Warning {
    LostSamples,
    SensorOverflows,
    ExtraMeasurements,
    /// The end of the recording is missing, because the test was stopped or the file was cut
    Truncated,
}

impl Quality {
    /// Check and repair the samples of a measurement
    pub(super) fn check(
        &mut self,
        name: &str,
        samples: Vec<Sample>,
        sensor: Option<&Map<String, Value>>,
    ) -> Result<Vec<Sample>, Error> {
        let is_valid = |sample: &Sample| {
            sample[0].is_finite() && sample[1..].iter().all(|acceleration| acceleration.abs() <= MAX_ACCELERATION)
        };
        if !samples.iter().all(is_valid) {
            return Err(Error::InvalidSamples);
        }
        if is_stuck(&samples) {
            return Err(Error::StuckSensor(name.to_string()));
        }
        let (samples, lost) = fill_lost_samples(samples)?;
        self.total += samples.len();
        self.lost += lost;
        let overflows = sensor.and_then(|sensor| sensor.get("overflows")).and_then(Value::as_u64);
        self.overflows = self.overflows.saturating_add(overflows.unwrap_or(0));
        Ok(samples)
    }

    pub fn warnings(&self) -> Vec<Warning> {
        let checks = [
            (self.lost as f64 > MAX_LOST_SAMPLES * self.total as f64, Warning::LostSamples),
            (self.overflows > 0, Warning::SensorOverflows),
            (self.unused_measurements > 0, Warning::ExtraMeasurements),
        ];
        checks.into_iter().filter(|(has_failed, _)| *has_failed).map(|(_, warning)| warning).collect()
    }
}

/// A working accelerometer always has some noise, so its values never stay exactly the same for long
pub fn is_stuck(samples: &[Sample]) -> bool {
    let Some(mut constant_since) = samples.first().map(|sample| sample[0]) else {
        return false;
    };
    let mut longest = 0.0;
    for pair in samples.windows(2) {
        let (time, has_changed) = (pair[1][0], pair[0][1..] != pair[1][1..]);
        longest = f64::max(longest, time - constant_since);
        if has_changed {
            constant_since = time;
        }
    }
    longest > MAX_CONSTANT_TIME
}

/// Fill the holes left by the lost samples with a linear interpolation. Return the samples and how many were added
pub fn fill_lost_samples(samples: Vec<Sample>) -> Result<(Vec<Sample>, usize), Error> {
    if samples.len() < 2 {
        return Ok((samples, 0));
    }
    let intervals: Vec<f64> = samples.windows(2).map(|pair| pair[1][0] - pair[0][0]).collect();
    let usual_interval = median(&intervals);
    if usual_interval <= 0.0 {
        return Err(Error::InvalidSampleRate);
    }
    let lost_in = |interval: f64| ((interval / usual_interval).round_ties_even() - 1.0).max(0.0);
    let lost: f64 = intervals.iter().map(|&interval| lost_in(interval)).sum();
    if lost == 0.0 {
        return Ok((samples, 0));
    }
    if lost > samples.len() as f64 {
        return Err(Error::TooManyLostSamples);
    }

    let mut repaired = Vec::with_capacity(samples.len() + lost as usize);
    repaired.push(samples[0]);
    for (pair, &interval) in samples.windows(2).zip(&intervals) {
        let (before, after) = (pair[0], pair[1]);
        let times = Grid::between(before[0], after[0], lost_in(interval) as usize + 2);
        for time in (1..times.len - 1).map(|index| times.value(index)) {
            let axis = |i: usize| (after[i] - before[i]) / (after[0] - before[0]) * (time - before[0]) + before[i];
            repaired.push([time, axis(1), axis(2), axis(3)]);
        }
        repaired.push(after);
    }
    Ok((repaired, lost as usize))
}
