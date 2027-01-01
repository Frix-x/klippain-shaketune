//! The speed of the outer walls against the vibrations of the motors

use serde::{Deserialize, Serialize};

use crate::dsp::Grid;
use crate::dsp::numeric::{interp, max};
use crate::limits::{NOISY_SPEED_DISTANCE, SPEED_STEP};

/// The result of the test of the motors, with the same names. `vibration_metric` is the one of its `speeds_energy`
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Motors {
    pub speeds: Grid,
    pub vibration_metric: Vec<f64>,
    pub quiet_speeds: Vec<[f64; 2]>,
    pub noisy_speeds: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeedState {
    Quiet,
    Noisy,
    /// Neither in a quiet zone nor at a speed that vibrates
    Between,
    /// Faster or slower than what the test measured
    NotMeasured,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SpeedAdvice {
    pub state: SpeedState,
    /// The closest quiet speed. It is the given one when it is quiet, and it is missing when no zone is quiet
    pub speed: Option<f64>,
}

fn is_noisy(motors: &Motors, speed: f64) -> bool {
    motors.noisy_speeds.iter().any(|noisy| (noisy - speed).abs() < NOISY_SPEED_DISTANCE)
}

fn state(motors: &Motors, speed: f64) -> SpeedState {
    let last = motors.speeds.value(motors.speeds.len.saturating_sub(1));
    if !(motors.speeds.start..=last).contains(&speed) {
        SpeedState::NotMeasured
    } else if is_noisy(motors, speed) {
        SpeedState::Noisy
    } else if motors.quiet_speeds.iter().any(|[start, end]| (*start..=*end).contains(&speed)) {
        SpeedState::Quiet
    } else {
        SpeedState::Between
    }
}

/// A speed that is not quiet goes to the closest round speed of a quiet zone
pub fn advise_speed(motors: &Motors, speed: f64) -> SpeedAdvice {
    let state = state(motors, speed);
    if state == SpeedState::Quiet {
        return SpeedAdvice { state, speed: Some(speed) };
    }
    let round_speeds = |[start, end]: &[f64; 2]| {
        let (first, last) = ((start / SPEED_STEP).ceil() as usize, (end / SPEED_STEP).floor() as usize);
        (first..=last).map(|count| count as f64 * SPEED_STEP)
    };
    let distance = |quiet: &f64| (quiet - speed).abs();
    let quiet = motors.quiet_speeds.iter().flat_map(round_speeds).filter(|&quiet| !is_noisy(motors, quiet));
    let closest = quiet.min_by(|a, b| distance(a).total_cmp(&distance(b)));
    SpeedAdvice { state, speed: closest }
}

/// Noise of the motors at a speed, in percent of the noisiest one. Nothing is known outside of the measured speeds
pub fn noise_at(motors: &Motors, speed: f64) -> Option<f64> {
    let highest = max(&motors.vibration_metric);
    let is_measured = state(motors, speed) != SpeedState::NotMeasured;
    let has_curve = motors.vibration_metric.len() == motors.speeds.len && highest > 0.0;
    (is_measured && has_curve)
        .then(|| interp(speed, &motors.speeds.values(), &motors.vibration_metric) / highest * 100.0)
}
