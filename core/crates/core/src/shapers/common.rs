//! Definitions that are the same for all the hosts

use std::f64::consts::{PI, SQRT_2};

use super::Pulses;

/// Amplitude of the vibrations left by an EI shaper at its limits
pub(super) const VIBRATION_TOLERANCE: f64 = 0.05;

/// Period of the damped vibration, and how much its amplitude decreases during half of it
pub(super) fn damped_vibration(freq: f64, damping_ratio: f64) -> (f64, f64) {
    let df = (1.0 - damping_ratio.powi(2)).sqrt();
    (1.0 / (freq * df), (-damping_ratio * PI / df).exp())
}

pub(super) fn zv(freq: f64, damping_ratio: f64) -> Pulses {
    let (period, k) = damped_vibration(freq, damping_ratio);
    Pulses { amplitudes: vec![1.0, k], times: vec![0.0, 0.5 * period] }
}

pub(super) fn zvd(freq: f64, damping_ratio: f64) -> Pulses {
    let (period, k) = damped_vibration(freq, damping_ratio);
    Pulses { amplitudes: vec![1.0, 2.0 * k, k * k], times: vec![0.0, 0.5 * period, period] }
}

/// Klipper computes it with a more general method, which gives the same result with its default parameters
pub(super) fn mzv(freq: f64, damping_ratio: f64) -> Pulses {
    let (period, half_period_decay) = damped_vibration(freq, damping_ratio);
    let k = half_period_decay.powf(0.75);
    let (a1, a2) = (1.0 - 1.0 / SQRT_2, SQRT_2 - 1.0);
    Pulses { amplitudes: vec![a1, a2 * k, a1 * k * k], times: vec![0.0, 0.375 * period, 0.75 * period] }
}
