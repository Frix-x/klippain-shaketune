//! Kalico, from its commit d13618c

use super::common::{VIBRATION_TOLERANCE, damped_vibration, mzv, zv, zvd};
use super::{Pulses, SelectionRules, ShaperDef, ShaperSet};

pub static SET: ShaperSet = ShaperSet {
    host: "kalico",
    shapers: &[
        ShaperDef { name: "zv", min_freq: 21.0, pulses: zv },
        ShaperDef { name: "mzv", min_freq: 23.0, pulses: mzv },
        ShaperDef { name: "zvd", min_freq: 29.0, pulses: zvd },
        ShaperDef { name: "ei", min_freq: 29.0, pulses: ei },
        ShaperDef { name: "2hump_ei", min_freq: 39.0, pulses: two_hump_ei },
        ShaperDef { name: "3hump_ei", min_freq: 48.0, pulses: three_hump_ei },
    ],
    response_step: None,
    rules: SelectionRules { vibrations_tolerance: 0.0, prefers_lower_smoothing: false, avoids_zv: false },
};

fn ei(freq: f64, damping_ratio: f64) -> Pulses {
    let (period, k) = damped_vibration(freq, damping_ratio);
    let a1 = 0.25 * (1.0 + VIBRATION_TOLERANCE);
    let a2 = 0.5 * (1.0 - VIBRATION_TOLERANCE) * k;
    Pulses { amplitudes: vec![a1, a2, a1 * k * k], times: vec![0.0, 0.5 * period, period] }
}

fn two_hump_ei(freq: f64, damping_ratio: f64) -> Pulses {
    let (period, k) = damped_vibration(freq, damping_ratio);
    let v2 = VIBRATION_TOLERANCE.powi(2);
    let x = (v2 * ((1.0 - v2).sqrt() + 1.0)).powf(1.0 / 3.0);
    let a1 = (3.0 * x * x + 2.0 * x + 3.0 * v2) / (16.0 * x);
    let a2 = (0.5 - a1) * k;
    Pulses { amplitudes: vec![a1, a2, a2 * k, a1 * k * k * k], times: vec![0.0, 0.5 * period, period, 1.5 * period] }
}

fn three_hump_ei(freq: f64, damping_ratio: f64) -> Pulses {
    let (period, k) = damped_vibration(freq, damping_ratio);
    let v = VIBRATION_TOLERANCE;
    let k2 = k * k;
    let a1 = 0.0625 * (1.0 + 3.0 * v + 2.0 * (2.0 * (v + 1.0) * v).sqrt());
    let a2 = 0.25 * (1.0 - v) * k;
    let a3 = (0.5 * (1.0 + v) - 2.0 * a1) * k2;
    Pulses {
        amplitudes: vec![a1, a2, a3, a2 * k2, a1 * k2 * k2],
        times: vec![0.0, 0.5 * period, period, 1.5 * period, 2.0 * period],
    }
}
