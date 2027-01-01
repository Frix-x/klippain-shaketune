//! Klipper, from its commit 57330fa

use super::common::{VIBRATION_TOLERANCE, damped_vibration, mzv, zv, zvd};
use super::{Pulses, SelectionRules, ShaperDef, ShaperSet};

pub static SET: ShaperSet = ShaperSet {
    host: "klipper",
    shapers: &[
        ShaperDef { name: "zv", min_freq: 21.0, pulses: zv },
        ShaperDef { name: "mzv", min_freq: 23.0, pulses: mzv },
        ShaperDef { name: "zvd", min_freq: 29.0, pulses: zvd },
        ShaperDef { name: "ei", min_freq: 29.0, pulses: ei },
        ShaperDef { name: "2hump_ei", min_freq: 39.0, pulses: two_hump_ei },
        ShaperDef { name: "3hump_ei", min_freq: 48.0, pulses: three_hump_ei },
    ],
    response_step: Some(0.2),
    rules: SelectionRules { vibrations_tolerance: 0.0005, prefers_lower_smoothing: true, avoids_zv: true },
};

fn ei(freq: f64, dr: f64) -> Pulses {
    let v = VIBRATION_TOLERANCE;
    let (period, _) = damped_vibration(freq, dr);
    let a1 = (0.24968 + 0.24961 * v) + ((0.80008 + 1.23328 * v) + (0.49599 + 3.17316 * v) * dr) * dr;
    let a3 = (0.25149 + 0.21474 * v) + ((-0.83249 + 1.41498 * v) + (0.85181 - 4.90094 * v) * dr) * dr;
    let t2 = 0.4999
        + ((0.46159 + 8.57843 * v) * v + ((4.26169 - 108.644 * v) * v + (1.75601 + 336.989 * v) * v * dr) * dr) * dr;
    Pulses { amplitudes: vec![a1, 1.0 - a1 - a3, a3], times: vec![0.0, t2 * period, period] }
}

fn two_hump_ei(freq: f64, damping_ratio: f64) -> Pulses {
    expand(freq, damping_ratio, &TWO_HUMP_EI)
}

fn three_hump_ei(freq: f64, damping_ratio: f64) -> Pulses {
    expand(freq, damping_ratio, &THREE_HUMP_EI)
}

/// Coefficients of the polynomials of the damping ratio that give the time and the amplitude of a pulse
struct Pulse {
    time: [f64; 4],
    amplitude: [f64; 4],
}

const TWO_HUMP_EI: [Pulse; 4] = [
    Pulse { time: [0.0, 0.0, 0.0, 0.0], amplitude: [0.16054, 0.76699, 2.26560, -1.22750] },
    Pulse { time: [0.49890, 0.16270, -0.54262, 6.16180], amplitude: [0.33911, 0.45081, -2.58080, 1.73650] },
    Pulse { time: [0.99748, 0.18382, -1.58270, 8.17120], amplitude: [0.34089, -0.61533, -0.68765, 0.42261] },
    Pulse { time: [1.49920, -0.09297, -0.28338, 1.85710], amplitude: [0.15997, -0.60246, 1.00280, -0.93145] },
];

const THREE_HUMP_EI: [Pulse; 5] = [
    Pulse { time: [0.0, 0.0, 0.0, 0.0], amplitude: [0.11275, 0.76632, 3.29160, -1.44380] },
    Pulse { time: [0.49974, 0.23834, 0.44559, 12.4720], amplitude: [0.23698, 0.61164, -2.57850, 4.85220] },
    Pulse { time: [0.99849, 0.29808, -2.36460, 23.3990], amplitude: [0.30008, -0.19062, -2.14560, 0.13744] },
    Pulse { time: [1.49870, 0.10306, -2.01390, 17.0320], amplitude: [0.23775, -0.73297, 0.46885, -2.08650] },
    Pulse { time: [1.99960, -0.28231, 0.61536, 5.40450], amplitude: [0.11244, -0.45439, 0.96382, -1.46000] },
];

fn expand(freq: f64, damping_ratio: f64, polynomials: &[Pulse]) -> Pulses {
    let polynomial = |c: &[f64; 4]| ((c[3] * damping_ratio + c[2]) * damping_ratio + c[1]) * damping_ratio + c[0];
    Pulses {
        amplitudes: polynomials.iter().map(|pulse| polynomial(&pulse.amplitude)).collect(),
        times: polynomials.iter().map(|pulse| polynomial(&pulse.time) / freq).collect(),
    }
}
