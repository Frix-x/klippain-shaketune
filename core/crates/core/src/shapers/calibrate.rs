//! Search for the input shapers that remove the most vibrations.
//!
//! The method comes from `shaper_calibrate.py` of Klipper and Kalico, by Dmitry Butyugin (GPL-3.0). Both hosts test the
//! same frequencies in the same way, but they do not select the best result with the same rules.

use std::f64::consts::PI;

use super::{Pulses, ShaperDef, ShaperSet};
use crate::dsp::numeric::{interp_all, max};
use crate::dsp::{Grid, Spectrum};

const TESTED_SHAPERS: [&str; 5] = ["zv", "mzv", "ei", "2hump_ei", "3hump_ei"];
const MAX_SHAPER_FREQ: f64 = 150.0;
const FREQ_STEP: f64 = 0.2;
const DEFAULT_DAMPING_RATIO: f64 = 0.1;
/// The damping ratio is not known exactly, so the worst result of these ones is kept
const TEST_DAMPING_RATIOS: [f64; 3] = [0.075, 0.1, 0.15];
/// A shaper cannot reduce the vibrations more than this, so the lower ones are ignored
const VIBRATION_REDUCTION: f64 = 20.0;
const DEFAULT_ACCEL: f64 = 5000.0;
const TARGET_SMOOTHING: f64 = 0.12;

/// What the shapers have to be adapted to
pub struct Calibration<'a> {
    pub set: &'static ShaperSet,
    /// Spectrum normalized to the frequencies
    pub spectrum: &'a Spectrum,
    pub damping_ratio: f64,
    pub square_corner_velocity: f64,
    pub max_smoothing: Option<f64>,
    pub max_freq: f64,
}

/// A shaper at a given frequency, and its effect on the measured vibrations
#[derive(Clone, Debug)]
pub struct FittedShaper {
    pub name: &'static str,
    pub freq: f64,
    /// Part of the vibrations left at each frequency of the spectrum
    pub response: Vec<f64>,
    /// Part of the measured vibrations left, from 0 to 1
    pub vibrations: f64,
    pub smoothing: f64,
    pub score: f64,
    pub max_accel: f64,
}

/// Fit all the shapers, and return them with the position of the best one
pub fn find_best_shaper(calibration: &Calibration) -> (usize, Vec<FittedShaper>) {
    let rules = &calibration.set.rules;
    let mut fitted: Vec<FittedShaper> = Vec::new();
    let mut best = 0;
    for shaper in calibration.set.shapers.iter().filter(|shaper| TESTED_SHAPERS.contains(&shaper.name)) {
        let (selected, results) = fit_shaper(calibration, shaper);
        fitted.push(results[selected].clone());
        let current = fitted.len() - 1;
        if is_much_better(&fitted[current], &fitted[best]) {
            best = current;
        }
        if rules.prefers_lower_smoothing {
            for result in results.iter().rev() {
                if result.vibrations < fitted[best].vibrations && result.smoothing < fitted[best].smoothing {
                    fitted[current] = result.clone();
                    best = current;
                }
            }
        }
    }
    if rules.avoids_zv && fitted[best].name == "zv" {
        let lower_vibrations = |shaper: &FittedShaper| shaper.vibrations * 1.1 < fitted[best].vibrations;
        best = fitted.iter().position(lower_vibrations).unwrap_or(best);
    }
    (best, fitted)
}

/// A shaper must improve the score a lot, or improve a bit both the score and the smoothing
fn is_much_better(shaper: &FittedShaper, best: &FittedShaper) -> bool {
    shaper.score * 1.2 < best.score || (shaper.score * 1.05 < best.score && shaper.smoothing * 1.1 < best.smoothing)
}

/// Test all the frequencies of a shaper. Return the position of the selected one, and all the results
fn fit_shaper(calibration: &Calibration, shaper: &ShaperDef) -> (usize, Vec<FittedShaper>) {
    let test_freqs = grid_below(shaper.min_freq, MAX_SHAPER_FREQ, FREQ_STEP).values();
    let mut freqs = calibration.spectrum.freqs;
    freqs.truncate(calibration.max_freq.max(max(&test_freqs)));
    let psd = &calibration.spectrum.sum[..freqs.len];
    let freqs = freqs.values();
    let damping_ratio =
        if calibration.damping_ratio == 0.0 { DEFAULT_DAMPING_RATIO } else { calibration.damping_ratio };
    let max_smoothing = calibration.max_smoothing.filter(|&smoothing| smoothing != 0.0);

    let mut results: Vec<FittedShaper> = Vec::with_capacity(test_freqs.len());
    let mut best = 0;
    for &freq in test_freqs.iter().rev() {
        let pulses = (shaper.pulses)(freq, damping_ratio);
        let smoothing = shaper_smoothing(&pulses, DEFAULT_ACCEL, calibration.square_corner_velocity);
        if !results.is_empty() && max_smoothing.is_some_and(|limit| smoothing > limit) {
            return (best, results);
        }

        let mut vibrations = 0.0;
        let mut response = vec![0.0; freqs.len()];
        for ratio in TEST_DAMPING_RATIOS {
            let ratio_response = estimate_response(&pulses, ratio, &freqs);
            vibrations = remaining_vibrations(&ratio_response, psd).max(vibrations);
            for (value, ratio_value) in response.iter_mut().zip(ratio_response) {
                *value = ratio_value.max(*value);
            }
        }
        results.push(FittedShaper {
            name: shaper.name,
            freq,
            response,
            vibrations,
            smoothing,
            score: smoothing * (vibrations.powf(1.5) + vibrations * 0.2 + 0.01),
            max_accel: find_max_accel(&pulses, calibration.square_corner_velocity),
        });
        if vibrations < results[best].vibrations {
            best = results.len() - 1;
        }
    }

    // Prefer a shaper that is not much worse than the best one, but gives much less smoothing
    let limit = results[best].vibrations * 1.1 + calibration.set.rules.vibrations_tolerance;
    let mut selected = best;
    for (index, result) in results.iter().enumerate().rev() {
        if result.vibrations < limit && result.score < results[selected].score {
            selected = index;
        }
    }
    (selected, results)
}

/// Part of the vibrations left by a shaper at each frequency, for a printer with this damping ratio
fn estimate_response(pulses: &Pulses, damping_ratio: f64, freqs: &[f64]) -> Vec<f64> {
    let total: f64 = pulses.amplitudes.iter().sum();
    let end = pulses.times.last().copied().unwrap_or(0.0);
    let damped = (1.0 - damping_ratio.powi(2)).sqrt();
    let estimate = |&freq: &f64| {
        let omega = 2.0 * PI * freq;
        let (mut sin_sum, mut cos_sum) = (0.0, 0.0);
        for (amplitude, time) in pulses.amplitudes.iter().zip(&pulses.times) {
            let weight = amplitude * (-damping_ratio * omega * (end - time)).exp();
            let (sin, cos) = (omega * damped * time).sin_cos();
            sin_sum += weight * sin;
            cos_sum += weight * cos;
        }
        (sin_sum * sin_sum + cos_sum * cos_sum).sqrt() / total
    };
    freqs.iter().map(estimate).collect()
}

fn remaining_vibrations(response: &[f64], psd: &[f64]) -> f64 {
    let threshold = max(psd) / VIBRATION_REDUCTION;
    let remaining: f64 = response.iter().zip(psd).map(|(left, power)| (left * power - threshold).max(0.0)).sum();
    let total: f64 = psd.iter().map(|power| (power - threshold).max(0.0)).sum();
    remaining / total
}

/// Largest distance in mm between the wanted path and the real one, in 90 and 180 degrees corners
fn shaper_smoothing(pulses: &Pulses, accel: f64, square_corner_velocity: f64) -> f64 {
    let half_accel = accel * 0.5;
    let steps = || pulses.amplitudes.iter().zip(&pulses.times);
    let total: f64 = pulses.amplitudes.iter().sum();
    let shift = steps().map(|(amplitude, time)| amplitude * time).sum::<f64>() / total;

    let (mut offset_90, mut offset_180) = (0.0, 0.0);
    for (amplitude, time) in steps() {
        let delay = time - shift;
        if delay >= 0.0 {
            offset_90 += amplitude * (square_corner_velocity + half_accel * delay) * delay;
        }
        offset_180 += amplitude * half_accel * delay.powi(2);
    }
    (offset_90 * 2f64.sqrt() / total).max(offset_180 / total)
}

/// Highest acceleration that keeps the smoothing acceptable, found by successive halvings
fn find_max_accel(pulses: &Pulses, square_corner_velocity: f64) -> f64 {
    let is_acceptable = |accel: f64| shaper_smoothing(pulses, accel, square_corner_velocity) <= TARGET_SMOOTHING;
    if !is_acceptable(1e-9) {
        return 0.0;
    }
    let (mut left, mut right) = (1.0, 1.0);
    while !is_acceptable(left) {
        right = left;
        left *= 0.5;
    }
    if right == left {
        while is_acceptable(right) {
            right *= 2.0;
        }
    }
    while right - left > 1e-8 {
        let middle = (left + right) * 0.5;
        if is_acceptable(middle) {
            left = middle;
        } else {
            right = middle;
        }
    }
    left
}

/// Regularly spaced values from the first one, all below the limit
fn grid_below(first: f64, limit: f64, step: f64) -> Grid {
    let real_step = (first + step) - first; // NumPy adds the step before using it, which rounds it
    Grid { start: first, step: real_step, len: ((limit - first) / step).ceil().max(0.0) as usize }
}

impl Calibration<'_> {
    /// Curve of a shaper, at the frequencies used by the host
    pub fn response_curve(&self, shaper: &FittedShaper) -> (Grid, Vec<f64>) {
        let mut freqs = self.spectrum.freqs;
        freqs.len = shaper.response.len();
        match self.set.response_step {
            Some(step) => {
                let host_freqs = grid_below(freqs.start, self.max_freq.max(MAX_SHAPER_FREQ), step);
                (host_freqs, interp_all(&host_freqs.values(), &freqs.values(), &shaper.response))
            }
            None => (freqs, shaper.response.clone()),
        }
    }
}
