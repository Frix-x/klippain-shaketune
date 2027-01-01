//! Checks the functions on signals whose result is known without the Python code
#![allow(clippy::unwrap_used)]

use std::f64::consts::TAU;
use std::ops::RangeInclusive;

use shaketune_core::Error;
use shaketune_core::dsp::numeric::{interp, median, moving_average_same, moving_average_valid, percentile};
use shaketune_core::dsp::{
    Grid, PeakDetection, Sample, Spectrum, Welch, Zone, detect_peaks, find_resonance, identify_low_energy_zones,
    window_size,
};
use shaketune_core::recording::{fill_lost_samples, is_stuck};
use shaketune_core::shapers::{Calibration, KALICO, KLIPPER, find_best_shaper};

const SAMPLE_RATE: f64 = 3200.0;
const ALL: RangeInclusive<f64> = 0.0..=f64::INFINITY;

fn sine(freq: f64, duration: f64) -> Vec<Sample> {
    let sample = |i: usize| {
        let time = i as f64 / SAMPLE_RATE;
        [100.0 + time, 1000.0 * (TAU * freq * time).sin(), 0.0, 9800.0]
    };
    (0..(duration * SAMPLE_RATE) as usize).map(sample).collect()
}

fn gaussian(freqs: &[f64], center: f64, height: f64) -> Vec<f64> {
    freqs.iter().map(|freq| height * (-((freq - center) / 3.0).powi(2)).exp()).collect()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} instead of {expected}");
}

#[test]
fn window_sizes_are_powers_of_2() {
    for (rate, size) in [(3200.0, 2048), (1600.0, 1024), (2048.0, 1024), (2050.0, 2048), (100.0, 64)] {
        assert_eq!(window_size(rate), size, "{rate}");
    }
}

#[test]
fn spectrum_of_a_sine_has_its_frequency_and_its_energy() {
    let mut welch = Welch::new(2048);
    welch.push(&sine(50.0, 10.0));
    let spectrum = welch.spectrum(SAMPLE_RATE).unwrap();
    assert_close(find_resonance(&spectrum.sum, &spectrum.freqs.values(), ALL).unwrap().freq, 50.0, 1e-9);
    // The energy of a sine is half of its squared amplitude
    assert_close(spectrum.sum.iter().sum::<f64>() * spectrum.freqs.step, 500_000.0, 5.0);
    assert!(spectrum.axes[1..].iter().flatten().all(|&power| power == 0.0));
}

#[test]
fn samples_can_be_added_in_any_number_of_parts() {
    let samples = sine(50.0, 3.0);
    let spectrum = |part_size: usize| {
        let mut welch = Welch::new(2048);
        samples.chunks(part_size).for_each(|part| welch.push(part));
        welch.spectrum(SAMPLE_RATE).unwrap()
    };
    assert_eq!(spectrum(samples.len()), spectrum(1));
    assert_eq!(spectrum(samples.len()), spectrum(777));
    assert_eq!(Welch::new(2048).spectrum(SAMPLE_RATE), None);
}

#[test]
fn separate_samples_can_be_shorter_than_a_window() {
    let mut welch = Welch::new(2048);
    welch.push_separate(&sine(100.0, 0.2));
    welch.push_separate(&sine(100.0, 2.0));
    welch.push_separate(&sine(100.0, 0.0));
    let spectrum = welch.spectrum(SAMPLE_RATE).unwrap();
    assert_close(spectrum.sum.iter().sum::<f64>() * spectrum.freqs.step, 500_000.0, 5_000.0);
}

#[test]
fn history_follows_a_change_of_frequency() {
    let mut samples = sine(50.0, 4.0);
    let changed = sine(125.0, 8.0);
    samples.extend_from_slice(&changed[samples.len()..]);
    let mut welch = Welch::new(2048).with_history();
    welch.push(&samples);
    let freqs = welch.spectrum(SAMPLE_RATE).unwrap().freqs.values();
    let (times, history) = welch.into_history(SAMPLE_RATE);
    assert_eq!(times.len, history.len());
    for (time, powers) in times.values().into_iter().zip(&history) {
        let found = find_resonance(powers, &freqs, ALL).unwrap().freq;
        if (time - 4.0).abs() > 0.4 {
            assert_close(found, if time < 4.0 { 50.0 } else { 125.0 }, 1e-9);
        }
    }
}

#[test]
fn damping_ratio_is_given_by_the_width_of_the_peak() {
    // Triangle of height 1 at 50 Hz, so its bandwidth at 1 / sqrt(2) is known
    let freqs = Grid::between(0.0, 100.0, 1001).values();
    let psd: Vec<f64> = freqs.iter().map(|freq| (1.0 - (freq - 50.0f64).abs() / 10.0).max(0.0)).collect();
    let bandwidth = 20.0 * (1.0 - 1.0 / 2f64.sqrt()) / 50.0;
    let expected = (0.5 - (1.0 / (4.0 + 4.0 * bandwidth.powi(2) - bandwidth.powi(4))).sqrt()).sqrt();
    let resonance = find_resonance(&psd, &freqs, ALL).unwrap();
    assert_eq!(resonance.index, 500);
    assert_close(resonance.damping_ratio.unwrap(), expected, 1e-12);
}

#[test]
fn width_of_a_resonance_is_measured_beyond_the_searched_range() {
    let freqs = Grid::between(0.0, 400.0, 801).values();
    let resonance_at_98 = gaussian(&freqs, 98.0, 1.0);
    let psd: Vec<f64> = resonance_at_98.iter().zip(gaussian(&freqs, 300.0, 5.0)).map(|(a, b)| a + b).collect();
    let found = find_resonance(&psd, &freqs, 0.0..=100.0).unwrap();
    let alone = find_resonance(&resonance_at_98, &freqs, ALL).unwrap();
    assert_eq!(found.freq, 98.0);
    assert_close(found.damping_ratio.unwrap(), alone.damping_ratio.unwrap(), 1e-9);
}

#[test]
fn a_resonance_above_the_searched_range_has_no_damping_ratio() {
    let freqs = Grid::between(0.0, 200.0, 401).values();
    let found = find_resonance(&gaussian(&freqs, 103.0, 1.0), &freqs, 0.0..=100.0).unwrap();
    assert_eq!((found.freq, found.damping_ratio), (100.0, None));
}

#[test]
fn damping_ratio_is_missing_without_a_complete_peak() {
    let freqs = Grid::between(0.0, 200.0, 401).values();
    assert_eq!(find_resonance(&[1.0; 401], &freqs, ALL).unwrap().damping_ratio, None);
    assert_eq!(find_resonance(&freqs, &freqs, ALL).unwrap().damping_ratio, None);
    assert_eq!(find_resonance(&freqs, &freqs, 300.0..=400.0), None);
    assert_eq!(find_resonance(&[], &[], ALL), None);
}

#[test]
fn small_peaks_are_ignored() {
    let freqs = Grid::between(0.0, 200.0, 401).values();
    let peaks = [(45.0, 1.0), (90.0, 0.6), (150.0, 0.02)].map(|(center, height)| gaussian(&freqs, center, height));
    let psd: Vec<f64> = (0..401).map(|i| peaks.iter().map(|peak| peak[i]).sum()).collect();
    let detection = PeakDetection { threshold: 0.05, relative_height: None, window_size: 5, vicinity: 3 };
    assert_eq!(detect_peaks(&psd, &detection), [90, 180]);
}

#[test]
fn peaks_near_the_ends_are_found() {
    let positions: Vec<f64> = (0..401).map(f64::from).collect();
    let detection = PeakDetection { threshold: 0.05, relative_height: None, window_size: 5, vicinity: 15 };
    for index in [4, 8, 390] {
        assert_eq!(detect_peaks(&gaussian(&positions, index as f64, 1.0), &detection), [index]);
    }
    assert!(detect_peaks(&[1.0, 2.0, 1.0], &detection).is_empty());
    assert!(detect_peaks(&[], &detection).is_empty());
}

#[test]
fn low_energy_zones_include_their_last_point_and_are_sorted() {
    let power = [9.0, 2.0, 2.0, 9.0, 10.0, 1.0, 1.0, 9.0];
    let expected = [Zone { start: 5, end: 6, energy: 10.0 }, Zone { start: 1, end: 2, energy: 20.0 }];
    assert_eq!(identify_low_energy_zones(&power, 0.7), expected);
    // A zone can be a single point, at the end of the curve too
    let expected = [Zone { start: 4, end: 4, energy: 10.0 }, Zone { start: 1, end: 1, energy: 20.0 }];
    assert_eq!(identify_low_energy_zones(&[10.0, 2.0, 10.0, 10.0, 1.0], 0.7), expected);
    assert_eq!(identify_low_energy_zones(&[1.0; 8], 0.7), []);
    assert_eq!(identify_low_energy_zones(&[], 0.7), []);
}

#[test]
fn lost_samples_are_estimated() {
    let samples = sine(70.0, 1.0);
    let mut damaged = samples.clone();
    damaged.drain(1000..1032);
    damaged.remove(200);
    let (repaired, lost) = fill_lost_samples(damaged).unwrap();
    assert_eq!((repaired.len(), lost), (samples.len(), 33));
    for (repaired, sample) in repaired.iter().zip(&samples) {
        assert_close(repaired[0], sample[0], 1e-9);
    }
    assert_close(repaired[200][1], (samples[199][1] + samples[201][1]) / 2.0, 1e-6);
}

#[test]
fn irregular_samples_are_not_modified() {
    let mut samples = sine(70.0, 1.0);
    for (i, sample) in samples.iter_mut().enumerate() {
        sample[0] += (i as f64).sin() * 0.1 / SAMPLE_RATE;
    }
    assert_eq!(fill_lost_samples(samples.clone()).unwrap(), (samples, 0));
}

#[test]
fn recordings_that_are_mostly_lost_are_refused() {
    // One hole of 100 or 101 samples in a recording of 100 samples
    let with_hole = |lost: usize| {
        let mut samples = sine(70.0, 1.0);
        samples.truncate(100 + lost);
        samples.drain(50..50 + lost);
        samples
    };
    assert_eq!(fill_lost_samples(with_hole(100)).unwrap().1, 100);
    assert_eq!(fill_lost_samples(with_hole(101)), Err(Error::TooManyLostSamples));
}

#[test]
fn constant_samples_are_only_accepted_for_a_short_time() {
    let mut samples = sine(70.0, 3.0);
    assert!(!is_stuck(&samples));
    let constant = samples[1000][1..].to_vec();
    samples[1000..4100].iter_mut().for_each(|sample| sample[1..].copy_from_slice(&constant));
    assert!(!is_stuck(&samples), "0.97 s without any change");
    samples[4100..4300].iter_mut().for_each(|sample| sample[1..].copy_from_slice(&constant));
    assert!(is_stuck(&samples), "1.03 s without any change");
    assert!(!is_stuck(&[]) && !is_stuck(&samples[..1]));
}

#[test]
fn shapers_cancel_the_vibration_they_are_made_for() {
    let (freq, damping_ratio) = (50.0, 0.1f64);
    let omega = TAU * freq;
    let damped = omega * (1.0 - damping_ratio.powi(2)).sqrt();
    for set in [&KLIPPER, &KALICO] {
        for shaper in set.shapers.iter().filter(|shaper| ["zv", "mzv", "zvd"].contains(&shaper.name)) {
            let pulses = (shaper.pulses)(freq, damping_ratio);
            let sum = |wave: fn(f64) -> f64| -> f64 {
                let steps = pulses.amplitudes.iter().zip(&pulses.times);
                steps.map(|(a, t)| a * (damping_ratio * omega * t).exp() * wave(damped * t)).sum()
            };
            assert_close(sum(f64::sin).hypot(sum(f64::cos)), 0.0, 1e-12);
        }
    }
}

#[test]
fn best_shaper_is_at_the_frequency_of_the_resonance() {
    let freqs = Grid::between(0.0, 200.0, 129);
    let sum = gaussian(&freqs.values(), 60.0, 1.0);
    let spectrum = Spectrum { freqs, axes: [sum.clone(), vec![0.0; 129], vec![0.0; 129]], sum };
    for set in [&KLIPPER, &KALICO] {
        let calibration = Calibration {
            set,
            spectrum: &spectrum,
            damping_ratio: 0.1,
            square_corner_velocity: 5.0,
            max_smoothing: None,
            max_freq: 200.0,
        };
        let shapers = find_best_shaper(&calibration).shapers;
        assert_eq!(shapers.len(), 5);
        assert_eq!(shapers[1].name, "mzv");
        assert_close(shapers[1].freq, 60.0, 4.0);
        assert!(shapers[1].vibrations < 0.02, "{}", shapers[1].vibrations);
        let (curve_freqs, response) = calibration.response_curve(&shapers[1]);
        assert_eq!(curve_freqs.len, response.len());
        assert_close(curve_freqs.step, if set.host == "klipper" { 0.2 } else { 1.5625 }, 1e-12);
    }
}

#[test]
fn numeric_functions_follow_numpy() {
    assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 75.0), 3.25);
    assert_eq!(percentile(&[1.0, 2.0], 100.0), 2.0);
    let (x, y) = ([1.0, 2.0, 4.0], [10.0, 20.0, 60.0]);
    assert_eq!([0.0, 1.0, 3.0, 4.0, 5.0].map(|value| interp(value, &x, &y)), [10.0, 10.0, 40.0, 60.0, 60.0]);
    assert_eq!(moving_average_valid(&[1.0, 2.0, 3.0, 4.0], 3), [2.0, 3.0]);
    assert_eq!(moving_average_same(&[3.0, 3.0, 3.0, 3.0], 3), [2.0, 3.0, 3.0, 2.0]);
}

#[test]
fn grids_can_be_truncated() {
    let mut grid = Grid::between(0.0, 10.0, 5);
    assert_eq!(grid.values(), [0.0, 2.5, 5.0, 7.5, 10.0]);
    grid.truncate(7.5);
    assert_eq!(grid.len, 4);
    grid.truncate(-1.0);
    assert_eq!(grid.len, 0);
    assert_eq!(Grid::between(3.0, 3.0, 1).values(), [3.0]);
}
