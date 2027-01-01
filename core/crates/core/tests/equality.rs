//! Checks that the results are the same as the ones of the Python code of version 7.1 with each host. They are saved in
//! `references/`, and `tools/references.py` creates them.
#![allow(clippy::unwrap_used, clippy::panic, clippy::print_stdout)]

mod common;

use std::collections::BTreeMap;

use common::{Case, cases, create_samples, write_stream};
use serde_json::{Value, json};
use shaketune_core::analyses::{Data, axes_map, belts, input_shaper, static_frequency, vibrations_profile};
use shaketune_core::compact::Map;
use shaketune_core::dsp::{Grid, Zone};
use shaketune_core::shapers::{KALICO, KLIPPER, ShaperSet};
use shaketune_core::{Report, analyze};

const TOLERANCE: f64 = 1e-9;
/// The maps have 256 levels, so they are only compared with the mean values of the tables
const MAP_TOLERANCE: f64 = 0.03;

const HOSTS: [(&ShaperSet, &str, &str); 2] = [
    (&KLIPPER, include_str!("references/shapers_klipper.json"), include_str!("references/results_klipper.json")),
    (&KALICO, include_str!("references/shapers_kalico.json"), include_str!("references/results_kalico.json")),
];

/// Compares the values of a result with its reference, and remembers the largest difference of each one
struct Comparison {
    case: String,
    largest: BTreeMap<&'static str, f64>,
}

impl Comparison {
    fn check(&mut self, name: &'static str, difference: f64, tolerance: f64) {
        assert!(difference <= tolerance, "{}: {name} differs by {difference:e}", self.case);
        let largest = self.largest.entry(name).or_default();
        *largest = largest.max(difference);
    }

    fn value(&mut self, name: &'static str, actual: f64, expected: &Value) {
        let expected = expected.as_f64().unwrap_or_else(|| panic!("{}: no reference for {name}", self.case));
        // An absolute difference is used for the values close to zero
        self.check(name, (actual - expected).abs() / expected.abs().max(1.0), TOLERANCE);
    }

    fn exact<T: serde::Serialize>(&self, name: &'static str, actual: T, expected: &Value) {
        assert_eq!(&serde_json::to_value(actual).unwrap(), expected, "{}: {name}", self.case);
    }

    /// The differences are relative to the highest value of the curve
    fn curve(&mut self, name: &'static str, actual: &[f64], expected: &Value) {
        let scale = actual.iter().fold(f64::MIN_POSITIVE, |highest, value| highest.max(value.abs()));
        self.scaled_curve(name, actual, expected, scale, TOLERANCE);
    }

    /// The long references only have some of their points, and their sum
    fn scaled_curve(&mut self, name: &'static str, actual: &[f64], expected: &Value, scale: f64, tolerance: f64) {
        let (points, step, length) = match expected.as_array() {
            Some(points) => (points, 1, points.len() as u64),
            None => {
                let sum = expected["sum"].as_f64().unwrap();
                let difference = (actual.iter().sum::<f64>() - sum).abs() / (scale * actual.len() as f64);
                self.check(name, difference, tolerance);
                let step = expected["step"].as_u64().unwrap() as usize;
                (expected["points"].as_array().unwrap(), step, expected["length"].as_u64().unwrap())
            }
        };
        assert_eq!(actual.len() as u64, length, "{}: length of {name}", self.case);
        for (actual, expected) in actual.iter().step_by(step).zip(points) {
            self.check(name, (actual - expected.as_f64().unwrap()).abs() / scale, tolerance);
        }
    }

    fn grid(&mut self, name: &'static str, actual: &Grid, expected: &Value) {
        self.curve(name, &actual.values(), expected);
    }

    fn map(&mut self, name: &'static str, map: &Map, expected: &Value) {
        let value = |row: usize, column: usize| {
            let level = f64::from(map.levels[row * map.columns + column]);
            10f64.powf(map.log_min + level / 255.0 * (map.log_max - map.log_min))
        };
        let mean = |values: Vec<f64>| values.iter().sum::<f64>() / values.len() as f64;
        let by_row: Vec<f64> =
            (0..map.rows).map(|row| mean((0..map.columns).map(|column| value(row, column)).collect())).collect();
        let by_column: Vec<f64> =
            (0..map.columns).map(|column| mean((0..map.rows).map(|row| value(row, column)).collect())).collect();
        let highest = |values: &[f64]| values.iter().copied().fold(0.0, f64::max);
        self.scaled_curve(name, &by_row, &expected["by_row"], highest(&by_row), MAP_TOLERANCE);
        self.scaled_curve(name, &by_column, &expected["by_column"], highest(&by_column), MAP_TOLERANCE);
        self.value(name, 10f64.powf(map.log_max), &expected["max"]);
    }

    /// The vibrations are the same in opposite directions, so zones can have the same energy. Their order then only
    /// depends on rounding errors: they are compared by position, and their order separately
    fn zones(&mut self, name: &'static str, actual: &[Zone], expected: &Value) {
        assert!(actual.windows(2).all(|pair| pair[0].energy <= pair[1].energy), "{}: order of {name}", self.case);
        let mut actual = actual.to_vec();
        actual.sort_by_key(|zone| zone.start);
        let mut expected = expected.as_array().unwrap().clone();
        expected.sort_by_key(|zone| zone["start"].as_u64());
        assert_eq!(actual.len(), expected.len(), "{}: {name}", self.case);
        for (zone, expected) in actual.iter().zip(&expected) {
            self.exact(name, zone.start, &expected["start"]);
            self.exact(name, zone.end, &expected["end"]);
            self.value(name, zone.energy, &expected["energy"]);
        }
    }

    fn input_shaper(&mut self, data: &input_shaper::Data, expected: &Value) {
        self.grid("freqs", &data.freqs, &expected["freqs"]);
        // An axis can be almost motionless, so its differences are relative to the three axes together
        let highest = data.psd_sum.iter().copied().fold(0.0, f64::max);
        self.scaled_curve("psd", &data.psd_sum, &expected["psd_sum"], highest, TOLERANCE);
        self.scaled_curve("psd", &data.psd_x, &expected["psd_x"], highest, TOLERANCE);
        self.scaled_curve("psd", &data.psd_y, &expected["psd_y"], highest, TOLERANCE);
        self.scaled_curve("psd", &data.psd_z, &expected["psd_z"], highest, TOLERANCE);
        self.exact("peaks", &data.peaks, &expected["peaks"]);
        self.value("thresholds", data.detection_threshold, &expected["detection_threshold"]);
        self.value("thresholds", data.effect_threshold, &expected["effect_threshold"]);
        self.value("main_resonance", data.main_resonance, &expected["main_resonance"]);
        self.value("damping_ratio", data.damping_ratio, &expected["damping_ratio"]);
        let shapers = expected["shapers"].as_array().unwrap();
        assert_eq!(data.shapers.len(), shapers.len());
        for (shaper, expected) in data.shapers.iter().zip(shapers) {
            self.exact("shaper", shaper.name, &expected["name"]);
            self.value("shaper: freq", shaper.freq, &expected["freq"]);
            self.value("shaper: vibrations", shaper.vibrations, &expected["vibrations"]);
            self.value("shaper: smoothing", shaper.smoothing, &expected["smoothing"]);
            self.value("shaper: max_accel", shaper.max_accel, &expected["max_accel"]);
            self.grid("shaper: freqs", &shaper.freqs, &expected["freqs"]);
            self.curve("shaper: response", &shaper.response, &expected["response"]);
            self.curve("shaper: filtered_psd", &shaper.filtered_psd, &expected["filtered_psd"]);
        }
        let recommendations = expected["recommendations"].as_array().unwrap();
        assert_eq!(data.recommendations.len(), recommendations.len());
        for (recommendation, expected) in data.recommendations.iter().zip(recommendations) {
            self.exact("recommendation", recommendation.purpose, &expected["purpose"]);
            self.exact("recommendation", recommendation.shaper, &expected["shaper"]);
            self.value("recommendation", recommendation.freq, &expected["freq"]);
        }
        self.grid("times", &data.times, &expected["spectrogram"]["times"]);
        self.map("(map) spectrogram", &data.spectrogram, &expected["spectrogram"]["powers"]);
    }

    fn belts(&mut self, data: &belts::Data, expected: &Value) {
        self.grid("freqs", &data.freqs, &expected["freqs"]);
        for (belt, expected) in data.belts.iter().zip(expected["belts"].as_array().unwrap()) {
            assert_eq!(expected["name"], format!("{:?}", belt.belt));
            self.curve("psd", &belt.psd, &expected["psd"]);
            self.exact("peaks", &belt.peaks, &expected["peaks"]);
            self.exact("unpaired_peaks", &belt.unpaired_peaks, &expected["unpaired_peaks"]);
        }
        let pairs = expected["paired_peaks"].as_array().unwrap();
        assert_eq!(data.paired_peaks.len(), pairs.len());
        for (pair, expected) in data.paired_peaks.iter().zip(pairs) {
            self.exact("paired_peaks", pair.positions, &expected["positions"]);
            self.value("paired_peaks", pair.freq_delta, &expected["freq_delta"]);
            self.value("paired_peaks", pair.amplitude_delta, &expected["amplitude_delta"]);
        }
        let expected = &expected["comparison"];
        let Some(comparison) = &data.comparison else {
            return assert!(expected.is_null(), "{}: no comparison", self.case);
        };
        self.value("score", comparison.score, &expected["score"]);
        self.exact("score_level", comparison.score_level, &expected["score_level"]);
        self.value("overlap", comparison.overlap, &expected["overlap"]);
        self.value("mismatch", comparison.mismatch, &expected["mismatch"]);
        self.value("strength_ratio", comparison.strength_ratio, &expected["strength_ratio"]);
        let stronger_belt = comparison.stronger_belt.map(|belt| format!("{belt:?}"));
        self.exact("stronger_belt", stronger_belt, &expected["stronger_belt"]);
        self.value("good_zone", comparison.good_zone.height, &expected["good_zone"]["height"]);
        self.value("good_zone", comparison.good_zone.decay, &expected["good_zone"]["decay"]);
    }

    fn static_frequency(&mut self, data: &static_frequency::Data, expected: &Value) {
        self.grid("freqs", &data.freqs, &expected["freqs"]);
        self.grid("times", &data.times, &expected["spectrogram"]["times"]);
        self.map("(map) spectrogram", &data.spectrogram, &expected["spectrogram"]["powers"]);
        self.curve("energy", &data.energy, &expected["energy"]);
    }

    fn vibrations_profile(&mut self, data: &vibrations_profile::Data, expected: &Value) {
        self.exact("only_steady_speeds", data.only_steady_speeds, &expected["only_steady_speeds"]);
        self.grid("speeds", &data.speeds, &expected["speeds"]);
        self.grid("angles", &data.angles, &expected["angles"]);
        self.map("(map) energies", &data.energies, &expected["energies"]);
        for (profile, expected) in data.angle_profiles.iter().zip(expected["angle_profiles"].as_array().unwrap()) {
            self.exact("angle_profiles", profile.angle, &expected["angle"]);
            self.curve("angle_profiles", &profile.energies, &expected["energies"]);
        }
        self.curve("angles_energy", &data.angles_energy, &expected["angles_energy"]);
        let (energy, expected_energy) = (&data.speeds_energy, &expected["speeds_energy"]);
        self.curve("speeds_energy", &energy.min, &expected_energy["min"]);
        self.curve("speeds_energy", &energy.max, &expected_energy["max"]);
        self.curve("speeds_energy", &energy.variance, &expected_energy["variance"]);
        self.curve("speeds_energy", &energy.vibration_metric, &expected_energy["vibration_metric"]);
        self.exact("speed_peaks", &data.speed_peaks, &expected["speed_peaks"]);
        self.zones("good_speeds", &data.good_speeds, &expected["good_speeds"]);
        self.zones("good_angles", &data.good_angles, &expected["good_angles"]);
        self.value("symmetry", data.symmetry, &expected["symmetry"]);
        self.grid("freqs", &data.freqs, &expected["freqs"]);
        for (profile, expected) in data.motor_profiles.iter().zip(expected["motor_profiles"].as_array().unwrap()) {
            self.exact("motor_profiles", profile.angle, &expected["angle"]);
            self.curve("motor_profiles", &profile.psd, &expected["psd"]);
        }
        self.curve("global_motor_profile", &data.global_motor_profile, &expected["global_motor_profile"]);
        let resonance = data.motor_resonance.unwrap();
        self.value("motor_resonance", resonance.freq, &expected["motor_resonance"]["freq"]);
        self.exact("motor_resonance", resonance.index, &expected["motor_resonance"]["index"]);
        self.value(
            "motor_damping_ratio",
            resonance.damping_ratio.unwrap(),
            &expected["motor_resonance"]["damping_ratio"],
        );
        let has_low_frequencies = &expected["has_low_frequency_vibrations"];
        self.exact("has_low_frequency_vibrations", data.has_low_frequency_vibrations, has_low_frequencies);
    }

    fn axes_map(&mut self, data: &axes_map::Data, expected: &Value) {
        self.exact("axes_map", &data.axes_map, &expected["axes_map"]);
        self.exact("extrapolated_axis", data.extrapolated_axis, &expected["extrapolated_axis"]);
        self.exact("warnings", &data.warnings, &expected["warnings"]);
        self.value("gravity", data.gravity, &expected["gravity"]);
        self.value("noise_level", data.noise_level, &expected["noise_level"]);
        self.exact("noise", data.noise, &expected["noise"]);
        for (movement, expected) in data.movements.iter().zip(expected["movements"].as_array().unwrap()) {
            self.exact("detected_direction", movement.detected_direction, &expected["detected_direction"]);
            self.curve("measured_direction", &movement.measured_direction, &expected["measured_direction"]);
            self.value("angle_error", movement.angle_error, &expected["angle_error"]);
            self.value("confidence", movement.confidence, &expected["confidence"]);
            self.curve("peak_velocities", &movement.peak_velocities, &expected["peak_velocities"]);
            self.curve("peak_times", &movement.peak_times, &expected["peak_times"]);
            self.grid("times", &movement.times, &expected["times"]);
            for (curves, name) in [(&movement.accelerations, "accelerations"), (&movement.velocities, "velocities")] {
                for (axis, curve) in [&curves.x, &curves.y, &curves.z].into_iter().enumerate() {
                    self.curve("accelerations and velocities", curve, &expected[name][axis]);
                }
            }
        }
        for (row, expected) in data.rotation_matrix.unwrap().iter().zip(expected["rotation_matrix"].as_array().unwrap())
        {
            self.scaled_curve("rotation_matrix", row, expected, 1.0, TOLERANCE);
        }
        self.scaled_curve("euler_angles", &data.euler_angles.unwrap(), &expected["euler_angles"], 180.0, TOLERANCE);
    }

    fn report(&mut self, report: &Report, reference: &Value) {
        self.exact("total", report.quality.total, &reference["total"]);
        self.exact("lost", report.quality.lost, &reference["lost"]);
        self.exact("warnings", &report.warnings, &reference["warnings"]);
        let expected = &reference["data"];
        match &report.data {
            Data::AxesMap(data) => self.axes_map(data, expected),
            Data::Belts(data) => self.belts(data, expected),
            Data::InputShaper(data) => self.input_shaper(data, expected),
            Data::StaticFrequency(data) => self.static_frequency(data, expected),
            Data::VibrationsProfile(data) => self.vibrations_profile(data, expected),
        }
    }
}

fn check_kind(kind: &str) {
    let is_checked = |case: &Case| case.parameters["kind"] == kind;
    let positions: Vec<usize> = (0..cases().len()).filter(|&index| is_checked(&cases()[index])).collect();
    assert!(!positions.is_empty());
    for (set, _, results) in HOSTS {
        let references: Vec<Value> = serde_json::from_str(results).unwrap();
        let mut comparison = Comparison { case: String::new(), largest: BTreeMap::new() };
        for &position in &positions {
            let (case, reference) = (&cases()[position], &references[position]);
            assert_eq!(reference["name"], case.name);
            comparison.case = format!("{} with {}", case.name, set.host);
            for (description, checksum) in case.recordings.iter().zip(reference["checksums"].as_array().unwrap()) {
                let checksum_here: f64 = create_samples(description).as_flattened().iter().sum();
                comparison.value("(synthetic recording)", checksum_here, checksum);
            }
            let content = write_stream(&json!({ "host": set.host }), &case.recordings);
            let report = analyze(&content[..], serde_json::from_value(case.parameters.clone()).unwrap()).unwrap();
            assert!(!report.truncated);
            comparison.report(&report, reference);
        }
        println!("Largest relative differences for {kind} with {}:", set.host);
        comparison.largest.iter().for_each(|(name, difference)| println!("  {name}: {difference:.1e}"));
    }
}

#[test]
fn input_shaper_is_the_same() {
    check_kind("input_shaper");
}

#[test]
fn belts_are_the_same() {
    check_kind("belts");
}

#[test]
fn static_frequency_is_the_same() {
    check_kind("static_frequency");
}

#[test]
fn vibrations_profile_is_the_same() {
    check_kind("vibrations_profile");
}

#[test]
fn axes_map_is_the_same() {
    check_kind("axes_map");
}

#[test]
fn shaper_definitions_are_the_same() {
    for (set, definitions, _) in HOSTS {
        let definitions: Vec<Value> = serde_json::from_str(definitions).unwrap();
        let mut names: Vec<&str> = definitions.iter().map(|definition| definition["name"].as_str().unwrap()).collect();
        names.dedup();
        assert_eq!(names, set.shapers.iter().map(|shaper| shaper.name).collect::<Vec<_>>());
        let mut comparison = Comparison { case: set.host.to_string(), largest: BTreeMap::new() };
        for definition in &definitions {
            let shaper = set.shapers.iter().find(|shaper| definition["name"] == shaper.name).unwrap();
            let number = |name: &str| definition[name].as_f64().unwrap();
            comparison.exact("min_freq", shaper.min_freq, &definition["min_freq"]);
            let pulses = (shaper.pulses)(number("freq"), number("damping_ratio"));
            comparison.curve("amplitudes", &pulses.amplitudes, &definition["amplitudes"]);
            comparison.curve("times", &pulses.times, &definition["times"]);
        }
        println!("Largest relative differences of the shapers of {}: {:?}", set.host, comparison.largest);
    }
}
