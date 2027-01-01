//! Checks how each analysis behaves with unusual printers and recordings
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use common::{Description, cases, sweep, write_stream};
use serde_json::{Value, json};
use shaketune_core::analyses::{Data, axes_map, belts, input_shaper, vibrations_profile};
use shaketune_core::analyze;
use shaketune_core::recording::{Belt, Subject};

fn recordings(case: &str) -> Vec<Description> {
    cases().into_iter().find(|known| known.name == case).unwrap().recordings
}

fn run(recordings: &[Description], parameters: Value) -> Data {
    let content = write_stream(&json!({}), recordings);
    analyze(&content[..], serde_json::from_value(parameters).unwrap()).unwrap().data
}

fn run_input_shaper(resonances: &[[f64; 3]], max_freq: f64) -> input_shaper::Data {
    match run(&[sweep(resonances)], json!({ "kind": "input_shaper", "max_freq": max_freq })) {
        Data::InputShaper(data) => data,
        _ => panic!("another analysis was run"),
    }
}

fn run_belts(first: f64, second: f64) -> belts::Data {
    let belt = |belt, resonance| Description { subject: Subject::Belt(belt), ..sweep(&[[resonance, 0.05, 1.0]]) };
    match run(&[belt(Belt::A, first), belt(Belt::B, second)], json!({ "kind": "belts", "kinematics": "corexy" })) {
        Data::Belts(data) => data,
        _ => panic!("another analysis was run"),
    }
}

fn run_vibrations(recordings: &[Description], kinematics: &str) -> vibrations_profile::Data {
    match run(recordings, json!({ "kind": "vibrations_profile", "kinematics": kinematics })) {
        Data::VibrationsProfile(data) => data,
        _ => panic!("another analysis was run"),
    }
}

fn run_axes_map(recordings: &[Description]) -> axes_map::Data {
    match run(recordings, json!({ "kind": "axes_map", "accel": 1500 })) {
        Data::AxesMap(data) => *data,
        _ => panic!("another analysis was run"),
    }
}

#[test]
fn vibrations_above_the_graph_are_not_the_main_resonance() {
    let mut recording = sweep(&[[60.0, 0.05, 1.0]]);
    recording.tone = [800.0, 200_000.0]; // such as the one of a fan
    let Data::InputShaper(data) = run(&[recording], json!({ "kind": "input_shaper" })) else { panic!() };
    assert!((data.main_resonance - 60.0).abs() < 3.0, "{}", data.main_resonance);
    assert!((0.03..0.06).contains(&data.damping_ratio), "{}", data.damping_ratio);
}

#[test]
fn a_graph_without_any_peak_is_accepted() {
    let data = run_input_shaper(&[[110.0, 0.05, 1.0]], 80.0);
    assert!(data.peaks.is_empty());
    assert!(!data.recommendations.is_empty());
}

#[test]
fn belt_peaks_are_paired_up_to_40_percent_of_their_frequency() {
    let distance = |first, second| run_belts(first, second).paired_peaks.first().map(|pair| pair.freq_delta);
    assert!(distance(60.0, 78.0).is_some_and(|distance| (16.0..=20.0).contains(&distance)));
    assert_eq!(distance(60.0, 100.0), None);
    assert!(distance(100.0, 78.0).is_some());
}

#[test]
fn the_score_does_not_depend_on_the_order_of_the_belts() {
    let score = |first, second| run_belts(first, second).comparison.unwrap().score;
    assert!((score(60.0, 66.0) - score(66.0, 60.0)).abs() < 1.0);
    assert!(score(60.0, 60.0) > score(60.0, 63.0) && score(60.0, 63.0) > score(60.0, 70.0));
}

#[test]
fn energies_are_never_negative() {
    let mut recording = recordings("vibrations_profile: healthy motors");
    recording.retain(|recording| matches!(recording.subject, Subject::Speed { speed, .. } if speed > 50.0));
    let data = run_vibrations(&recording, "corexy");
    assert!(data.speeds_energy.min.iter().all(|&energy| energy >= 0.0));
    assert!(data.angle_profiles.iter().flat_map(|profile| &profile.energies).any(|&energy| energy == 0.0));
}

#[test]
fn a_speed_missing_on_one_motor_is_interpolated() {
    let all = recordings("vibrations_profile: healthy motors");
    let without = |name: &str| {
        let kept: Vec<Description> =
            all.iter().filter(|recording| !recording.name.starts_with(name)).cloned().collect();
        assert_eq!(kept.len(), all.len() - 1);
        run_vibrations(&kept, "corexy")
    };
    let complete = run_vibrations(&all, "corexy");
    let found = without("vib_an45_00sp28_50");
    let position = found.speeds.values().iter().position(|&speed| speed > 28.0).unwrap();
    let [found, expected] = [&found, &complete].map(|data| data.angle_profiles[1].energies[position]);
    assert!((found / expected - 1.0).abs() < 0.3, "{found} instead of {expected}");
}

#[test]
fn a_reversed_axis_is_reported() {
    let mut recording = recordings("axes_map: tilted accelerometer");
    assert!(run_axes_map(&recording).warnings.is_empty());
    recording[0].direction = recording[0].direction.map(|value| -value);
    let data = run_axes_map(&recording);
    assert_eq!(data.axes_map.as_deref(), Some("-x, y, z"));
    assert_eq!(data.warnings, [axes_map::Warning::MirroredOrientation]);

    // The direction of an axis that did not move is deduced from the other ones, so it is always possible
    recording[2].direction = [0.0; 3];
    assert!(!run_axes_map(&recording).warnings.contains(&axes_map::Warning::MirroredOrientation));
}
