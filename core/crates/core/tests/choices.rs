//! Deliberate choices that can look like mistakes. Each test explains one of them
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use common::{Description, cases, sweep, write_stream};
use serde_json::{Value, json};
use shaketune_core::analyses::{Data, input_shaper, vibrations_profile};
use shaketune_core::analyze;
use shaketune_core::recording::Subject;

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

fn run_vibrations(recordings: &[Description], kinematics: &str) -> vibrations_profile::Data {
    match run(recordings, json!({ "kind": "vibrations_profile", "kinematics": kinematics })) {
        Data::VibrationsProfile(data) => data,
        _ => panic!("another analysis was run"),
    }
}

/// The peak is measured at 1/sqrt(2) of its height instead of 1/2, because the window of the spectrum widens it. This
/// gave better shapers on real printers, but the result is not the damping ratio of the printer
#[test]
fn damping_ratio_is_not_the_real_one() {
    let measured = |damping_ratio: f64| run_input_shaper(&[[60.0, damping_ratio, 1.0]], 200.0).damping_ratio;
    assert!((0.022..0.028).contains(&measured(0.02)));
    assert!((0.036..0.042).contains(&measured(0.05)));
    assert!((0.060..0.075).contains(&measured(0.10)));
}

/// The spectrum is the one of the hosts, which count one interval too many, unlike the analysis of the constant speeds
#[test]
fn sample_rate_is_slightly_overestimated() {
    let mut recording = recordings("vibrations_profile: healthy motors");
    let steady = run_vibrations(&recording, "corexy");
    assert!((steady.freqs.step * 2048.0 - 3200.0).abs() < 1e-6);
    recording.iter_mut().for_each(|recording| recording.steady_periods = None);
    let whole = run_vibrations(&recording, "corexy");
    assert!((3200.5..3202.0).contains(&(whole.freqs.step * 2048.0)));
}

/// 10% is added to all the scores, so the one of unrelated motors is not zero
#[test]
fn symmetry_starts_at_10_percent() {
    let mut recording = recordings("vibrations_profile: healthy motors");
    for recording in &mut recording {
        let Subject::Speed { angle, speed } = recording.subject else { panic!() };
        // One motor vibrates at low speeds only, and the other one at high speeds only
        recording.tone[1] = if (angle == 45.0) == (speed < 60.0) { 5000.0 } else { 0.0 };
        recording.resonances.clear();
    }
    assert_eq!(run_vibrations(&recording, "corexy").symmetry, 10.0);
}
