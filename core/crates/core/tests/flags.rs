//! Checks what one recording says besides its curves: the peaks that count, the resonances, the flags, the reasons of
//! the shapers, and what the result of the motors keeps
#![allow(clippy::unwrap_used, clippy::panic, clippy::print_stdout)]

mod common;

use common::{Description, cases, create_samples, sweep, write_measurements, write_stream};
use serde_json::{Value, json};
use shaketune_core::analyses::axis_peaks::Origin;
use shaketune_core::analyses::vibrations_profile::energies_map;
use shaketune_core::analyses::{Confidence, Data, input_shaper, vibrations_profile};
use shaketune_core::compact::Map;
use shaketune_core::findings::Finding;
use shaketune_core::shapers::Reason;
use shaketune_core::{Report, analyze};

fn analyze_axis(description: &Description) -> (Report, input_shaper::Data) {
    let content = write_stream(&json!({}), std::slice::from_ref(description));
    let report = analyze(&content[..], serde_json::from_value(json!({ "kind": "input_shaper" })).unwrap()).unwrap();
    let Data::InputShaper(data) = report.data.clone() else { panic!("not the result of an axis") };
    (report, data)
}

fn finding<'a>(report: &'a Report, id: &str) -> Option<&'a Finding> {
    assert!(report.checks_run.contains(&id), "{id} was not checked");
    report.findings.iter().find(|finding| finding.id == id)
}

#[test]
fn one_clean_peak_has_no_flag() {
    let (report, data) = analyze_axis(&sweep(&[[47.3, 0.05, 1.0]]));
    assert_eq!((data.effect_peaks.len(), data.main_peak), (1, Some(0)));
    // The spectrum has a point every 1.6 Hz: the top of the peak is found between two of them
    assert!((data.effect_peaks[0].freq - 47.3).abs() < 0.4, "{}", data.effect_peaks[0].freq);
    assert!(finding(&report, "two_peaks").is_none() && finding(&report, "wrong_axes_map").is_none());
    assert!(!report.checks_run.contains(&"rocking_carriage"), "it needs a second peak");

    let resonances = &data.resonances;
    assert_eq!(
        (resonances.origin, resonances.damping_measured, resonances.list.len()),
        (Origin::SpectrumEstimate, true, 1)
    );
    let resonance = resonances.list[0];
    assert_eq!(
        (resonance.resonance.freq, resonance.resonance.gain, resonance.peak),
        (data.effect_peaks[0].freq, 1.0, 0)
    );
    assert!(resonance.resonance.damping_ratio > data.damping_ratio);
}

#[test]
fn two_peaks_are_flagged_even_when_they_are_close() {
    for (second, weight) in [(75.0, 0.6), (54.0, 0.9)] {
        let (report, data) = analyze_axis(&sweep(&[[44.0, 0.04, 1.0], [second, 0.04, weight]]));
        let freqs: Vec<f64> = data.effect_peaks.iter().map(|peak| peak.freq).collect();
        assert_eq!(freqs.len(), 2, "{freqs:?}");
        assert!((freqs[0] - 44.0).abs() < 1.0 && (freqs[1] - second).abs() < 1.0, "{freqs:?}");

        let finding = finding(&report, "two_peaks").unwrap();
        let main = data.effect_peaks[data.main_peak.unwrap()].freq;
        let other = freqs.iter().copied().find(|freq| *freq != main).unwrap();
        assert_eq!(finding.values, [("peaks", 2.0), ("freq", other), ("main_freq", main)].into());
        assert_eq!((finding.marks.len(), finding.marks[0].from), (1, other));

        let gains: Vec<f64> = data.resonances.list.iter().map(|resonance| resonance.resonance.gain).collect();
        assert!((gains.iter().sum::<f64>() - 1.0).abs() < 1e-12 && gains.iter().all(|gain| *gain > 0.1), "{gains:?}");
    }
}

#[test]
fn a_test_felt_on_another_sensor_axis_is_a_wrong_axes_map() {
    let mut turned = sweep(&[[47.3, 0.05, 1.0]]);
    turned.direction = [0.1, 0.05, 0.99];
    let (report, _) = analyze_axis(&turned);
    let finding = finding(&report, "wrong_axes_map").unwrap();
    assert_eq!(finding.subject, Some("z"));
    assert!(finding.values["low_part"] > 0.9 && finding.values["main_part"] > 0.9, "{:?}", finding.values);

    // A sensor that is only tilted feels the test on the right axis
    let mut tilted = sweep(&[[47.3, 0.05, 1.0]]);
    tilted.direction = [0.8, 0.45, 0.4];
    assert!(finding_of(&tilted, "wrong_axes_map").is_none());
}

fn finding_of(description: &Description, id: &str) -> Option<Finding> {
    finding(&analyze_axis(description).0, id).cloned()
}

#[test]
fn a_second_peak_in_another_direction_is_a_rocking_carriage() {
    // The first resonance moves along X, the second one mostly along Z
    let (slide, mut rock) = (sweep(&[[44.0, 0.04, 1.0]]), sweep(&[[75.0, 0.04, 0.6]]));
    rock.direction = [0.6, 0.0, 0.8];
    rock.noise = 0.0;
    let mut samples = create_samples(&slide);
    for (sample, other) in samples.iter_mut().zip(create_samples(&rock)) {
        (1..4).for_each(|axis| sample[axis] += other[axis]);
    }
    let content = write_measurements(&json!({}), &[(&slide, samples)]);
    let report = analyze(&content[..], serde_json::from_value(json!({ "kind": "input_shaper" })).unwrap()).unwrap();
    let finding = finding(&report, "rocking_carriage").unwrap();
    assert_eq!((finding.subject, finding.confidence), (Some("z"), Confidence::Medium));
    assert!((finding.values["freq"] - 75.0).abs() < 1.0 && finding.values["part"] > 0.5, "{:?}", finding.values);

    // Two peaks along the axis of the test only
    assert!(finding_of(&sweep(&[[44.0, 0.04, 1.0], [75.0, 0.04, 0.6]]), "rocking_carriage").is_none());
}

#[test]
fn a_constant_tone_can_be_a_fan() {
    let tone = |amplitude: f64| {
        let mut description = sweep(&[[47.3, 0.05, 1.0]]);
        description.tone = [83.0, amplitude];
        analyze_axis(&description).1.constant_tone.unwrap()
    };
    let none = tone(0.0);
    assert!(none.fan.is_none(), "{none:?}");
    let fan = tone(2500.0);
    assert!((fan.freq - 83.0).abs() < 1.7 && fan.fan.is_some() && !fan.near_main_peak, "{fan:?}");
    println!("ratio without a tone: {:.1}, with one: {:.1}", none.ratio, fan.ratio);
}

#[test]
fn each_shaper_says_why_it_leads_or_not() {
    let (_, data) = analyze_axis(&sweep(&[[47.3, 0.05, 1.0]]));
    let first = &data.shapers[0];
    assert_eq!((first.choice.reason, first.choice.against), (Reason::FirstTested, None));
    let mut leader = first.name;
    for shaper in &data.shapers[1..] {
        assert_eq!(shaper.choice.against, Some(leader), "{}", shaper.name);
        if shaper.choice.reason != Reason::NotBetter {
            leader = shaper.name;
        }
        let vibrations = shaper.vibrations;
        let score = shaper.smoothing * (vibrations.powf(1.5) + vibrations * 0.2 + 0.01);
        assert!((shaper.score - score).abs() < 1e-12);
    }
    // The last one that took the lead is the choice of the host
    assert_eq!(data.recommendations.last().unwrap().shaper, leader);
}

fn analyze_motors(name: &str) -> (Report, vibrations_profile::Data) {
    let case = cases().into_iter().find(|case| case.name == name).unwrap();
    let content = write_stream(&json!({}), &case.recordings);
    let report = analyze(&content[..], serde_json::from_value(case.parameters).unwrap()).unwrap();
    let Data::VibrationsProfile(data) = report.data.clone() else { panic!("not the result of the motors") };
    (report, data)
}

#[test]
fn the_energies_of_the_motors_are_made_again_from_two_curves() {
    let (report, data) = analyze_motors("vibrations_profile: healthy motors");
    let stored: Value = serde_json::to_value(&report).unwrap();
    assert!(stored["data"].get("energies").is_none());
    let curves = serde_json::from_value(stored["data"]["motor_energies"].clone()).unwrap();
    let (speeds, angles) = (stored["data"]["speeds"].clone(), stored["data"]["angles"].clone());
    let energies =
        energies_map(&curves, &serde_json::from_value(speeds).unwrap(), &serde_json::from_value(angles).unwrap());
    assert_eq!(Map::from_rows(&energies.unwrap()), data.energies);

    let mut wrong = curves.clone();
    wrong[1].angle = 90.0;
    assert_eq!(energies_map(&wrong, &data.speeds, &data.angles).unwrap_err().code(), "invalid_parameter");
}

#[test]
fn quiet_zones_are_wide_and_away_from_the_noisy_speeds() {
    for name in ["vibrations_profile: healthy motors", "vibrations_profile: different motors with a missing speed"] {
        let (report, data) = analyze_motors(name);
        assert!(!data.noisy_speeds.is_empty() && !data.quiet_speeds.is_empty(), "{name}");
        assert_eq!(data.noisy_speeds.len(), data.speed_peaks.len());
        for [start, end] in &data.quiet_speeds {
            assert!(end - start > 8.0, "{name}: {start} to {end}");
            assert!(data.noisy_speeds.iter().all(|noisy| noisy < &(start - 3.0) || noisy > &(end + 3.0)), "{name}");
        }
        assert!(data.quiet_speeds.windows(2).all(|pair| pair[0][1] < pair[1][0]));
        // Two motors are only expected to be alike on diagonal belts
        assert_eq!(report.checks_run.contains(&"motors_not_alike"), data.motors_on_diagonals, "{name}");
        println!(
            "{name}: symmetry {:.0}%, quiet {:?}, noisy {:?}",
            data.symmetry, data.quiet_speeds, data.noisy_speeds
        );
    }
}

#[test]
fn motors_that_vibrate_differently_are_flagged() {
    let (report, data) = analyze_motors("vibrations_profile: healthy motors");
    assert!(data.symmetry > 85.0 && finding(&report, "motors_not_alike").is_none());

    // The motor of the second diagonal vibrates at other speeds
    let mut case = cases().into_iter().find(|case| case.name == "vibrations_profile: healthy motors").unwrap();
    for recording in &mut case.recordings {
        if recording.name.contains("135") {
            recording.resonances[0][0] *= 1.8;
        }
    }
    let content = write_stream(&json!({}), &case.recordings);
    let report = analyze(&content[..], serde_json::from_value(case.parameters).unwrap()).unwrap();
    let finding = finding(&report, "motors_not_alike").unwrap();
    assert!(finding.values["symmetry"] < 85.0, "{:?}", finding.values);
}

#[test]
fn a_configuration_that_does_not_have_the_measured_axes_map_is_flagged() {
    let case = cases().into_iter().find(|case| case.name == "axes_map: moving gantry").unwrap();
    let with_sensor = |sensor: Value| {
        let content = write_stream(&json!({ "sensor": sensor }), &case.recordings);
        analyze(&content[..], serde_json::from_value(case.parameters.clone()).unwrap()).unwrap()
    };
    // A recording that does not say the map of the configuration has nothing to compare
    let unknown = with_sensor(json!({}));
    assert!(!unknown.checks_run.contains(&"axes_map_differs"));
    let Data::AxesMap(data) = unknown.data else { panic!("not the result of the sensor") };
    let found = data.axes_map.unwrap();

    let same = with_sensor(json!({ "axes_map": found.to_uppercase().replace(' ', "") }));
    assert!(finding(&same, "axes_map_differs").is_none());
    let other = if found.starts_with('-') { "z,y,x" } else { "-z, y, x" };
    let finding = finding_in(&with_sensor(json!({ "axes_map": other })), "axes_map_differs");
    assert_eq!((finding.confidence, finding.subject), (Confidence::High, None));
}

fn finding_in(report: &Report, id: &str) -> Finding {
    finding(report, id).cloned().unwrap()
}
