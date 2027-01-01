//! Checks what depends on a result and on settings: the ringing against the prototype of the page, then the words and
//! the advice on known cases
#![allow(clippy::unwrap_used, clippy::panic, clippy::print_stdout)]

use serde_json::{Value, json};
use shaketune_core::Error;
use shaketune_core::decisions::{
    AccelReason, Axis, AxisReason, AxisResult, Filter, FilterNote, Motors, Quantity, SpeedState, Varied, Word,
    advise_accel, advise_filter, advise_speed, alike, compare_axes, compare_settings, compare_values, describe_shaper,
    list_filters, noise_at, ringing, ringing_curve, shaper_response, vibrations_left, wall,
};
use shaketune_core::ringing::Walls;

fn reference() -> Value {
    serde_json::from_str(include_str!("references/ringing.json")).unwrap()
}

/// An axis of the printer of the reference
fn axis(name: &str) -> Axis {
    let mut axis = reference()["axes"][name].clone();
    axis["host"] = json!("klipper");
    serde_json::from_value(axis).unwrap()
}

fn filter(shaper: &str, freq: f64) -> Filter {
    Filter { shaper: shaper.to_string(), freq, damping_ratio: None }
}

const WALLS: Walls = Walls { speed: 100.0, accel: 5000.0, square_corner_velocity: 5.0 };

fn assert_close(name: &str, value: f64, expected: f64, tolerance: f64) {
    assert!((value - expected).abs() <= tolerance * expected.abs() + 1e-9, "{name}: {value} instead of {expected}");
}

#[test]
fn the_ringing_is_the_one_of_the_prototype() {
    let reference = reference();
    println!("{:<18} {:>10} {:>10} {:>9} {:>6} {:>12}", "case", "prototype", "core", "speed", "shift", "step by step");
    for case in reference["cases"].as_array().unwrap() {
        let number = |name: &str| case[name].as_f64().unwrap();
        let (name, shaper) = (case["axis"].as_str().unwrap(), case["shaper"].as_str().unwrap());
        let (axis, filter) = (axis(name), filter(shaper, number("freq")));
        let walls = Walls { speed: number("speed"), accel: number("accel"), ..WALLS };
        let label = format!("{name} {shaper} {} {}", walls.speed, walls.accel);

        let worst = ringing(&axis, &filter, &walls, None).unwrap();
        assert_close(&label, worst.um, number("worst"), 1e-6);
        assert_close(&label, worst.speed, number("worst_speed"), 1e-6);
        assert_close(&label, worst.wavelength, number("wavelength"), 1e-6);
        assert_eq!(worst.shift, number("shift"), "{label}");

        let drawn = Walls { speed: worst.speed, ..walls };
        let profile = wall(&axis, &filter, &drawn, None, worst.shift, &[0.0, 0.5, 1.0, 2.0, 5.0]).unwrap();
        for (value, expected) in profile.iter().zip(case["wall"].as_array().unwrap()) {
            assert!((value - expected.as_f64().unwrap()).abs() < 1e-4, "{label}: wall {value} instead of {expected}");
        }
        let effect = describe_shaper(&axis, &filter, &walls).unwrap();
        assert_close(&label, effect.smoothing, number("smoothing"), 1e-6);
        // The prototype searches the highest acceleration to the closest mm/s²
        assert_eq!(effect.max_accel.is_some(), shaper != "none");
        if let Some(max_accel) = effect.max_accel {
            assert!((max_accel - number("max_accel")).abs() <= 1.0, "{label}: {max_accel}");
        }
        if let Some(peaks) = case["peaks"].as_array() {
            for (peak, expected) in peaks.iter().enumerate() {
                let alone = ringing(&axis, &filter, &walls, Some(peak)).unwrap();
                assert_close(&format!("{label}, peak {peak}"), alone.um, expected.as_f64().unwrap(), 1e-6);
            }
        }
        // Computed step by step, with every wall speed 1 mm/s apart: not the same speeds, so not the same value
        if let Some(step_by_step) = case["step_by_step"].as_f64() {
            assert_close(&label, worst.um, step_by_step, 0.015);
            println!(
                "{:<18} {:>10.2} {:>10.2} {:>9.1} {:>6} {:>12.2}",
                format!("{name} {shaper} {}", filter.freq),
                number("worst"),
                worst.um,
                worst.speed,
                worst.shift,
                step_by_step
            );
        }
    }
}

#[test]
fn the_ringing_is_written_with_the_digits_that_are_known() {
    let shown = |shaper: &str, freq: f64| ringing(&axis("y"), &filter(shaper, freq), &WALLS, None).unwrap().shown;
    assert_eq!(shown("none", 0.0), Some(390.0));
    assert_eq!(shown("zv", 41.0), Some(75.0));
    assert_eq!(shown("mzv", 36.2), Some(18.0));
    assert_eq!(shown("ei", 44.6), Some(22.0));
    // Under 10 µm, the value depends on the model more than on the printer
    assert_eq!(shown("3hump_ei", 66.0), None);

    // Waves of 2.2 mm show from 4.4 µm in normal light
    let none = ringing(&axis("y"), &filter("none", 0.0), &WALLS, None).unwrap();
    assert!(!none.hard_to_see && (none.visible_from - 2.0 * none.wavelength).abs() < 1e-12);
    let second_peak = ringing(&axis("y"), &filter("3hump_ei", 66.0), &WALLS, Some(1)).unwrap();
    assert!(second_peak.hard_to_see && second_peak.um < second_peak.visible_from);

    let still = Axis { resonances: Vec::new(), ..axis("y") };
    let nothing = ringing(&still, &filter("mzv", 36.2), &WALLS, None).unwrap();
    assert_eq!((nothing.um, nothing.shown, nothing.hard_to_see), (0.0, None, true));
}

#[test]
fn the_curve_of_a_ruler_is_the_ringing_of_each_value() {
    let (axis, filter) = (axis("y"), filter("mzv", 36.2));
    let accels: Vec<f64> = (0..242).map(|index| 1000.0 + 80.0 * f64::from(index)).collect();
    let curve = ringing_curve(&axis, &filter, &WALLS, None, Varied::Accel, &accels).unwrap();
    for (accel, value) in accels.iter().zip(&curve).step_by(40) {
        let alone = ringing(&axis, &filter, &Walls { accel: *accel, ..WALLS }, None).unwrap();
        assert_eq!(*value, alone.um);
    }
    // A worst case does not get better with a higher acceleration or a faster wall
    assert!(curve.windows(2).all(|pair| pair[1] >= 0.97 * pair[0]));
    let speeds: Vec<f64> = (5..300).map(f64::from).collect();
    let curve = ringing_curve(&axis, &filter, &WALLS, None, Varied::Speed, &speeds).unwrap();
    assert!(curve.windows(2).all(|pair| pair[1] >= 0.97 * pair[0]));

    let freqs = [30.0, 36.2, 45.0];
    let curve = ringing_curve(&axis, &filter, &WALLS, None, Varied::Freq, &freqs).unwrap();
    assert_eq!(curve[1], ringing(&axis, &filter, &WALLS, None).unwrap().um);
    assert!(curve[0] > curve[1] && curve[2] > curve[1]);
}

#[test]
fn impossible_settings_are_errors() {
    let (y, mzv) = (axis("y"), filter("mzv", 36.2));
    let code = |result: Result<_, Error>| result.map(|_: f64| ()).unwrap_err().code();
    let with = |walls: Walls| ringing(&y, &mzv, &walls, None).map(|ringing| ringing.um);
    for walls in [
        Walls { accel: 0.0, ..WALLS },
        Walls { accel: f64::NAN, ..WALLS },
        Walls { speed: -1.0, ..WALLS },
        Walls { speed: 0.0, square_corner_velocity: 0.0, ..WALLS },
        Walls { square_corner_velocity: f64::INFINITY, ..WALLS },
    ] {
        assert_eq!(code(with(walls)), "invalid_parameter", "{walls:?}");
    }
    for filter in [filter("unknown", 40.0), filter("mzv", 0.0), filter("mzv", f64::NAN)] {
        assert_eq!(code(ringing(&y, &filter, &WALLS, None).map(|ringing| ringing.um)), "invalid_parameter");
    }
    let mut broken = y.clone();
    broken.resonances[0].resonance.damping_ratio = 1.0;
    assert_eq!(code(ringing(&broken, &mzv, &WALLS, None).map(|ringing| ringing.um)), "invalid_parameter");
    // A wall slower than the corner is printed at the speed of the corner
    assert!(with(Walls { speed: 1.0, ..WALLS }).unwrap() > 0.0);
}

#[test]
fn close_ringings_are_not_ranked() {
    // Two shapers: both under 10 µm, or within a factor of two
    assert!(alike(3.0, 9.0, false) && alike(18.0, 22.0, false) && alike(9.0, 19.0, false));
    assert!(!alike(18.0, 75.0, false) && !alike(9.0, 21.0, false));
    // The same shaper: 10 µm
    assert!(alike(60.0, 57.0, true) && !alike(60.0, 49.0, true));
}

/// The result of an axis: the resonances of the reference, with a spectrum that has one peak at 36 Hz
fn result(shapers: Value, recommendations: Value) -> AxisResult {
    let psd: Vec<f64> = (0..200).map(|freq| 1.0 / (1.0 + ((f64::from(freq) - 36.0) / 3.0).powi(2))).collect();
    let mut result = reference()["axes"]["y"].clone();
    result["host"] = json!("klipper");
    result["freqs"] = json!({ "start": 0.0, "step": 1.0, "len": psd.len() });
    result["psd_sum"] = json!(psd);
    result["shapers"] = shapers;
    result["recommendations"] = recommendations;
    serde_json::from_value(result).unwrap()
}

fn tested_shapers() -> AxisResult {
    result(
        json!([
            { "name": "zv", "freq": 41.0, "vibrations": 0.08, "max_accel": 6500.0 },
            { "name": "mzv", "freq": 36.2, "vibrations": 0.01, "max_accel": 3800.0 },
            { "name": "ei", "freq": 44.6, "vibrations": 0.0, "max_accel": 3600.0 },
        ]),
        json!([{ "purpose": "best", "shaper": "mzv", "freq": 36.2 }]),
    )
}

#[test]
fn the_filters_are_listed_with_their_ringing() {
    let filters = list_filters(&tested_shapers(), &filter("ei", 44.6), &WALLS, None).unwrap();
    let rows: Vec<_> =
        filters.rows.iter().map(|row| (row.filter.shaper.as_str(), row.ringing.shown, row.tie, &row.notes)).collect();
    assert_eq!(rows[0], ("none", Some(390.0), false, &vec![]));
    assert_eq!(rows[1], ("zv", Some(75.0), false, &vec![]));
    assert_eq!(rows[2], ("mzv", Some(18.0), true, &vec![FilterNote::Advised]));
    assert_eq!(rows[3], ("ei", Some(22.0), true, &vec![FilterNote::Current]));
    // MZV and EI cannot be ranked: MZV keeps the details sharp at a higher acceleration
    assert_eq!(filters.sharpest_of_ties.as_deref(), Some("mzv"));

    // The shaper of the printer keeps its own frequency, where MZV is no longer as good as EI
    let filters = list_filters(&tested_shapers(), &filter("mzv", 60.0), &WALLS, None).unwrap();
    assert_eq!(filters.rows[2].filter.freq, 60.0);
    assert!(filters.rows[2].ringing.um > 50.0 && !filters.rows[2].tie);
    assert_eq!(filters.sharpest_of_ties, None);
}

#[test]
fn a_filter_has_the_same_ringing_in_the_list_and_as_an_advice() {
    let result = tested_shapers();
    let current = Filter { damping_ratio: Some(0.2), ..filter("zv", 41.0) };
    let advised = advise_filter(&result, &current).unwrap().filter;
    let filters = list_filters(&result, &current, &WALLS, None).unwrap();
    assert_eq!(filters.rows[1].filter, current);
    assert_eq!(filters.rows[2].filter, advised);
}

#[test]
fn a_filter_that_works_keeps_its_place() {
    let result = tested_shapers();
    let advice = |current: &Filter| advise_filter(&result, current).unwrap();
    let kept = advice(&Filter { damping_ratio: Some(0.06), ..filter("ei", 44.2) });
    assert!(!kept.changed && kept.current_fits);
    assert_eq!((kept.filter.shaper.as_str(), kept.filter.freq, kept.filter.damping_ratio), ("ei", 44.2, Some(0.06)));

    // Too far from the frequency of the test, too many vibrations, or no shaper: the choice of the host
    for current in [filter("ei", 50.0), filter("zv", 41.0), filter("none", 0.0)] {
        let advice = advice(&current);
        assert!(advice.changed, "{current:?}");
        assert_eq!((advice.filter.shaper.as_str(), advice.filter.freq), ("mzv", 36.2));
    }
    let none = advice(&filter("none", 0.0));
    assert_eq!((none.current_vibrations, none.current_fits), (1.0, false));
}

#[test]
fn the_vibrations_left_are_the_ones_of_the_hosts() {
    let result = tested_shapers();
    let left = |shaper: &str, freq: f64| vibrations_left(&result, &filter(shaper, freq)).unwrap();
    assert_eq!(left("none", 0.0), 1.0);
    assert!(left("mzv", 36.0) < 0.05 && left("mzv", 36.0) < left("zv", 36.0));
    assert!(left("mzv", 60.0) > 0.3);

    // At its own frequency, a shaper leaves nothing with the damping ratio that it was made for
    let response = shaper_response(&result.axis, &filter("zv", 40.0), &[1.0, 40.0, 200.0]).unwrap();
    assert!(response[0] > 0.99 && response[1] < 0.1 && response.iter().all(|part| (0.0..=1.0 + 1e-9).contains(part)));
}

fn motors() -> Motors {
    let metric: Vec<f64> = (0..100).map(|index| if (40..=44).contains(&index) { 10.0 } else { 2.0 }).collect();
    serde_json::from_value(json!({
        "speeds": { "start": 2.0, "step": 2.0, "len": 100 },
        "vibration_metric": metric,
        "quiet_speeds": [[20.0, 62.0], [101.0, 109.0], [120.0, 180.0]],
        "noisy_speeds": [86.0],
    }))
    .unwrap()
}

#[test]
fn a_noisy_speed_goes_to_the_closest_quiet_one() {
    let advice = |speed: f64| advise_speed(&motors(), speed);
    assert_eq!((advice(50.0).state, advice(50.0).speed), (SpeedState::Quiet, Some(50.0)));
    assert_eq!((advice(88.0).state, advice(88.0).speed), (SpeedState::Noisy, Some(60.0)));
    assert_eq!(advice(89.5).state, SpeedState::Between);
    // The zone from 101 to 109 mm/s has no round speed
    assert_eq!((advice(100.0).state, advice(100.0).speed), (SpeedState::Between, Some(120.0)));
    assert_eq!((advice(250.0).state, advice(250.0).speed), (SpeedState::NotMeasured, Some(180.0)));
    // A peak just outside of a quiet zone: the speeds next to it are not advised
    let close_peak = Motors { noisy_speeds: vec![118.0], ..motors() };
    assert_eq!(
        (advise_speed(&close_peak, 120.5).state, advise_speed(&close_peak, 120.5).speed),
        (SpeedState::Noisy, Some(130.0))
    );
    let no_zone = Motors { quiet_speeds: Vec::new(), ..motors() };
    assert_eq!(advise_speed(&no_zone, 88.0).speed, None);

    assert_eq!(noise_at(&motors(), 84.0), Some(100.0));
    assert_eq!(noise_at(&motors(), 50.0), Some(20.0));
    assert_eq!(noise_at(&motors(), 250.0), None);
}

#[test]
fn the_acceleration_goes_down_only_when_the_part_shows_it() {
    let axes = |shaper: &str, freq: f64| {
        let mut axis = reference()["axes"]["y"].clone();
        axis["host"] = json!("klipper");
        let pair = json!([axis, { "shaper": shaper, "freq": freq }]);
        json!([pair, pair])
    };
    let ask = |axes: Value, accel: f64, corner_errors: Value| {
        let mut question = json!({ "axes": axes, "walls": WALLS, "corner_errors": corner_errors });
        question["walls"]["accel"] = json!(accel);
        let advice = advise_accel(&serde_json::from_value(question).unwrap()).unwrap();
        (advice.accel, advice.reason, advice.guide)
    };
    // MZV at 36.2 Hz keeps the details sharp up to 3839 mm/s²
    assert_eq!(ask(axes("mzv", 36.2), 2000.0, json!(null)), (3800.0, AccelReason::SharpUpTo, 3800.0));
    assert_eq!(ask(axes("mzv", 36.2), 4000.0, json!(null)), (4000.0, AccelReason::Close, 3800.0));
    assert_eq!(ask(axes("mzv", 36.2), 5000.0, json!(null)), (5000.0, AccelReason::NeedsCornerErrors, 3800.0));
    let (seen, hidden) = (json!({ "before": 90.0, "after": 60.0 }), json!({ "before": 70.0, "after": 60.0 }));
    assert_eq!(ask(axes("mzv", 36.2), 5000.0, seen), (3800.0, AccelReason::RoundAbove, 3800.0));
    assert_eq!(ask(axes("mzv", 36.2), 5000.0, hidden.clone()), (5000.0, AccelReason::NotVisible, 3800.0));
    // From 12 000 to 6 500 mm/s², ZV rings 40 µm less: this shows, whatever the corners
    assert_eq!(ask(axes("zv", 41.0), 12000.0, hidden).1, AccelReason::RoundAbove);

    // MZV at 15 Hz rounds the details before the lowest advised acceleration: going up to it is not advised
    assert_eq!(ask(axes("mzv", 15.0), 500.0, json!(null)), (500.0, AccelReason::Close, 1000.0));

    assert_eq!(ask(axes("none", 0.0), 5000.0, json!(null)), (5000.0, AccelReason::NoLimit, 5000.0));
    let question = json!({ "axes": [axes("mzv", 36.2)[0]], "walls": WALLS });
    let advice = advise_accel(&serde_json::from_value(question).unwrap()).unwrap();
    assert_eq!((advice.accel, advice.reason), (5000.0, AccelReason::NotMeasured));
}

#[test]
fn two_settings_are_compared_with_what_can_be_seen() {
    let answer = compare_settings(
        &serde_json::from_value(json!({
            "ringing_x": { "before": 170.0, "after": 6.0, "same_shaper": false },
            "ringing_y": { "before": 60.0, "after": 57.0, "same_shaper": true },
            "corner_error": { "before": 80.0, "after": 95.0 },
            "print_time": { "before": 1000.0, "after": 1060.0 },
        }))
        .unwrap(),
    );
    assert_eq!(answer.ringing_x, Some(Word::Better));
    assert_eq!(answer.ringing_y, Some(Word::TooClose));
    assert_eq!(answer.corner_error, Some(Word::TooClose));
    assert_eq!(answer.print_time, Some(Word::Worse));
    assert_eq!(answer.noise, None);

    let answer = compare_settings(
        &serde_json::from_value(json!({
            "ringing_x": { "before": 4.0, "after": 8.0, "same_shaper": false },
            "corner_error": { "before": 80.0, "after": 101.0 },
            "noise": { "before": 40.0, "after": 34.0 },
            "print_time": { "before": 1000.0, "after": 1000.2 },
        }))
        .unwrap(),
    );
    assert_eq!(answer.ringing_x, Some(Word::Same), "both are under 10 µm");
    assert_eq!(answer.corner_error, Some(Word::Worse));
    assert_eq!(answer.noise, Some(Word::Better));
    assert_eq!(answer.print_time, Some(Word::Same));
}

#[test]
fn a_real_change_is_twice_the_variation_between_tests() {
    // Without three tests repeated, the variation is the smallest one: 1 point for the belts
    let change = compare_values(Quantity::BeltsScore, 80.0, 81.5, &[80.0, 80.4]);
    assert_eq!((change.word, change.variation), (Some(Word::Same), 1.0));
    assert_eq!(compare_values(Quantity::BeltsScore, 80.0, 83.0, &[]).word, Some(Word::Better));
    assert_eq!(compare_values(Quantity::MotorsSymmetry, 90.0, 80.0, &[]).word, Some(Word::Worse));
    // The three last tests are 2 points around their mean: 3 points more is not a change
    let change = compare_values(Quantity::BeltsScore, 80.0, 83.0, &[50.0, 78.0, 80.0, 82.0]);
    assert_eq!((change.word, change.variation), (Some(Word::Same), 2.0));
    // A peak that moves is neither better nor worse
    assert_eq!(compare_values(Quantity::PeakFreq, 36.0, 36.2, &[]).word, Some(Word::Same));
    assert_eq!(compare_values(Quantity::PeakFreq, 36.0, 37.0, &[]).word, None);

    let state =
        |peaks: usize, ringing: f64| serde_json::from_value(json!({ "peaks": peaks, "ringing": ringing })).unwrap();
    let compare = |before, after| {
        let change = compare_axes(before, after);
        (change.word, change.reason)
    };
    assert_eq!(compare(state(1, 18.0), state(2, 18.0)), (Word::Worse, AxisReason::NewPeak));
    assert_eq!(compare(state(2, 18.0), state(1, 40.0)), (Word::Better, AxisReason::FewerPeaks));
    assert_eq!(compare(state(1, 18.0), state(1, 22.0)), (Word::TooClose, AxisReason::TooClose));
    assert_eq!(compare(state(1, 18.0), state(1, 75.0)), (Word::Worse, AxisReason::MoreRinging));
    assert_eq!(compare(state(1, 75.0), state(1, 18.0)), (Word::Better, AxisReason::LessRinging));
}
