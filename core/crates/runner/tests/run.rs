//! A test from start to end, against the fake host of `common`: its refusals, what stops it, and in every case the
//! printer left as it was found.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::fs;
use std::thread;
use std::time::Duration;

use common::{Events, FakeHost, RESONANCES};
use serde_json::{Value, json};
use shaketune_runner::Failure;
use shaketune_runner::propose;
use shaketune_runner::run::{self, Request};
use shaketune_runner::session::Stop;

/// A sweep of a few seconds around the resonances of the fake machine
const SHORT_SWEEP: &str = r#"{"min_freq": 20, "max_freq": 80, "hz_per_sec": 5}"#;

fn test(kind: &str, more: &str) -> Value {
    let mut test = json!({ "kind": kind });
    test.as_object_mut().unwrap().extend(serde_json::from_str::<Value>(more).unwrap().as_object().unwrap().clone());
    test
}

fn request(host: &FakeHost, test: Value) -> Request {
    serde_json::from_value(json!({
        "socket": host.socket, "journal": host.folder.join("journal"), "recordings": host.folder.join("recordings"),
        "results": host.folder.join("results"), "test": test,
    }))
    .unwrap()
}

/// Run a test. `on_event` can act on the host or ask to stop when it sees an event
fn run_with(
    host: &FakeHost,
    test: Value,
    stop: &Stop,
    mut on_event: impl FnMut(&Value),
) -> (Result<(), Failure>, Events) {
    let events = Events::default();
    let kept = events.clone();
    let mut emit = |event: &shaketune_runner::events::Event| {
        let event = json!(event);
        on_event(&event);
        kept.0.lock().unwrap().push_back(event);
        Ok(())
    };
    (run::run(&request(host, test), stop, &mut emit), events)
}

fn run(host: &FakeHost, test: Value) -> (Result<(), Failure>, Events) {
    run_with(host, test, &Stop::default(), |_| ())
}

fn code(outcome: &Result<(), Failure>) -> &'static str {
    outcome.as_ref().map_or_else(|failure| failure.code.id(), |()| "done")
}

/// The settings that a test changes, as the fake host starts with them
fn settings(host: &FakeHost) -> Value {
    let state = host.state();
    json!({
        "absolute": state.is_absolute, "speed_factor": state.speed_factor, "offsets": state.offsets, "max_velocity": state.max_velocity,
        "max_accel": state.max_accel, "minimum_cruise_ratio": state.minimum_cruise_ratio, "shaper": state.shaper, "mesh": state.mesh,
        "axis_limits": state.axis_limits, "base": state.base, "skew": state.skew,
    })
}

fn result_of(events: &Events) -> Value {
    let path = events.named("result")[0]["path"].as_str().unwrap().to_string();
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// The printer is as before, the journal is gone, and no unfinished recording is left
fn assert_restored(host: &FakeHost, before: &Value, events: &Events) {
    assert_eq!(&settings(host), before);
    assert!(!host.folder.join("journal").exists());
    let steps = events.steps();
    assert!(steps.ends_with(&["restoring".to_string(), "restored".to_string()]), "{steps:?}");
    let recordings = fs::read_dir(host.folder.join("recordings")).map_or(0, Iterator::count);
    assert_eq!(recordings, 0, "the recording of a test that did not end is removed");
}

#[test]
fn the_sweep_of_the_config_finds_the_resonance_and_leaves_the_printer_as_it_was() {
    let host = FakeHost::start("sweep");
    let before = settings(&host);
    let (outcome, events) = run(&host, test("input_shaper", r#"{"axis": "x"}"#));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    assert_eq!(
        events.steps(),
        ["reading", "checking", "preparing", "measuring", "restoring", "restored", "analyzing", "done"]
    );
    assert_eq!(settings(&host), before);
    assert!(!host.folder.join("journal").exists());

    let hello = &events.named("hello")[0];
    assert_eq!(
        (&hello["host"], &hello["measurements"], &hello["test"]["place"]),
        (&json!("klipper"), &json!(1), &json!([150.0, 150.0, 20.0]))
    );
    assert!((hello["seconds"].as_f64().unwrap() - 137.4).abs() < 1.0, "{hello}");
    assert_eq!(events.named("measurement")[0]["name"], "axis_X");
    let frames = events.named("frame");
    assert!(frames.len() > 5, "{} frames", frames.len());
    assert_eq!(frames[0]["frame"]["subject"], json!({ "type": "axis", "value": "x" }));

    // The core reads the recording and finds the resonance of the machine
    let result = result_of(&events);
    let resonance = result["summary"]["main_resonance"].as_f64().unwrap();
    assert!((resonance - RESONANCES[0].0).abs() < 1.5, "{resonance} Hz");
    assert_eq!(
        (&result["truncated"], &result["quality"]["lost"], &result["context"]["host"]),
        (&json!(false), &json!(0), &json!("klipper"))
    );
    assert_eq!(result["context"]["test"]["max_freq"], 135.0);
    assert_eq!(result["context"]["sensor"]["name"], "adxl345");
    let history = fs::read_to_string(host.folder.join("results/history.jsonl")).unwrap();
    let entries: Vec<Value> = history.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    assert_eq!(entries.len(), 2);
    assert_eq!(
        (&entries[1]["movement"]["name"], &entries[1]["summary"]["main_resonance"]),
        (&json!("sweep"), &result["summary"]["main_resonance"])
    );

    // What was sent: the state is saved first, the macro of the config is never called, and everything is put back
    let state = host.state();
    let first: Vec<&str> = state.lines.iter().take(9).map(String::as_str).collect();
    assert_eq!(first[0], "SET_INPUT_SHAPER");
    assert!(first[1].starts_with("SAVE_GCODE_STATE NAME=SHAKETUNE_"), "{first:?}");
    assert_eq!(
        first[2..],
        [
            "G90",
            "M220 S100",
            "SET_GCODE_OFFSET X=0 Y=0 Z=0 MOVE=0",
            "SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO=0",
            "SET_INPUT_SHAPER SHAPER_FREQ_X=0 SHAPER_FREQ_Y=0",
            "BED_MESH_CLEAR",
            "M400"
        ]
    );
    let last: Vec<&str> = state.lines.iter().rev().take(4).rev().map(String::as_str).collect();
    assert!(last[0].starts_with("RESTORE_GCODE_STATE NAME=SHAKETUNE_"));
    assert_eq!(
        last[1..],
        [
            "SET_VELOCITY_LIMIT ACCEL=7000 MINIMUM_CRUISE_RATIO=0.5",
            "SET_INPUT_SHAPER SHAPER_TYPE_X=mzv SHAPER_FREQ_X=53.400 DAMPING_RATIO_X=0.073000 SHAPER_TYPE_Y=ei SHAPER_FREQ_Y=37.400 DAMPING_RATIO_Y=0.071000",
            "BED_MESH_PROFILE LOAD=default",
        ]
    );
    assert_eq!(state.stalls, 0);
    assert!(state.moves_received > 18_000);
}

#[test]
fn every_test_gives_the_result_of_the_machine() {
    let host = FakeHost::start("tests");
    let before = settings(&host);

    let (outcome, events) = run(&host, test("input_shaper", &format!(r#"{{"axis": "y", {}"#, &SHORT_SWEEP[1..])));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    let resonance = result_of(&events)["summary"]["main_resonance"].as_f64().unwrap();
    assert!((resonance - RESONANCES[1].0).abs() < 2.0, "{resonance} Hz");

    let (outcome, events) = run(&host, test("belts", SHORT_SWEEP));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    let result = result_of(&events);
    assert_eq!(
        events.named("measurement").iter().map(|event| event["name"].as_str().unwrap().to_string()).collect::<Vec<_>>(),
        ["belt_A", "belt_B"]
    );
    // Both diagonals of the fake machine shake the same two resonances
    assert!(result["summary"]["belts_score"].as_f64().unwrap() > 80.0, "{}", result["summary"]);

    let (outcome, events) = run(&host, test("axes_map", "{}"));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    let result = result_of(&events);
    assert_eq!(result["data"]["axes_map"], "x, y, z");
    assert!((result["summary"]["gravity"].as_f64().unwrap() - 9806.65).abs() < 50.0);

    let (outcome, events) = run(&host, test("static_frequency", r#"{"axis": "b", "frequency": 45.5, "seconds": 3}"#));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    assert_eq!(result_of(&events)["data"]["subject"], json!({ "type": "belt", "value": "b" }));

    let sent = host.state().lines.len();
    let (outcome, events) =
        run(&host, test("vibrations_profile", r#"{"min_speed": 20, "max_speed": 140, "speed_increment": 20}"#));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    let result = result_of(&events);
    assert_eq!(events.named("measurement").len(), 14);
    assert_eq!(result["data"]["only_steady_speeds"], true);
    assert!(result["summary"]["motors_symmetry"].as_f64().unwrap() > 50.0, "{}", result["summary"]);
    // The input shaper stays as it is for this test
    assert!(!host.state().lines[sent..].iter().any(|line| line.starts_with("SET_INPUT_SHAPER")));

    assert_eq!(settings(&host), before);
    assert_eq!(fs::read_dir(host.folder.join("recordings")).unwrap().count(), 5);
    assert_eq!(fs::read_to_string(host.folder.join("results/history.jsonl")).unwrap().lines().count(), 10);
}

#[test]
fn a_printer_that_cannot_start_now_is_refused_before_anything_is_sent() {
    type Change = fn(&mut common::State);
    let sweep = || test("input_shaper", r#"{"axis": "x"}"#);
    let cases: Vec<(&str, Change, Value)> = vec![
        ("host_not_ready", |state| state.host_state = "startup", sweep()),
        ("host_not_ready", |state| state.host_state = "shutdown", sweep()),
        ("printing", |state| state.print_state = "printing", sweep()),
        ("printing", |state| state.print_state = "paused", sweep()),
        ("not_homed", |state| state.homed_axes = "xy", sweep()),
        ("not_homed", |state| state.homed_axes = "", sweep()),
        ("host_too_old", |state| state.has_cruise_ratio = false, sweep()),
        ("unnamed_bed_mesh", |state| state.mesh = Some(String::new()), sweep()),
        ("unnamed_bed_mesh", |state| state.mesh = Some("not saved".to_string()), sweep()),
        ("unsupported_kinematics", |state| state.kinematics = "delta", sweep()),
        ("kinematics_without_belts", |state| state.kinematics = "cartesian", test("belts", "{}")),
        ("accelerometer_unknown", |state| drop(state.settings.remove("adxl345")), sweep()),
        ("no_accelerometer", |state| state.settings.retain(|name, _| name == "input_shaper"), sweep()),
        (
            "accelerometer_ambiguous",
            |state| {
                state.settings.remove("resonance_tester");
                state.settings.insert("lis2dw bed".to_string(), json!({}));
            },
            sweep(),
        ),
        ("accelerometer_without_stream", |_| (), test("input_shaper", r#"{"axis": "x", "accelerometer": "beacon"}"#)),
        (
            "accelerometer_without_stream",
            |state| drop(state.settings.insert("lis2dw".to_string(), json!({}))),
            test("input_shaper", r#"{"axis": "x", "accelerometer": "lis2dw"}"#),
        ),
        ("invalid_parameter", |_| (), test("input_shaper", r#"{"axis": "x", "max_freq": -5}"#)),
        ("invalid_parameter", |_| (), test("input_shaper", r#"{"axis": "x", "hz_per_sec": 0}"#)),
        ("invalid_parameter", |_| (), test("input_shaper", r#"{"axis": "x", "accel_per_hz": 1e300}"#)),
        ("invalid_parameter", |_| (), test("input_shaper", r#"{"axis": "x", "min_freq": "5"}"#)),
        ("invalid_parameter", |_| (), test("input_shaper", r#"{"axis": "x", "home_first": true}"#)),
        ("invalid_parameter", |_| (), test("input_shaper", r#"{"axis": "z"}"#)),
        ("invalid_parameter", |_| (), test("input_shaper", r#"{"axis": "x", "accelerometer": "adxl345\nG28"}"#)),
        ("invalid_parameter", |_| (), test("bed_leveling", "{}")),
        ("invalid_parameter", |_| (), test("vibrations_profile", r#"{"max_speed": 250, "size": 50}"#)),
        ("invalid_parameter", |_| (), test("vibrations_profile", r#"{"max_speed": 1000}"#)),
        ("invalid_parameter", |_| (), test("static_frequency", r#"{"seconds": 1e9}"#)),
        ("outside_machine", |_| (), test("input_shaper", r#"{"axis": "x", "place": [150, 150, 400]}"#)),
        ("outside_machine", |_| (), test("input_shaper", r#"{"axis": "x", "place": [-20, 150, 20]}"#)),
        ("outside_machine", |_| (), test("input_shaper", r#"{"axis": "x", "place": [290, 150, 20]}"#)),
        ("outside_machine", |_| (), test("axes_map", r#"{"place": [280, 150, 20]}"#)),
        ("outside_machine", |_| (), test("axes_map", r#"{"place": [150, 150, 230]}"#)),
        // The bed is at Z=0, whatever lower the axis can go: a test stays above it
        ("outside_machine", |_| (), test("input_shaper", r#"{"axis": "x", "place": [150, 150, -3.5]}"#)),
        ("outside_machine", |_| (), test("input_shaper", r#"{"axis": "x", "place": [150, 150, 0]}"#)),
        ("outside_machine", |_| (), test("vibrations_profile", r#"{"place": [150, 150, 4.9], "max_speed": 100}"#)),
        ("outside_machine", |_| (), test("vibrations_profile", r#"{"place": [30, 150, 20], "max_speed": 100}"#)),
        // The machine is slower than the test: its limits of speed are never raised
        ("speed_above_limit", |state| state.max_velocity = 100.0, sweep()),
        // The Z limits are never raised either, and the host would slow the belts of a CoreXZ printer down without a word
        (
            "z_speed_above_limit",
            |state| state.kinematics = "corexz",
            test("belts", r#"{"accel_per_hz": 3, "sweeping_accel": 400}"#),
        ),
        (
            "z_accel_above_limit",
            |state| state.kinematics = "corexz",
            test("belts", r#"{"accel_per_hz": 60, "sweeping_accel": 10}"#),
        ),
        // A bed too small for the moves of the test, and one that does not start at zero
        (
            "outside_machine",
            |state| (state.axis_maximum, state.position) = ([30.0, 30.0, 30.0], [15.0, 15.0, 15.0]),
            sweep(),
        ),
        ("unreadable_setting", |state| state.position = [f64::NAN, 280.0, 80.0], sweep()),
        ("unreadable_setting", |state| state.position = [20.0, 280.0, -1e300 * 1e10], sweep()),
        (
            "invalid_parameter",
            |state| state.axis_maximum = [300.0, 300.0, 25.0],
            test("axes_map", r#"{"place": [150, 150, 5]}"#),
        ),
    ];
    for (index, (expected, change, test)) in cases.into_iter().enumerate() {
        let host = FakeHost::start(&format!("refusal-{index}"));
        change(&mut host.state());
        let before = settings(&host);
        let (outcome, events) = run(&host, test.clone());
        assert_eq!(code(&outcome), expected, "case {index}: {test} gives {outcome:?}");
        assert_eq!(host.state().lines, Vec::<String>::new(), "case {index}: nothing is sent");
        assert_eq!(settings(&host), before);
        assert!(!host.folder.join("journal").exists() && !host.folder.join("recordings").exists());
        assert!(!events.steps().contains(&"preparing".to_string()));
    }
}

#[test]
fn a_host_that_is_busy_or_not_restored_or_missing_is_refused() {
    let host = FakeHost::start("busy");
    // Another client runs a command that lasts: ours would start after it
    thread::scope(|scope| {
        scope.spawn(|| host.send_script("G4 P30000\nM400"));
        thread::sleep(Duration::from_millis(100));
        let (outcome, _) = run(&host, test("axes_map", "{}"));
        assert_eq!(code(&outcome), "host_busy");
        assert_eq!(host.state().lines, ["G4 P30000", "M400"]);
    });

    fs::write(host.folder.join("journal"), "RESTORE_GCODE_STATE NAME=SHAKETUNE_1\n").unwrap();
    let (outcome, _) = run(&host, test("axes_map", "{}"));
    assert_eq!(code(&outcome), "not_restored");
    assert!(host.folder.join("journal").exists());

    let mut request = request(&host, test("axes_map", "{}"));
    request.journal = host.folder.join("other journal");
    request.socket = host.folder.join("no socket");
    let outcome = run::run(&request, &Stop::default(), &mut |_| Ok(()));
    assert_eq!(code(&outcome), "host_unreachable");
}

#[test]
fn a_stop_ends_the_moves_in_a_few_seconds_and_restores_the_printer() {
    let host = FakeHost::start("stop");
    let before = settings(&host);
    let stop = Stop::default();
    let mut frames = 0;
    let (outcome, events) = run_with(&host, test("input_shaper", r#"{"axis": "x"}"#), &stop, |event| {
        frames += usize::from(event["event"] == "frame");
        if frames == 3 {
            stop.request();
        }
    });
    assert_eq!(code(&outcome), "stopped");
    assert_restored(&host, &before, &events);
    let state = host.state();
    // The toolhead rests where a line of the sweep ends, and nothing was planned after the pieces already sent
    let last = state.phases.last().unwrap();
    assert!((last.start_speed + last.accel * last.seconds).abs() < 1e-6);
    assert!((state.position[0] - 150.0).abs() < 25.0 && state.position[1] == 150.0, "{:?}", state.position);
    let stop_seconds = events.named("hello")[0]["stop_seconds"].as_f64().unwrap();
    assert!(state.moves_received < 2500 && stop_seconds <= 4.0);
}

#[test]
fn a_command_that_moves_nothing_does_not_stop_a_test_but_one_that_moves_does() {
    let host = FakeHost::start("foreign");
    let before = settings(&host);
    let after_some_moves = |script: &'static str| {
        while host.state().moves_received < 300 {
            thread::sleep(Duration::from_millis(5));
        }
        host.send_script(script);
    };

    let sweep = test("input_shaper", &format!(r#"{{"axis": "x", {}"#, &SHORT_SWEEP[1..]));
    thread::scope(|scope| {
        scope.spawn(|| after_some_moves("SET_PIN PIN=light VALUE=0"));
        let (outcome, _) = run(&host, sweep.clone());
        assert_eq!(code(&outcome), "done", "{outcome:?}");
        assert!(host.state().lines.contains(&"SET_PIN PIN=light VALUE=0".to_string()));
    });

    fs::remove_dir_all(host.folder.join("recordings")).unwrap();
    for (script, codes) in [
        // The relative mode is left on, as a careless macro does
        ("G91\nG1 Y20 F1200", &["foreign_command", "moves_differ"][..]),
        // The moves that the planner then makes are not the commanded ones: they can be seen before the setting
        ("SET_VELOCITY_LIMIT VELOCITY=50", &["foreign_command", "moves_differ"]),
        ("M220 S50", &["foreign_command", "moves_differ"]),
        ("SET_GCODE_OFFSET Z=1", &["foreign_command", "moves_differ"]),
        ("SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO=0.5", &["foreign_command"]),
    ] {
        host.state().moves_received = 0;
        thread::scope(|scope| {
            scope.spawn(|| after_some_moves(script));
            let (outcome, events) = run(&host, sweep.clone());
            assert!(codes.contains(&code(&outcome)), "{script}: {outcome:?}");
            // What the other client changed on purpose stays out of what the test restores
            let mut expected = before.clone();
            if script.contains("VELOCITY=50") {
                expected["max_velocity"] = json!(50.0);
                host.state().max_velocity = 300.0;
            }
            let mut left = settings(&host);
            left["max_velocity"] = expected["max_velocity"].clone();
            assert_eq!(left, expected, "{script}");
            assert!(events.steps().ends_with(&["restoring".to_string(), "restored".to_string()]));
            assert!(!host.folder.join("journal").exists());
        });
        host.send_script("G90\nG1 X150 Y150 F6000\nM400\nG91");
    }
}

#[test]
fn a_print_that_starts_during_a_test_is_stopped_before_its_first_line() {
    let host = FakeHost::start("print");
    let before = settings(&host);
    thread::scope(|scope| {
        scope.spawn(|| {
            while host.state().moves_received < 300 {
                thread::sleep(Duration::from_millis(5));
            }
            host.start_print(&["SET_PIN PIN=print VALUE=1", "SET_PIN PIN=print VALUE=2"]);
        });
        let (outcome, events) = run(&host, test("input_shaper", r#"{"axis": "x"}"#));
        assert_eq!(code(&outcome), "print_started");
        assert_restored(&host, &before, &events);
    });
    // The print ran nothing on a printer that was prepared for a test, and runs nothing after it
    thread::sleep(Duration::from_millis(100));
    let state = host.state();
    assert!(!state.lines.iter().any(|line| line.starts_with("SET_PIN")), "{:?}", &state.lines[state.lines.len() - 8..]);
    assert_eq!(state.lines.last().unwrap(), "SDCARD_RESET_FILE");
    assert_eq!(state.print_state, "standby");
    drop(state);
    drop(host);

    // A print that starts while the streams are asked for, on a host that is slow to answer: the host tells it once
    let host = FakeHost::start("print-before");
    host.state().faults.slow_answers = 0.1;
    let (checked, is_checked) = std::sync::mpsc::channel();
    let host = &host;
    thread::scope(|scope| {
        scope.spawn(move || {
            is_checked.recv().unwrap();
            thread::sleep(Duration::from_millis(370));
            host.start_print(&[]);
        });
        let (outcome, events) = run_with(host, test("axes_map", "{}"), &Stop::default(), |event| {
            if event["event"] == "hello" {
                checked.send(()).unwrap();
            }
        });
        assert_eq!(code(&outcome), "print_started", "{:?}", events.steps());
    });
}

#[test]
fn a_print_that_holds_the_host_with_its_first_line_is_stopped() {
    let host = FakeHost::start("print-held");
    let before = settings(&host);
    thread::scope(|scope| {
        let (outcome, events) = run_with(&host, test("axes_map", "{}"), &Stop::default(), |event| {
            if event["step"] == "measuring" {
                // No line of the test waits: the print runs its first one, which heats the bed
                host.state().faults.held_script = Some("M190");
                host.start_print(&["M190 S0", "SET_PIN PIN=print VALUE=1"]);
                while !host.state().waiting.iter().any(|script| script.starts_with("M190")) {
                    thread::sleep(Duration::from_millis(1));
                }
            }
            if event["step"] == "restoring" {
                let host = &host;
                scope.spawn(move || {
                    thread::sleep(Duration::from_millis(100));
                    host.state().faults.held_script = None;
                });
            }
        });
        assert_eq!(code(&outcome), "print_started");
        assert_restored(&host, &before, &events);
    });
    let state = host.state();
    assert!(!state.lines.iter().any(|line| line.starts_with("SET_PIN")));
    assert_eq!((state.lines.last().unwrap().as_str(), state.print_state), ("SDCARD_RESET_FILE", "standby"));
}

#[test]
fn the_place_is_proven_by_the_host_before_the_first_move() {
    let sweep = || test("input_shaper", r#"{"axis": "x"}"#);
    // A `G92` left in the host: the G-code position is 15 mm above the toolhead, and so would be every line
    let host = FakeHost::start("g92");
    host.send_script("G92 Z95");
    let before = settings(&host);
    let (outcome, events) = run(&host, sweep());
    let failure = outcome.unwrap_err();
    assert_eq!((failure.code.id(), &failure.values["what"]), ("preparation_failed", &json!("position")), "{failure}");
    assert_eq!(host.state().moves_received, 0);
    assert_restored(&host, &before, &events);
    drop(host);

    // Another client lowers the toolhead once the moves are computed: the travel would cross the bed at Z=1
    let host = FakeHost::start("moved");
    let before = settings(&host);
    let (outcome, events) = run_with(&host, sweep(), &Stop::default(), |event| {
        if event["event"] == "hello" {
            host.send_script("G1 Z-79 F6000\nM400");
        }
    });
    let failure = outcome.unwrap_err();
    assert_eq!((failure.code.id(), &failure.values["what"]), ("preparation_failed", &json!("position")), "{failure}");
    assert_restored(&host, &before, &events);
    let state = host.state();
    assert_eq!((state.moves_received, state.position), (1, [20.0, 280.0, 1.0]));
    drop(state);
    drop(host);

    // A `G92` once the toolhead travels: the measurement would be made 1 mm beside its place
    let host = FakeHost::start("g92-later");
    let before = settings(&host);
    let (outcome, events) = run_with(&host, sweep(), &Stop::default(), |event| {
        if event["step"] == "measuring" {
            host.send_script("G92 X21");
        }
    });
    let failure = outcome.unwrap_err();
    assert_eq!(
        (failure.code.id(), &failure.values["what"]),
        ("foreign_command", &json!("gcode_position")),
        "{failure}"
    );
    assert!(events.named("measurement").is_empty());
    assert_restored(&host, &before, &events);
}

#[test]
fn a_test_starts_after_a_resonance_test_of_the_host() {
    // The host moved the toolhead 20 mm away without a word to its G-code
    let host = FakeHost::start("stale");
    host.state().stale = Some([20.0, 260.0, 80.0]);
    let before = settings(&host);
    let (outcome, _) = run(&host, test("axes_map", "{}"));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    assert_eq!(settings(&host), before);
    drop(host);

    // With a `G92` too, a line that stays in place cannot be written: nothing moves
    let host = FakeHost::start("stale-g92");
    host.state().stale = Some([20.0, 260.0, 80.0]);
    host.send_script("G92 Z95");
    let (outcome, _) = run(&host, test("axes_map", "{}"));
    let failure = outcome.unwrap_err();
    assert_eq!((failure.code.id(), &failure.values["what"]), ("preparation_failed", &json!("position")), "{failure}");
    let state = host.state();
    assert_eq!((state.moves_received, state.position), (0, [20.0, 280.0, 80.0]));
}

#[test]
fn a_command_that_holds_the_host_during_the_moves_is_told_as_such() {
    let host = FakeHost::start("held-moves");
    let before = settings(&host);
    thread::scope(|scope| {
        let (outcome, events) = run_with(&host, test("input_shaper", r#"{"axis": "x"}"#), &Stop::default(), |event| {
            let host = &host;
            if event["event"] == "measurement" {
                scope.spawn(move || {
                    while host.state().moves_received < 300 {
                        thread::sleep(Duration::from_millis(5));
                    }
                    host.state().faults.held_script = Some("G1 ");
                });
            }
            if event["step"] == "restoring" {
                host.state().faults.held_script = None;
            }
        });
        // The toolhead stopped for want of moves: this is the effect, and not what the user must be told
        assert_eq!(code(&outcome), "late_answer", "{outcome:?}");
        assert_restored(&host, &before, &events);
    });
}

#[test]
fn a_test_removes_the_unfinished_recording_of_one_that_was_killed() {
    let host = FakeHost::start("unfinished");
    let recordings = host.folder.join("recordings");
    fs::create_dir_all(&recordings).unwrap();
    for name in ["axes_map_20260101_120000.partial", "axes_map_20260101_110000.stdata"] {
        fs::write(recordings.join(name), "").unwrap();
    }
    let (outcome, events) = run_with(&host, test("axes_map", "{}"), &Stop::default(), |event| {
        // A file only has the name of a recording once it is complete
        if event["event"] == "measurement" {
            let names = fs::read_dir(&recordings).unwrap().map(|entry| entry.unwrap().path());
            assert_eq!(names.filter(|path| path.extension().unwrap() == "stdata").count(), 1);
        }
    });
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    let mut names: Vec<_> = fs::read_dir(&recordings).unwrap().map(|entry| entry.unwrap().path()).collect();
    names.sort();
    let recorded = std::path::PathBuf::from(events.named("recording")[0]["path"].as_str().unwrap());
    assert_eq!(names, [recordings.join("axes_map_20260101_110000.stdata"), recorded]);
}

#[test]
fn a_test_of_an_axis_removes_no_recording_of_the_other_one() {
    let host = FakeHost::start("kept-axis");
    let recordings = host.folder.join("recordings");
    fs::create_dir_all(&recordings).unwrap();
    let of_x = |hour: u32| format!("static_frequency_x_20260101_{hour}0000.stdata");
    let of_y = "static_frequency_y_20250101_100000.stdata";
    for name in [&of_x(10), &of_x(11), &of_x(12), of_y] {
        fs::write(recordings.join(name), "").unwrap();
    }
    let (outcome, _) = run(&host, test("static_frequency", r#"{"axis": "x", "seconds": 2}"#));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    let names = fs::read_dir(&recordings).unwrap().map(|entry| entry.unwrap().file_name().into_string().unwrap());
    let names: Vec<String> = names.collect();
    assert!(names.len() == 4 && names.contains(&of_y.to_string()) && !names.contains(&of_x(10)), "{names:?}");
    let history = fs::read_to_string(host.folder.join("results/history.jsonl")).unwrap();
    let entry: Value = serde_json::from_str(history.lines().next().unwrap()).unwrap();
    assert_eq!((&entry["test"], &entry["axis"]), (&json!("static_frequency"), &json!("x")));
}

#[test]
fn a_test_keeps_its_three_newest_recordings_and_touches_no_other_file() {
    let host = FakeHost::start("kept");
    let recordings = host.folder.join("recordings");
    fs::create_dir_all(&recordings).unwrap();
    let old = ["axes_map_20260101_100000.stdata", "axes_map_20260101_110000.stdata"];
    let kept = [
        "axes_map_20260101_120000.stdata",
        "axes_map_20260101_130000.stdata",
        // Another test, names of version 7, and files that are no recording
        "belts_20260101_100000.stdata",
        "axesmap_20260101_100000.stdata",
        "axes_map_20260101_100000_mine.stdata",
        "axes_map_20260101_100000.json",
        "axes_map_2026_0101100000.stdata",
        "notes.txt",
    ];
    for name in old.iter().chain(&kept) {
        fs::write(recordings.join(name), "").unwrap();
    }
    let (outcome, events) = run(&host, test("axes_map", "{}"));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    let mut names: Vec<_> = fs::read_dir(&recordings).unwrap().map(|entry| entry.unwrap().path()).collect();
    names.sort();
    let recorded = std::path::PathBuf::from(events.named("recording")[0]["path"].as_str().unwrap());
    let mut expected: Vec<_> = kept.iter().map(|name| recordings.join(name)).chain([recorded]).collect();
    expected.sort();
    assert_eq!(names, expected);
}

#[test]
fn a_long_command_before_the_preparation_cannot_leave_the_printer_prepared() {
    let host = FakeHost::start("held");
    let before = settings(&host);
    host.state().faults.held_script = Some("SAVE_GCODE_STATE");
    thread::scope(|scope| {
        scope.spawn(|| {
            // The way back waits in the host behind the preparation before the long command ends
            let deadline = std::time::Instant::now() + Duration::from_secs(40);
            let is_queued =
                |host: &FakeHost| host.state().waiting.iter().any(|script| script.starts_with("BED_MESH_PROFILE"));
            while !is_queued(&host) && std::time::Instant::now() < deadline {
                thread::sleep(Duration::from_millis(5));
            }
            let waiting = host.state().waiting.clone();
            host.state().faults.held_script = None;
            assert!(waiting[0].starts_with("SAVE_GCODE_STATE") && waiting[1] == "M400", "{waiting:?}");
            assert!(waiting[2].starts_with("RESTORE_GCODE_STATE") && waiting.len() == 6, "{waiting:?}");
        });
        let (outcome, events) = run(&host, test("input_shaper", r#"{"axis": "x"}"#));
        assert_eq!(code(&outcome), "late_answer", "{outcome:?}");
        assert_restored(&host, &before, &events);
        assert_eq!(host.state().moves_received, 0);
    });
}

#[test]
fn a_skew_correction_is_cleared_for_a_test_and_loaded_again() {
    let with_skew = |name: &str| {
        let host = FakeHost::start(name);
        let mut state = host.state();
        state.settings.insert("skew_correction".to_string(), json!({}));
        let profile = json!({ "xy_skew": 0.005_7, "xz_skew": 0.0, "yz_skew": 0.0 });
        state.settings.insert("skew_correction calibrated".to_string(), profile);
        drop(state);
        host
    };
    let host = with_skew("skew");
    host.send_script("SKEW_PROFILE LOAD=calibrated");
    let before = settings(&host);
    let (outcome, _) = run(&host, test("belts", SHORT_SWEEP));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    assert_eq!(settings(&host), before);
    let state = host.state();
    assert!(state.lines.contains(&"SET_SKEW CLEAR=1".to_string()));
    assert!(state.lines.contains(&"SKEW_PROFILE LOAD=calibrated".to_string()));
    drop(state);
    drop(host);

    // A skew that no profile can load again
    let host = with_skew("unnamed-skew");
    host.send_script("SET_SKEW XY=141.8,141.0,100.0");
    let before = settings(&host);
    let (outcome, events) = run(&host, test("belts", SHORT_SWEEP));
    assert_eq!(code(&outcome), "unnamed_skew", "{outcome:?}");
    assert_eq!(settings(&host), before);
    assert!(!host.folder.join("journal").exists() && !events.steps().contains(&"preparing".to_string()));
    drop(host);

    // No skew at all: nothing to clear
    let host = with_skew("no-skew");
    let (outcome, _) = run(&host, test("axes_map", "{}"));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    assert!(!host.state().lines.iter().any(|line| line.starts_with("SET_SKEW") || line.starts_with("SKEW_PROFILE")));
}

#[test]
fn a_host_that_is_loaded_and_keeps_up_is_not_stopped() {
    let host = FakeHost::start("load");
    host.state().load = 0.8;
    let (outcome, _) = run(&host, test("input_shaper", &format!(r#"{{"axis": "y", {}"#, &SHORT_SWEEP[1..])));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
}

#[test]
fn what_goes_wrong_in_the_host_stops_the_test_and_restores_the_printer() {
    type Fault = fn(&mut common::State);
    let cases: [(&[&str], Fault); 6] = [
        // The host refuses a piece: a script ends at its first error
        (&["host_error"], |state| state.faults.refused_script = Some(400)),
        // A piece waits too long in the host: the planner stopped the toolhead, then went on
        (&["host_overloaded", "moves_differ"], |state| state.faults.late_script = Some((400, 0.3))),
        (&["host_overloaded"], |state| state.load = 0.99),
        (&["no_samples"], |state| state.faults.samples_stop_after = Some(60)),
        // The connection is lost: another one puts the settings back
        (&["disconnected"], |state| state.faults.closed_after = Some(400)),
        (&["host_not_ready", "disconnected"], |state| state.faults.closed_after = Some(100_000)),
    ];
    for (index, (codes, fault)) in cases.into_iter().enumerate() {
        let host = FakeHost::start(&format!("fault-{index}"));
        let before = settings(&host);
        fault(&mut host.state());
        let shutdown = index == 5;
        thread::scope(|scope| {
            if shutdown {
                scope.spawn(|| {
                    while host.state().moves_received < 300 {
                        thread::sleep(Duration::from_millis(5));
                    }
                    host.state().host_state = "shutdown";
                });
            }
            let (outcome, events) = run(&host, test("input_shaper", r#"{"axis": "x"}"#));
            assert!(codes.contains(&code(&outcome)), "case {index}: {outcome:?}");
            host.state().load = 0.4;
            assert_restored(&host, &before, &events);
        });
    }
}

#[test]
fn slow_answers_and_the_limits_of_each_axis_of_kalico_do_not_disturb_a_test() {
    let host = FakeHost::start("kalico");
    {
        let mut state = host.state();
        state.faults.slow_answers = 0.004;
        state.app = Some("Kalico");
        state.kinematics = "limited_corexy";
    }
    let before = settings(&host);
    let (outcome, events) = run(&host, test("belts", SHORT_SWEEP));
    assert_eq!(code(&outcome), "done", "{outcome:?}");
    assert_eq!(events.named("hello")[0]["host"], "kalico");
    assert_eq!(settings(&host), before);
    let state = host.state();
    assert!(
        state.lines.contains(
            &"SET_KINEMATICS_LIMIT X_ACCEL=14000 Y_ACCEL=14000 X_VELOCITY=600 Y_VELOCITY=600 SCALE=0".to_string()
        ),
        "{:?}",
        &state.lines[..12]
    );
    assert_eq!(state.lines.last().unwrap(), "BED_MESH_PROFILE LOAD=default");
    assert!(
        state.lines.contains(
            &"SET_KINEMATICS_LIMIT X_ACCEL=5000 Y_ACCEL=3000 SCALE=1 X_VELOCITY=300 Y_VELOCITY=200".to_string()
        )
    );
}

#[test]
fn the_journal_of_a_test_that_died_is_played_once() {
    let host = FakeHost::start("journal");
    let before = settings(&host);
    let journal = host.folder.join("journal");
    let restore = |journal: &std::path::Path| {
        let events = Events::default();
        let kept = events.clone();
        let outcome = run::restore(&host.socket, journal, &mut |event| {
            kept.0.lock().unwrap().push_back(json!(event));
            Ok(())
        });
        (outcome, events.steps())
    };
    assert_eq!(restore(&journal), (Ok(()), vec!["nothing_to_restore".to_string()]));
    // An empty journal holds nothing to play, and does not keep the next test from starting
    fs::write(&journal, "").unwrap();
    assert_eq!(restore(&journal), (Ok(()), vec!["nothing_to_restore".to_string()]));
    assert!(!journal.exists());

    // What a test leaves when the program is killed in the middle of its moves
    host.send_script("SAVE_GCODE_STATE NAME=SHAKETUNE_7\nG90\nM220 S100\nSET_GCODE_OFFSET X=0 Y=0 Z=0 MOVE=0\nSET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO=0\nSET_INPUT_SHAPER SHAPER_FREQ_X=0 SHAPER_FREQ_Y=0\nBED_MESH_CLEAR\nM204.1 S8100");
    let lines = "RESTORE_GCODE_STATE NAME=SHAKETUNE_7\nSET_VELOCITY_LIMIT ACCEL=7000 MINIMUM_CRUISE_RATIO=0.5\nSET_INPUT_SHAPER SHAPER_TYPE_X=mzv SHAPER_FREQ_X=53.400 DAMPING_RATIO_X=0.073000 SHAPER_TYPE_Y=ei SHAPER_FREQ_Y=37.400 DAMPING_RATIO_Y=0.071000\nBED_MESH_PROFILE LOAD=default\n";
    fs::write(&journal, lines).unwrap();
    assert_ne!(settings(&host), before);

    // Not during a print: the journal waits
    host.state().print_state = "printing";
    assert_eq!(restore(&journal).0.unwrap_err().code.id(), "printing");
    assert!(journal.exists());
    host.state().print_state = "standby";
    assert_eq!(restore(&journal), (Ok(()), vec!["restored".to_string()]));
    assert_eq!(settings(&host), before);
    assert!(!journal.exists());

    // A host that restarted does not know the saved state: it is back to its config, and nothing is sent to it
    fs::write(&journal, lines.replace("SHAKETUNE_7", "SHAKETUNE_8")).unwrap();
    let sent = host.state().lines.len();
    assert_eq!(restore(&journal), (Ok(()), vec!["nothing_to_restore".to_string()]));
    assert_eq!(host.state().lines[sent..], ["M400", "RESTORE_GCODE_STATE NAME=SHAKETUNE_8"]);
    assert!(!journal.exists());

    // A line that the host refuses does not keep the next ones from running
    fs::write(&journal, lines.replace("LOAD=default", "LOAD=deleted") + "SET_VELOCITY_LIMIT ACCEL=6000\n").unwrap();
    let failure = restore(&journal).0.unwrap_err();
    assert_eq!(
        (failure.code.id(), failure.values["refused"][0]["line"].as_str()),
        ("restore_failed", Some("BED_MESH_PROFILE LOAD=deleted"))
    );
    assert_eq!(host.state().max_accel, 6000.0);
    assert!(!journal.exists());
}

#[test]
fn every_test_is_proposed_with_its_values_and_their_reasons() {
    let proposals = |host: &FakeHost| {
        let events = Events::default();
        let kept = events.clone();
        propose::propose(&host.socket, &mut |event| {
            kept.0.lock().unwrap().push_back(json!(event));
            Ok(())
        })
        .unwrap();
        events.all()
    };
    let host = FakeHost::start("propose");
    let proposed = proposals(&host);
    let kinds: Vec<&str> = proposed.iter().map(|proposal| proposal["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["axes_map", "belts", "input_shaper", "input_shaper", "static_frequency", "vibrations_profile"]);
    assert!(
        proposed
            .iter()
            .all(|proposal| proposal["unavailable"].is_null() && proposal["seconds"].as_f64().unwrap() > 1.0),
        "{proposed:?}"
    );
    assert_eq!(
        proposed[0]["test"],
        json!({
            "kind": "axes_map", "accelerometer": "adxl345", "place": [135.0, 135.0, 20.0], "distance": 30.0, "speed": 80.0, "accel": 1500.0, "current_axes_map": "x,y,z",
        })
    );
    assert_eq!(
        proposed[3]["test"],
        json!({
            "kind": "input_shaper", "axis": "y", "accelerometer": "adxl345", "place": [150.0, 150.0, 20.0],
            "min_freq": 5.0, "max_freq": 135.0, "accel_per_hz": 60.0, "hz_per_sec": 1.0, "sweeping_accel": 400.0, "sweeping_period": 1.2,
        })
    );
    assert_eq!(
        proposed[3]["reasons"],
        json!({ "accelerometer": "resonance_tester", "place": "resonance_tester", "sweep": "resonance_tester" })
    );
    assert_eq!(
        proposed[5]["test"]["angles"],
        json!([{ "angle": 45.0, "accelerometer": "adxl345" }, { "angle": 135.0, "accelerometer": "adxl345" }])
    );
    assert_eq!(proposed[5]["reasons"]["max_speed"], "default");
    // 200 short measurements: this test took 879 s on a Raspberry Pi 3, with 560 s of moves
    assert!((proposed[5]["seconds"].as_f64().unwrap() - 879.0).abs() < 20.0, "{}", proposed[5]["seconds"]);
    assert_eq!(host.state().lines, Vec::<String>::new());
    drop(host);

    // A small CoreXZ printer without a section for the tests of resonances, not homed, with a slow Z axis
    let host = FakeHost::start("propose-corexz");
    {
        let mut state = host.state();
        state.kinematics = "corexz";
        (state.axis_maximum, state.position) = ([120.0, 120.0, 120.0], [120.0, 0.0, 60.0]);
        state.homed_axes = "";
        state.settings.remove("resonance_tester");
    }
    let proposed = proposals(&host);
    assert!(proposed.iter().all(|proposal| proposal["unavailable"].is_null()), "{proposed:?}");
    let belts = &proposed[1];
    assert_eq!(
        (&belts["reasons"]["accelerometer"], &belts["reasons"]["place"], &belts["reasons"]["sweep"]),
        (&json!("only_accelerometer"), &json!("bed_center"), &json!("default"))
    );
    assert_eq!(belts["reasons"]["accel_per_hz"], "limited_by_z_accel");
    assert!(belts["test"]["accel_per_hz"].as_f64().unwrap() < 4.0);
    assert_eq!(proposed[5]["test"]["angles"][1], json!({ "angle": 90.0, "accelerometer": "adxl345" }));
    assert_eq!(
        (&proposed[5]["reasons"]["size"], &proposed[5]["reasons"]["max_speed"]),
        (&json!("default"), &json!("default"))
    );
    drop(host);

    // A printer where only some tests can run
    let host = FakeHost::start("propose-cartesian");
    {
        let mut state = host.state();
        state.kinematics = "cartesian";
        (state.axis_maximum, state.position) = ([80.0, 80.0, 80.0], [0.0, 80.0, 5.0]);
        state.max_velocity = 120.0;
        state.settings.insert("lis2dw bed".to_string(), json!({}));
        state.settings.insert(
            "resonance_tester".to_string(),
            json!({ "accel_chip_x": "adxl345", "accel_chip_y": "lis2dw bed", "probe_points": [[-1.0, -1.0, -1.0]] }),
        );
    }
    let proposed = proposals(&host);
    let unavailable: Vec<&Value> = proposed.iter().map(|proposal| &proposal["unavailable"]).collect();
    // The sweep of the hosts is faster than this printer: its limit of speed is never raised
    let expected = [
        json!("accelerometer_ambiguous"),
        json!("kinematics_without_belts"),
        json!("speed_above_limit"),
        json!("speed_above_limit"),
        Value::Null,
        Value::Null,
    ];
    assert_eq!(unavailable, expected.iter().collect::<Vec<_>>());
    assert_eq!(
        (&proposed[4]["test"]["accelerometer"], &proposed[4]["test"]["place"]),
        (&json!("adxl345"), &json!([40.0, 40.0, 20.0]))
    );
    assert_eq!(proposed[5]["test"]["angles"][1], json!({ "angle": 90.0, "accelerometer": "lis2dw bed" }));
    assert_eq!(
        (&proposed[5]["reasons"]["size"], &proposed[5]["reasons"]["max_speed"]),
        (&json!("limited_by_bed"), &json!("limited_by_printer"))
    );
}
