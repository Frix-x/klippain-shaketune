//! The program on a printer: the fake host of the tests of the runner, and the real program.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "../../runner/tests/common/mod.rs"]
mod common;

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};

use common::FakeHost;
use serde_json::{Value, json};

const PROGRAM: &str = env!("CARGO_BIN_EXE_shaketune");

fn start_sweep(host: &FakeHost) -> Child {
    start(host, json!({ "kind": "input_shaper", "axis": "x" }))
}

fn start(host: &FakeHost, test: Value) -> Child {
    let request = json!({
        "socket": host.socket, "journal": host.folder.join("journal"), "recordings": host.folder.join("recordings"),
        "results": host.folder.join("results"), "test": test,
    });
    Command::new(PROGRAM)
        .args(["run", &request.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap()
}

/// Read the events of the program until one with this name, and return the ones read
fn read_until(program: &mut Child, name: &str) -> Vec<Value> {
    let mut events = Vec::new();
    let output = BufReader::new(program.stdout.as_mut().unwrap());
    for line in output.lines().map_while(Result::ok) {
        events.push(serde_json::from_str::<Value>(&line).unwrap());
        if events.last().unwrap()["event"] == name {
            break;
        }
    }
    events
}

fn rest_of_events(mut program: Child) -> (Option<i32>, Vec<Value>) {
    let events = read_until(&mut program, "never");
    (program.wait().unwrap().code(), events)
}

/// What the test changes on the fake printer, as it starts with it
fn settings(host: &FakeHost) -> (bool, f64, f64, f64, Option<String>) {
    let state = host.state();
    (state.is_absolute, state.minimum_cruise_ratio, state.max_accel, state.shaper[0].1, state.mesh.clone())
}

#[test]
fn the_journal_of_a_program_that_was_killed_puts_the_printer_back() {
    let host = FakeHost::start("killed");
    let before = settings(&host);
    let mut program = start_sweep(&host);
    read_until(&mut program, "frame");
    program.kill().unwrap();
    program.wait().unwrap();

    // The toolhead ends the moves that were sent, then rests: nothing was planned after them
    std::thread::sleep(std::time::Duration::from_millis(400));
    let sent = host.state().moves_received;
    std::thread::sleep(std::time::Duration::from_millis(400));
    let state = host.state();
    assert_eq!(state.moves_received, sent);
    assert!(state.now() > state.phases.last().unwrap().time + 1.0);
    drop(state);
    assert_ne!(settings(&host), before);
    assert!(host.folder.join("journal").exists());

    // Another test is refused until the journal is played
    let (code, events) = rest_of_events(start_sweep(&host));
    assert_eq!((code, &events.last().unwrap()["code"]), (Some(1), &json!("not_restored")));

    let restore =
        Command::new(PROGRAM).arg("restore").args([&host.socket, &host.folder.join("journal")]).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&restore.stdout).trim(), r#"{"event":"status","step":"restored"}"#);
    assert_eq!(settings(&host), before);
    assert!(!host.folder.join("journal").exists());
}

#[test]
fn the_line_stop_and_the_signal_of_the_end_stop_a_test_and_restore_the_printer() {
    for by_signal in [false, true] {
        let host = FakeHost::start("stopped");
        let before = settings(&host);
        let mut program = start_sweep(&host);
        let mut events = read_until(&mut program, "frame");
        if by_signal {
            Command::new("kill").args(["-TERM", &program.id().to_string()]).status().unwrap();
        } else {
            program.stdin.as_mut().unwrap().write_all(b"stop\n").unwrap();
        }
        let (code, rest) = rest_of_events(program);
        events.extend(rest);
        let last: Vec<Value> = events.iter().rev().take(3).rev().cloned().collect();
        assert_eq!(code, Some(1));
        assert_eq!(
            last,
            [
                json!({ "event": "status", "step": "restoring" }),
                json!({ "event": "status", "step": "restored" }),
                json!({ "event": "error", "code": "stopped", "values": {} })
            ]
        );
        assert_eq!(settings(&host), before);
        assert!(!host.folder.join("journal").exists());
    }
}

#[test]
fn a_reader_that_does_not_read_does_not_stop_a_test() {
    let host = FakeHost::start("unread");
    let before = settings(&host);
    // More frames than a pipe holds
    let program = start(&host, json!({ "kind": "input_shaper", "axis": "x", "hz_per_sec": 0.8 }));
    let journal = host.folder.join("journal");
    let wait_for = |is_reached: &dyn Fn() -> bool| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(40);
        while !is_reached() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(is_reached(), "the program waits for its reader, with the printer as the test needs it");
    };
    wait_for(&|| journal.exists());
    wait_for(&|| !journal.exists());
    assert_eq!(settings(&host), before);

    let (code, events) = rest_of_events(program);
    assert_eq!((code, events.last().unwrap()), (Some(0), &json!({ "event": "status", "step": "done" })));
}

#[test]
fn the_tests_are_proposed_and_their_lines_are_written_without_a_printer() {
    let host = FakeHost::start("proposed");
    let output = Command::new(PROGRAM).arg("propose").arg(&host.socket).output().unwrap();
    let proposals: Vec<Value> =
        String::from_utf8_lossy(&output.stdout).lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    assert_eq!(proposals.len(), 6);
    assert!(
        proposals
            .iter()
            .all(|proposal| proposal["event"] == "proposal" && proposal["test"]["kind"] == proposal["kind"])
    );
    drop(host);

    let machine = json!({
        "kinematics": "corexy", "axis_minimum": [0, 0, 0], "axis_maximum": [300, 300, 250], "max_velocity": 300,
        "max_accel": 7000, "max_z_velocity": 15, "max_z_accel": 350, "square_corner_velocity": 5,
    });
    let request = json!({ "machine": machine, "position": [20, 280, 80], "test": proposals[0]["test"], "names": { "G1": "G1.1" } });
    let output = Command::new(PROGRAM).args(["moves", &request.to_string()]).output().unwrap();
    let events: Vec<Value> =
        String::from_utf8_lossy(&output.stdout).lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let names: Vec<&Value> = events.iter().map(|event| &event["measurement"]).collect();
    assert_eq!(
        names,
        [
            &Value::Null,
            &Value::Null,
            &json!("axesmap_X"),
            &json!("axesmap_Y"),
            &json!("axesmap_Z"),
            &Value::Null,
            &Value::Null,
            &Value::Null
        ]
    );
    // A rest, the move in two lines of a quarter of a second at most, and a rest: each piece sets its mode again
    assert_eq!(
        events[2]["lines"],
        json!([
            "G90",
            "G4 P500.000",
            "G90",
            "M204 S1500.000",
            "G1.1 X150.00000000 F4800.000",
            "G1.1 X165.00000000 F4800.000",
            "G90",
            "M204 S1500.000",
            "G4 P500.000"
        ])
    );
    assert_eq!(events[2]["segments"][1], json!([0.0, 1500.0, 0.05333333333333333]));
    assert_eq!(events[7]["event"], "checked");

    let refused = Command::new(PROGRAM).args(["moves", r#"{"machine": 5}"#]).output().unwrap();
    let error: Value = serde_json::from_slice(&refused.stdout).unwrap();
    assert_eq!((refused.status.code(), &error["code"]), (Some(1), &json!("invalid_parameter")));
}
