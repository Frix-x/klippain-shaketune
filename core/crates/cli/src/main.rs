//! The program of the printer. It writes events on its standard output, as one JSON object per line: they are
//! described in `crates/runner/src/events.rs`.

use std::fs::{self, File};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};

use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use shaketune_core::{Error, analyze_json, version};
use shaketune_runner::events::Event;
use shaketune_runner::session::Stop;
use shaketune_runner::{Code, Failure, propose, run, sequence};
use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};

const USAGE: &str = r#"Usage:
  shaketune propose SOCKET                        give every test that the printer can run, with its values
  shaketune run REQUEST                           run a test on the printer, record it and analyze it
  shaketune restore SOCKET JOURNAL                put the printer back after a test that did not end
  shaketune moves REQUEST                         write the G-code of a test, without a printer
  shaketune analyze PARAMETERS RECORDING RESULT   analyze a recording and write the result file
  shaketune version                               show what this program reads and writes

SOCKET is the API socket of Klipper or Kalico, such as ~/printer_data/comms/klippy.sock.

A test runs at once or is refused. It stops, and the printer is restored, when the line "stop" is written to the
standard input, or at Ctrl-C. Request of "run":
  {"socket": "...", "journal": "/tmp/shaketune.journal", "recordings": "folder", "results": "folder",
   "test": {"kind": "input_shaper", "axis": "x"}}
The test is one of "propose". Its missing values are the proposed ones.

Request of "moves":
  {"machine": {"kinematics": "corexy", "axis_minimum": [0, 0, 0], "axis_maximum": [300, 300, 300],
               "max_velocity": 300, "max_accel": 5000, "max_z_velocity": 15, "max_z_accel": 350,
               "square_corner_velocity": 5},
   "position": [150, 150, 50], "test": {...every value of a test of "propose"...}}

Examples of parameters of "analyze":
  {"kind": "axes_map", "accel": 1500, "current_axes_map": "x,y,z"}
  {"kind": "belts", "kinematics": "corexy", "max_freq": 200}
  {"kind": "input_shaper", "host": "klipper", "square_corner_velocity": 5, "max_smoothing": 0.2, "max_freq": 200}
  {"kind": "static_frequency", "max_freq": 200}
  {"kind": "vibrations_profile", "kinematics": "corexy", "max_freq": 1000}
Only "kind" is mandatory when the recording has the other details. Unknown parameters are ignored, with a warning."#;

/// The event that tells why a command failed
type Failed = Value;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let mut emit_event = |event: &Event| emit(&json!(event));
    let outcome = match arguments[..] {
        ["propose", socket] => propose::propose(Path::new(socket), &mut emit_event).map_err(failed),
        ["run", request] => {
            let output = Output::start();
            let mut emit_event = |event: &Event| output.emit(event);
            let outcome = parse(request).and_then(|request| run::run(&request, &stop_requests(), &mut emit_event));
            output.finish();
            outcome.map_err(failed)
        }
        ["restore", socket, journal] => {
            run::restore(Path::new(socket), Path::new(journal), &mut emit_event).map_err(failed)
        }
        ["moves", request] => {
            parse(request).and_then(|request| sequence::moves(&request, &mut emit_event)).map_err(failed)
        }
        ["analyze", parameters, recording, result] => run_analysis(parameters, Path::new(recording), Path::new(result)),
        ["version"] => show_version(),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(event) => {
            // Nobody reads the events anymore when this fails, so the exit code is enough
            let _ = emit(&event);
            ExitCode::FAILURE
        }
    }
}

fn emit(event: &Value) -> io::Result<()> {
    writeln!(io::stdout().lock(), "{event}")
}

/// Writes the events of a test from its own thread: a reader that stops reading must not stop the moves, nor keep
/// the printer from being restored
struct Output {
    lines: Sender<String>,
    /// Events that are not written yet
    waiting: Arc<AtomicUsize>,
    is_closed: Arc<AtomicBool>,
    writer: JoinHandle<()>,
}

impl Output {
    fn start() -> Self {
        let (lines, received) = mpsc::channel::<String>();
        let (waiting, is_closed) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
        let (written, closed) = (Arc::clone(&waiting), Arc::clone(&is_closed));
        let writer = thread::spawn(move || {
            for line in received {
                if writeln!(io::stdout().lock(), "{line}").is_err() {
                    closed.store(true, Ordering::Relaxed);
                }
                written.fetch_sub(1, Ordering::Relaxed);
            }
        });
        Self { lines, waiting, is_closed, writer }
    }

    /// It fails once nobody reads the events any more
    fn emit(&self, event: &Event) -> io::Result<()> {
        if self.is_closed.load(Ordering::Relaxed) {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        // A frame is the whole spectrum so far: the next one that can be written says as much
        if matches!(event, Event::Frame { .. }) && self.waiting.load(Ordering::Relaxed) > 0 {
            return Ok(());
        }
        self.waiting.fetch_add(1, Ordering::Relaxed);
        self.lines.send(json!(event).to_string()).map_err(|_| io::ErrorKind::BrokenPipe.into())
    }

    /// Wait for the last events to be written
    fn finish(self) {
        drop(self.lines);
        let _ = self.writer.join();
    }
}

fn failed(Failure { code, values }: Failure) -> Failed {
    json!(Event::Error { code: code.id(), values })
}

fn parse<T: DeserializeOwned>(request: &str) -> Result<T, Failure> {
    serde_json::from_str(request)
        .map_err(|error| Failure::with(Code::InvalidParameter, json!({ "detail": error.to_string() })))
}

/// A test stops at the line "stop" on the standard input, and at the signals that end a program
fn stop_requests() -> Stop {
    let stop = Stop::default();
    for signal in [SIGHUP, SIGINT, SIGTERM] {
        // Without its handler, the signal ends the program as before: the journal is then played by `restore`
        let _ = signal_hook::flag::register(signal, stop.flag());
    }
    let from_input = stop.clone();
    std::thread::spawn(move || {
        // The end of the input is not a request: the program also runs without anybody to write to it
        if io::stdin().lock().lines().map_while(Result::ok).any(|line| line.trim() == "stop") {
            from_input.request();
        }
    });
    stop
}

/// The errors of the analysis keep the code of the core, and its description for who reads the output
fn analysis_failure(error: Error) -> Failed {
    json!({ "event": "error", "code": error.code(), "values": error.values(), "message": error.to_string() })
}

fn file_failure(path: &Path) -> impl Fn(io::Error) -> Failed + '_ {
    move |error| failed(Failure::with(Code::FileError, json!({ "path": path, "error": error.kind().to_string() })))
}

fn output_failure(_: io::Error) -> Failed {
    failed(Code::OutputError.into())
}

fn show_version() -> Result<(), Failed> {
    let mut event = json!(version());
    event["event"] = json!("version");
    emit(&event).map_err(output_failure)
}

fn run_analysis(parameters: &str, recording: &Path, result: &Path) -> Result<(), Failed> {
    let file = File::open(recording).map_err(file_failure(recording))?;
    let report = analyze_json(file, parameters).map_err(analysis_failure)?;

    // The result only gets its final name once it is complete
    let json = serde_json::to_string(&report).map_err(|error| output_failure(error.into()))?;
    let temporary = result.with_extension("tmp");
    fs::write(&temporary, json).and_then(|()| fs::rename(&temporary, result)).map_err(file_failure(result))?;

    for warning in &report.warnings {
        emit(&json!({ "event": "warning", "code": warning })).map_err(output_failure)?;
    }
    for name in &report.unknown_parameters {
        emit(&json!({ "event": "warning", "code": "unknown_parameter", "name": name })).map_err(output_failure)?;
    }
    emit(&json!({ "event": "result", "path": result, "summary": report.summary })).map_err(output_failure)
}
