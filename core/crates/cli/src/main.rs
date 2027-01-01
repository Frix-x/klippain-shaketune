//! Program run by the plugin on the printer. It writes events on its standard output, as one JSON object per line.

use std::fs::{self, File};
use std::io::{self, BufReader, Write};
use std::path::Path;
use std::process::ExitCode;

use serde_json::{Value, json};
use shaketune_core::live::Live;
use shaketune_core::recording::ChunkReader;
use shaketune_core::{Error, analyze_json, version};

const USAGE: &str = r#"Usage:
  shaketune analyze PARAMETERS RECORDING RESULT   analyze a recording and write the result file
  shaketune live MAX_FREQ                         follow the recording received on the standard input
  shaketune version                               show what this program reads and writes

Examples of parameters:
  {"kind": "axes_map", "accel": 1500, "current_axes_map": "x,y,z"}
  {"kind": "belts", "kinematics": "corexy", "max_freq": 200}
  {"kind": "input_shaper", "host": "klipper", "square_corner_velocity": 5, "max_smoothing": 0.2, "max_freq": 200}
  {"kind": "static_frequency", "max_freq": 200}
  {"kind": "vibrations_profile", "kinematics": "corexy", "max_freq": 1000}
Only "kind" is mandatory when the recording has the other details. Unknown parameters are ignored, with a warning."#;

/// Identifier of the error, its details and its description
type Failure = (&'static str, Value, String);

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let outcome = match arguments[..] {
        ["analyze", parameters, recording, result] => run_analysis(parameters, Path::new(recording), Path::new(result)),
        ["live", max_freq] => run_live(max_freq),
        ["version"] => show_version(),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, values, message)) => {
            // Nobody reads the events anymore when this fails, so the exit code is enough
            let _ = emit(&json!({ "event": "error", "code": code, "values": values, "message": message }));
            ExitCode::FAILURE
        }
    }
}

fn emit(event: &Value) -> io::Result<()> {
    writeln!(io::stdout().lock(), "{event}")
}

fn analysis_failure(error: Error) -> Failure {
    (error.code(), error.values(), error.to_string())
}

fn file_failure(path: &Path) -> impl Fn(io::Error) -> Failure + '_ {
    move |error| ("file_error", json!({ "path": path }), format!("{}: {error}", path.display()))
}

fn output_failure(error: io::Error) -> Failure {
    ("output_error", json!({}), error.to_string())
}

fn show_version() -> Result<(), Failure> {
    let mut event = json!(version());
    event["event"] = json!("version");
    emit(&event).map_err(output_failure)
}

fn run_analysis(parameters: &str, recording: &Path, result: &Path) -> Result<(), Failure> {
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
    for finding in &report.findings {
        emit(&json!({ "event": "finding", "id": finding.id, "message": finding.sentence() }))
            .map_err(output_failure)?;
    }
    emit(&json!({ "event": "result", "path": result, "summary": report.summary })).map_err(output_failure)
}

fn run_live(max_freq: &str) -> Result<(), Failure> {
    let max_freq = max_freq.parse().map_err(|_| analysis_failure(Error::InvalidParameter("max_freq".to_string())))?;
    let mut live = Live::new(max_freq);
    for chunk in ChunkReader::new(BufReader::new(io::stdin().lock())) {
        if let Some(frame) = live.feed(chunk.map_err(analysis_failure)?) {
            emit(&json!({ "event": "live", "frame": frame })).map_err(output_failure)?;
        }
    }
    Ok(())
}
