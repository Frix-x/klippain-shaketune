//! The events of the program: one JSON object per line on its standard output, each with its name in `event`. This
//! file is the only description of them. The Moonraker component relays the lines as they are, and the page turns
//! the codes and identifiers into sentences: there is no sentence here.
//!
//! | Command | Events, in their order |
//! |---|---|
//! | `run` | `status` at each step; `hello` once the moves are checked; then for each measurement `measurement` and many `frame`; `recording`; `result`. Last line: `status` with the step `done`, or `error` |
//! | `propose` | one `proposal` for each test that the printer could run |
//! | `moves` | one `moves` for each row of pieces, then `checked` |
//! | `restore` | `status` with the step `restored` or `nothing_to_restore`, or `error` |
//! | `analyze` | `warning` for each one of the result, then `result` |
//! | `version` | `version` |
//!
//! A reader ignores the events and the fields that it does not know. A `frame` may be lost: each one is the whole
//! spectrum of its measurement so far.

use std::path::Path;

use serde::Serialize;
use serde_json::Value;
use shaketune_core::live::Frame;
use shaketune_core::recording::Subject;

use crate::machine::Point;
use crate::moves::{Reasons, Test};

/// Where a test is. `restoring` and `restored` also come after a stop or an error
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    /// Reading the state and the config of the printer
    Reading,
    /// Computing the moves and checking their lines
    Checking,
    /// Changing the settings of the printer. Its journal is written
    Preparing,
    Measuring,
    /// The way back waits in the host, behind the moves already sent and what another client runs
    Restoring,
    /// The printer is as it was before the test
    Restored,
    /// `restore` found an empty journal, or one of before the last start of the host, which is back to its config
    NothingToRestore,
    Analyzing,
    Done,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event<'a> {
    Status {
        step: Step,
    },
    /// The test is accepted: what will be done
    Hello {
        test: &'a Test,
        /// "klipper" or "kalico"
        host: &'a str,
        measurements: usize,
        lines: usize,
        /// Time that the test takes, about: the moves, and the rests between them
        seconds: f64,
        /// Longest time between a stop and the rest of the toolhead
        stop_seconds: f64,
    },
    /// A measurement starts
    Measurement {
        name: &'a str,
        subject: Subject,
        /// From 1
        index: usize,
        count: usize,
        seconds: f64,
    },
    /// The spectrum of the measurement so far
    Frame {
        frame: &'a Frame,
    },
    /// Something that the result says about the recording
    Warning {
        code: &'a str,
    },
    /// The command failed. After a `run` that changed the printer, a `status` said before whether it was restored
    Error {
        code: &'a str,
        values: Value,
    },
    /// The recording is complete
    Recording {
        path: &'a Path,
    },
    Result {
        path: &'a Path,
        /// Main values of the result, as in the history
        summary: Value,
    },
    /// A test with every value that `run` needs, or the code of why this printer cannot run it
    Proposal {
        kind: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        test: Option<&'a Test>,
        /// Why each value was chosen: the name of a parameter, then an identifier
        #[serde(skip_serializing_if = "Option::is_none")]
        reasons: Option<&'a Reasons>,
        #[serde(skip_serializing_if = "Option::is_none")]
        seconds: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        unavailable: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        values: Option<Value>,
    },
    /// Pieces that are sent in a row
    Moves {
        /// Missing when the toolhead only travels
        measurement: Option<&'a str>,
        start: Point,
        direction: Point,
        seconds: f64,
        lines: Vec<&'a str>,
        /// What the planner of the host must make of the lines: start speed, acceleration and duration of each move
        segments: Vec<[f64; 3]>,
    },
    Checked {
        lines: usize,
        seconds: f64,
    },
}

/// Writes an event. It fails when nobody reads the events any more
pub type Emit<'a> = dyn FnMut(&Event) -> std::io::Result<()> + 'a;
