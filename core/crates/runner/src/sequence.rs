//! A whole test as checked pieces of G-code: the way to each measurement, its moves, and the way back. Nothing of
//! a test is sent before all of it went through the check of `envelope.rs`.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::json;

use crate::envelope::{self, Commands, Limits};
use crate::error::{Code, Failure};
use crate::events::{Emit, Event};
use crate::gcode::{self, Names, PIECE_SECONDS, Piece};
use crate::machine::{Machine, Point};
use crate::moves::{Path, Plan, Segment, Test};

/// Room around the announced positions, for the rounding of the lines
const REACH_TOLERANCE: f64 = 1e-3;
/// The acceleration of a line is written with three decimals
const ACCEL_TOLERANCE: f64 = 1e-3;
/// Longest line: two pieces, as a dwell or the end of a stroke can follow a full piece
const MAX_LINE_SECONDS: f64 = 4.0 * PIECE_SECONDS;
/// Between two measurements the toolhead rests, and the last samples arrive: measured on a Raspberry Pi 3
const REST_SECONDS: f64 = 1.6;
/// The lines of a path last as long as its segments, less the ones that are too short for a line
const DURATION_TOLERANCE: f64 = 1e-4;

/// Moves that are sent in a row, then waited for
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// Index of the measurement that records these moves. None: the toolhead travels
    pub measurement: Option<usize>,
    pub path: Path,
    pub pieces: Vec<Piece>,
    /// What the planner of the host makes of the pieces, as the check of the lines computed it. The moves that the
    /// host really makes are compared with them, and they are what the recording stores
    pub moves: Vec<Segment>,
    pub seconds: f64,
    /// Lowest and highest acceleration limit that the pieces set
    pub accels: [f64; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sequence {
    pub plan: Plan,
    pub steps: Vec<Step>,
    pub lines: usize,
}

impl Sequence {
    /// Duration of all the moves, without the rests between them
    pub fn moves_seconds(&self) -> f64 {
        self.steps.iter().map(|step| step.seconds).sum()
    }

    /// Time that the test takes on a printer, to tell the user
    pub fn seconds(&self) -> f64 {
        self.moves_seconds() + REST_SECONDS * self.plan.measurements.len() as f64
    }
}

/// Compute the moves of a test from where the toolhead is, write their lines and check them
pub fn prepare(test: &Test, machine: &Machine, position: Point, names: &Names) -> Result<Sequence, Failure> {
    let plan = test.plan(machine)?;
    if !position.iter().all(|coordinate| coordinate.is_finite()) {
        return Err(Failure::with(Code::UnknownPosition, json!({})));
    }
    let mut steps = Vec::new();
    let mut lines = 0;
    let mut position = position;
    let targets = plan.measurements.iter().map(Some).chain([None]);
    for (index, measurement) in targets.enumerate() {
        let target = measurement.map_or(plan.place, |measurement| measurement.path.start);
        for leg in gcode::travel(position, target, machine) {
            // The toolhead can be parked anywhere: only the moves of a measurement keep a margin
            let room = [machine.axis_minimum, machine.axis_maximum];
            let (step, count) = check_step(None, leg, machine.max_accel, room, machine, names)?;
            lines += count;
            steps.push(step);
        }
        position = target;
        if let Some(measurement) = measurement {
            let (step, count) =
                check_step(Some(index), measurement.path.clone(), plan.max_accel, machine.room(), machine, names)?;
            position = measurement.path.end();
            lines += count;
            steps.push(step);
        }
    }
    Ok(Sequence { plan, steps, lines })
}

fn check_step(
    measurement: Option<usize>,
    path: Path,
    max_accel: f64,
    room: [Point; 2],
    machine: &Machine,
    names: &Names,
) -> Result<(Step, usize), Failure> {
    let program = gcode::program(&path, names)?;
    let seconds = program.seconds();
    let is_as_long = (seconds - path.seconds()).abs() <= DURATION_TOLERANCE;
    if !is_as_long {
        return Err(Failure::with(Code::DurationDiffers, json!({ "seconds": seconds, "expected": path.seconds() })));
    }
    let pieces = gcode::pieces(&program.lines, names);

    let [low, high] = path.reach();
    let limits = Limits {
        machine: room,
        announced: [
            [0, 1, 2].map(|axis| low[axis].min(high[axis]) - REACH_TOLERANCE),
            [0, 1, 2].map(|axis| low[axis].max(high[axis]) + REACH_TOLERANCE),
        ],
        max_speed: machine.max_velocity,
        max_accel: max_accel + ACCEL_TOLERANCE,
        max_z_speed: machine.max_z_velocity,
        max_z_accel: machine.max_z_accel + ACCEL_TOLERANCE,
        square_corner_velocity: machine.square_corner_velocity,
        max_line_seconds: MAX_LINE_SECONDS,
        start: path.start,
        end: path.end(),
        seconds,
    };
    let commands = Commands {
        absolute: names.of("G90"),
        wait: names.of("M400"),
        dwell: names.of("G4"),
        accel: names.of("M204"),
        linear_move: names.of("G1"),
    };
    let lines = || pieces.iter().flat_map(|piece| piece.script.split('\n'));
    let planned = envelope::check(lines(), &commands, &limits)?;
    // The speeds of the planner go along its own direction: here they go along the one of the path
    let moves = planned.iter().map(|planned| {
        let way: f64 = (0..3).map(|axis| planned.direction[axis] * path.direction[axis]).sum();
        Segment { start_speed: way * planned.start_speed, accel: way * planned.accel, seconds: planned.seconds }
    });
    let (moves, count) = (moves.collect(), lines().count());

    let sizes = path.segments.iter().filter(|segment| segment.accel != 0.0).map(|segment| segment.accel.abs());
    let accels = sizes.fold([f64::MAX, 0.0], |[low, high], accel| [low.min(accel), high.max(accel)]);
    Ok((Step { measurement, path, pieces, moves, seconds, accels }, count))
}

/// What `shaketune moves` needs: a printer that is described, not read
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub machine: Machine,
    /// Where the toolhead is before the test
    pub position: Point,
    pub test: Test,
    /// Commands that a macro replaced, with the name of the original
    #[serde(default)]
    pub names: BTreeMap<String, String>,
}

/// Write the checked lines of a test, with the moves that the planner of a host must make of them
pub fn moves(request: &Request, emit: &mut Emit) -> Result<(), Failure> {
    let sequence = prepare(&request.test, &request.machine, request.position, &Names(request.names.clone()))?;
    let mut write = |event: &Event| emit(event).map_err(|_| Failure::new(Code::OutputError));
    for step in &sequence.steps {
        write(&Event::Moves {
            measurement: step.measurement.map(|index| sequence.plan.measurements[index].name.as_str()),
            start: step.path.start,
            direction: step.path.direction,
            seconds: step.seconds,
            lines: step.pieces.iter().flat_map(|piece| piece.script.split('\n')).collect(),
            segments: step.moves.iter().map(|segment| [segment.start_speed, segment.accel, segment.seconds]).collect(),
        })?;
    }
    write(&Event::Checked { lines: sequence.lines, seconds: sequence.moves_seconds() })
}
