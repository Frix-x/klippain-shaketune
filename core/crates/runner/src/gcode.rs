//! From the segments of a movement to the lines of G-code, then to the pieces that are sent.
//!
//! The planner of a host accelerates as long as it can and slows down as late as it can. So a line holds an
//! acceleration, a constant speed and a deceleration of the same size, with the highest speed as its `F`. Where the
//! speed has a low point that is not a rest, the planner would go through it faster: a tiny line with that speed as
//! its `F` holds it.

use std::collections::BTreeMap;
use std::fmt::Write;

use serde_json::json;

use crate::error::{Code, Failure};
use crate::machine::{MAX_ACCEL, Machine, Point};
use crate::moves::{Path, Segment, stroke};

/// Seconds of moves in a line at most, and in a piece at least: a stop waits for the pieces already sent
pub const PIECE_SECONDS: f64 = 0.25;
/// Step of the positions that are written: the two axes of a diagonal then move by exactly as much
const GRID: f64 = 1e-8;
/// Length of the tiny line that holds a speed, in seconds at that speed and in millimetres at least
const HOLD_SECONDS: f64 = 2e-7;
const HOLD_LENGTH: f64 = 5e-8;
/// The lowest speed that a line can ask for, with three decimals in mm/min
const SLOWEST_SPEED: f64 = 0.001 / 60.0;
/// A lower acceleration is a constant speed: the slow and the fast accelerations of a sweep can cancel each other
const SLOWEST_ACCEL: f64 = 0.05;
/// A shorter segment does not get its own line
const SHORTEST_SEGMENT: f64 = 2e-6;
const TRAVEL_SPEED: f64 = 120.0;
/// No path of a test lasts an hour: the longest is a sweep of a quarter of an hour
const MAX_PATH_SECONDS: f64 = 3600.0;

/// The names that reach the commands of the host: a macro can replace one and keep the original under another name
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Names(pub BTreeMap<String, String>);

impl Names {
    pub fn of<'a>(&'a self, command: &'a str) -> &'a str {
        self.0.get(command).map_or(command, String::as_str)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Accel(f64),
    Move,
    Dwell,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub text: String,
    /// Time that the toolhead spends on it
    pub seconds: f64,
    kind: Kind,
}

/// The lines of a path
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub lines: Vec<Line>,
    pub end: Point,
}

impl Program {
    pub fn seconds(&self) -> f64 {
        self.lines.iter().map(|line| line.seconds).sum()
    }
}

/// Lines sent in one request
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub script: String,
    pub seconds: f64,
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Phase {
    Faster,
    Steady,
    Slower,
}

/// Segments that one line can hold
struct Stroke {
    accel: Option<f64>,
    distance: f64,
    seconds: f64,
    peak: f64,
    start_speed: f64,
    first_phase: Phase,
    phase: Phase,
    /// Its segments, to find where the toolhead is at a given time
    segments: Vec<Segment>,
}

enum Item {
    Stroke(Stroke),
    Rest(f64),
}

fn same(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-6 * left.abs().max(right.abs())
}

fn strokes(segments: &[Segment]) -> Vec<Item> {
    let mut items: Vec<Item> = Vec::new();
    // A line goes one way: a segment that crosses the rest is cut there
    let parts = segments.iter().flat_map(|segment| {
        let stop = -segment.start_speed / segment.accel;
        if segment.start_speed * segment.end_speed() < 0.0 {
            let after = Segment { start_speed: 0.0, accel: segment.accel, seconds: segment.seconds - stop };
            [Some(Segment { seconds: stop, ..*segment }), Some(after)]
        } else {
            [Some(*segment), None]
        }
    });
    for part in parts.flatten() {
        if part.is_rest() {
            items.push(Item::Rest(part.seconds));
            continue;
        }
        if part.seconds < SHORTEST_SEGMENT {
            continue;
        }
        let (start, end) = (part.start_speed.abs(), part.end_speed().abs());
        let phase = if part.accel.abs() < SLOWEST_ACCEL {
            Phase::Steady
        } else if end > start {
            Phase::Faster
        } else {
            Phase::Slower
        };
        let accel = (phase != Phase::Steady).then_some(part.accel.abs());
        if let Some(Item::Stroke(stroke)) = items.last_mut() {
            let same_accel = match (stroke.accel, accel) {
                (Some(known), Some(new)) => same(known, new),
                _ => true,
            };
            if same_accel && stroke.distance * part.distance() > 0.0 && phase >= stroke.phase {
                stroke.accel = stroke.accel.or(accel);
                stroke.distance += part.distance();
                stroke.seconds += part.seconds;
                stroke.peak = stroke.peak.max(start).max(end);
                stroke.phase = phase;
                stroke.segments.push(part);
                continue;
            }
        }
        items.push(Item::Stroke(Stroke {
            accel,
            distance: part.distance(),
            seconds: part.seconds,
            peak: start.max(end),
            start_speed: start,
            first_phase: phase,
            phase,
            segments: vec![part],
        }));
    }
    items
}

impl Stroke {
    /// Distance done after some seconds
    fn distance_at(&self, mut seconds: f64) -> f64 {
        let mut distance = 0.0;
        for segment in &self.segments {
            if seconds <= segment.seconds {
                return distance + Segment { seconds, ..*segment }.distance();
            }
            distance += segment.distance();
            seconds -= segment.seconds;
        }
        distance
    }
}

/// Write the lines of a path
pub fn program(path: &Path, names: &Names) -> Result<Program, Failure> {
    let is_valid = |segment: &Segment| {
        [segment.start_speed, segment.accel, segment.seconds].iter().all(|value| value.is_finite())
            && segment.seconds > 0.0
    };
    if !path.segments.iter().all(is_valid) || !path.start.iter().chain(&path.direction).all(|value| value.is_finite()) {
        return Err(Failure::with(Code::InvalidParameter, json!({ "name": "segments" })));
    }
    if path.seconds() > MAX_PATH_SECONDS {
        return Err(Failure::with(Code::InvalidParameter, json!({ "name": "duration", "seconds": path.seconds() })));
    }
    let start = path.start.map(snap);
    let place = |position: f64| [0, 1, 2].map(|axis| start[axis] + snap(position * path.direction[axis]));
    let write_move = |position: f64, speed: f64| {
        let mut text = names.of("G1").to_string();
        for (axis, letter) in ['X', 'Y', 'Z'].into_iter().enumerate() {
            if path.direction[axis] != 0.0 {
                let _ = write!(text, " {letter}{:.8}", place(position)[axis]);
            }
        }
        let _ = write!(text, " F{:.3}", speed * 60.0);
        text
    };

    let mut program = Program { lines: Vec::new(), end: start };
    let (mut position, mut accel, mut previous): (f64, Option<f64>, Option<(f64, Phase)>) = (0.0, None, None);
    for item in strokes(&path.segments) {
        let stroke = match item {
            Item::Stroke(stroke) => stroke,
            Item::Rest(seconds) => {
                let text = format!("{} P{:.3}", names.of("G4"), seconds * 1000.0);
                program.lines.push(Line { text, seconds, kind: Kind::Dwell });
                previous = None;
                continue;
            }
        };
        // A stroke too short to be written is a rest: the toolhead turned back for a few microseconds. Its time goes
        // to the line before it, and the stroke after it still starts from a low point of the speed
        if place(position + stroke.distance) == place(position) {
            if let Some(line) = program.lines.last_mut() {
                line.seconds += stroke.seconds;
            }
            position += stroke.distance;
            continue;
        }
        let way = stroke.distance.signum();
        let mut held = 0.0;
        // The speed has a low point between two strokes that go the same way. It can be a rest without a turn
        if let Some((previous_way, Phase::Slower)) = previous
            && previous_way == way
            && stroke.first_phase == Phase::Faster
        {
            // At a rest, the speed that loses as much time on the tiny line as it saves around it. Then the speed and
            // the length that the host reads, after their rounding
            let slowest = (HOLD_LENGTH * stroke.accel.unwrap_or(1.0) / 2.0).sqrt();
            let speed = ((stroke.start_speed.max(slowest) * 60_000.0).round() / 60_000.0).max(SLOWEST_SPEED);
            let target = position + way * (speed * HOLD_SECONDS).max(HOLD_LENGTH);
            let written = [0, 1, 2].map(|axis| place(target)[axis] - place(position)[axis]);
            // Its time is taken from the stroke that follows, so that the path keeps its duration
            held = written.iter().map(|part| part * part).sum::<f64>().sqrt() / speed;
            program.lines.push(Line { text: write_move(target, speed), seconds: held, kind: Kind::Move });
        }
        if let Some(new) = stroke.accel
            && accel.is_none_or(|known| !same(known, new))
        {
            let text = format!("{} S{new:.3}", names.of("M204"));
            program.lines.push(Line { text, seconds: 0.0, kind: Kind::Accel(new) });
            accel = Some(new);
        }
        let parts = (stroke.seconds / PIECE_SECONDS).ceil().max(1.0);
        for part in 1..=parts as usize {
            let target = position + stroke.distance_at(stroke.seconds * part as f64 / parts);
            let seconds = stroke.seconds / parts - if part == 1 { held } else { 0.0 };
            program.lines.push(Line { text: write_move(target, stroke.peak), seconds, kind: Kind::Move });
        }
        position += stroke.distance;
        previous = Some((way, stroke.phase));
    }
    program.end = place(position);
    Ok(program)
}

fn snap(value: f64) -> f64 {
    (value / GRID).round() * GRID
}

/// Cut lines in pieces. Each piece sets the absolute mode and its acceleration again, as another client can change
/// them between two pieces
pub fn pieces(lines: &[Line], names: &Names) -> Vec<Piece> {
    let mut pieces: Vec<Piece> = Vec::new();
    let mut accel = None;
    let mut is_open = false;
    for line in lines {
        if !is_open {
            let mut script = names.of("G90").to_string();
            if let (Some(accel), Kind::Move | Kind::Dwell) = (accel, line.kind) {
                let _ = write!(script, "\n{} S{accel:.3}", names.of("M204"));
            }
            pieces.push(Piece { script, seconds: 0.0 });
            is_open = true;
        }
        if let Kind::Accel(new) = line.kind {
            accel = Some(new);
        }
        if let Some(piece) = pieces.last_mut() {
            piece.script.push('\n');
            piece.script.push_str(&line.text);
            piece.seconds += line.seconds;
            is_open = piece.seconds < PIECE_SECONDS;
        }
    }
    pieces
}

/// The way from a place to another, within the limits that the printer had. The toolhead is never low where it was
/// not asked to be: it goes up before it moves along X and Y, and down after
pub fn travel(from: Point, to: Point, machine: &Machine) -> Vec<Path> {
    let rise = to[2] - from[2];
    let height = if rise > 0.0 { to[2] } else { from[2] };
    let mut legs = Vec::new();
    let (x, y) = (to[0] - from[0], to[1] - from[1]);
    if x.hypot(y) >= GRID {
        let accel = machine.max_accel.min(MAX_ACCEL);
        let segments = stroke(x.hypot(y), TRAVEL_SPEED.min(machine.max_velocity), accel);
        legs.push(Path::new([from[0], from[1], height], [x, y, 0.0], segments));
    }
    if rise.abs() >= GRID {
        let speed = TRAVEL_SPEED.min(machine.max_z_velocity).min(machine.max_velocity);
        let accel = machine.max_z_accel.min(machine.max_accel);
        let start = if rise > 0.0 { from } else { [to[0], to[1], from[2]] };
        let leg = Path::new(start, [0.0, 0.0, 1.0], stroke(rise, speed, accel));
        legs.insert(usize::from(rise < 0.0) * legs.len(), leg);
    }
    legs
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    fn texts(program: &Program) -> Vec<&str> {
        program.lines.iter().map(|line| line.text.as_str()).collect()
    }

    #[test]
    fn a_stroke_is_one_line_and_a_long_one_is_cut() {
        let path = Path::new([10.0, 20.0, 5.0], [1.0, 0.0, 0.0], stroke(1.0, 1000.0, 4000.0));
        let written = program(&path, &Names::default()).unwrap();
        assert_eq!(texts(&written), ["M204 S4000.000", "G1 X11.00000000 F3794.733"]);

        let path = Path::new([10.0, 20.0, 5.0], [0.0, -1.0, 0.0], stroke(30.0, 80.0, 1600.0));
        let written = program(&path, &Names::default()).unwrap();
        assert_eq!(texts(&written), ["M204 S1600.000", "G1 Y5.00000000 F4800.000", "G1 Y-10.00000000 F4800.000"]);
        assert!((written.seconds() - 0.425).abs() < 1e-12);
    }

    #[test]
    fn a_low_point_of_the_speed_is_held_and_a_rest_is_a_dwell() {
        let segments = vec![
            Segment { start_speed: 0.0, accel: 1000.0, seconds: 0.1 },
            Segment { start_speed: 100.0, accel: -1000.0, seconds: 0.05 },
            Segment { start_speed: 50.0, accel: 1000.0, seconds: 0.05 },
            Segment { start_speed: 100.0, accel: -1000.0, seconds: 0.1 },
            Segment::rest(0.5),
        ];
        let names = Names(BTreeMap::from([("M204".to_string(), "M204.1".to_string())]));
        let written = program(&Path::new([0.0; 3], [1.0, 1.0, 0.0], segments), &names).unwrap();
        assert_eq!(
            texts(&written),
            [
                "M204.1 S1000.000",
                "G1 X6.18718434 Y6.18718434 F6000.000",
                "G1 X6.18719141 Y6.18719141 F3000.000",
                "G1 X12.37436867 Y12.37436867 F6000.000",
                "G4 P500.000"
            ]
        );
        assert!((written.seconds() - 0.8).abs() < 1e-12);
    }

    #[test]
    fn each_piece_sets_the_mode_and_the_acceleration_again() {
        let mut segments = Vec::new();
        for _ in 0..4 {
            segments.extend(stroke(5.0, 50.0, 500.0));
            segments.extend(stroke(-5.0, 50.0, 500.0));
        }
        let written = program(&Path::new([0.0; 3], [1.0, 0.0, 0.0], segments), &Names::default()).unwrap();
        let pieces = pieces(&written.lines, &Names::default());
        assert_eq!(pieces.len(), 4);
        assert_eq!(pieces[0].script, "G90\nM204 S500.000\nG1 X5.00000000 F3000.000\nG1 X0.00000000 F3000.000");
        assert_eq!(pieces[1].script, "G90\nM204 S500.000\nG1 X5.00000000 F3000.000\nG1 X0.00000000 F3000.000");
        assert!(pieces.iter().all(|piece| (piece.seconds - 0.4).abs() < 1e-9));
    }

    #[test]
    fn the_travel_is_never_low_between_two_places() {
        let machine = Machine {
            kinematics: "corexy".to_string(),
            axis_minimum: [0.0; 3],
            axis_maximum: [300.0; 3],
            max_velocity: 300.0,
            max_accel: 5000.0,
            max_z_velocity: 15.0,
            max_z_accel: 350.0,
            square_corner_velocity: 5.0,
        };
        let down = travel([10.0, 10.0, 100.0], [150.0, 150.0, 20.0], &machine);
        assert_eq!(down.len(), 2);
        assert_eq!((down[0].start, down[0].direction[2]), ([10.0, 10.0, 100.0], 0.0));
        assert!((down[0].peak_speed() - 120.0).abs() < 1e-9);
        assert_eq!(
            (down[1].start, down[1].direction, down[1].peak_speed(), down[1].peak_accel()),
            ([150.0, 150.0, 100.0], [0.0, 0.0, 1.0], 15.0, 350.0)
        );
        assert_eq!(down[1].end(), [150.0, 150.0, 20.0]);

        let up = travel([10.0, 10.0, 2.0], [150.0, 150.0, 20.0], &machine);
        assert_eq!(
            (up[0].start, up[0].direction, up[1].start),
            ([10.0, 10.0, 2.0], [0.0, 0.0, 1.0], [10.0, 10.0, 20.0])
        );
        assert!(travel([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], &machine).is_empty());
    }
}
