//! The movements of the tests. One module per test, each one with its `Parameters`, `propose` and `plan`; the enum
//! below is the list of the tests, and the compiler shows the other places that must know a new one.
//!
//! A movement is a list of [`Segment`]s along one line. It knows nothing of G-code: `gcode.rs` writes the lines.

pub mod axes_map;
pub mod belts;
pub mod input_shaper;
pub mod static_frequency;
pub mod sweep;
pub mod vibrations_profile;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use shaketune_core::recording::{Axis, Subject};

use crate::error::{Code, Failure};
use crate::machine::{Machine, Point};
use sweep::Sweep;

/// A constant acceleration for some time. Speeds and accelerations are along the direction of the path, so a
/// negative speed goes backwards. Without speed and acceleration, the toolhead rests
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub start_speed: f64,
    pub accel: f64,
    pub seconds: f64,
}

impl Segment {
    pub fn rest(seconds: f64) -> Self {
        Self { start_speed: 0.0, accel: 0.0, seconds }
    }

    pub fn end_speed(&self) -> f64 {
        self.start_speed + self.accel * self.seconds
    }

    pub fn distance(&self) -> f64 {
        (self.start_speed + 0.5 * self.accel * self.seconds) * self.seconds
    }

    pub fn is_rest(&self) -> bool {
        self.start_speed == 0.0 && self.accel == 0.0
    }
}

/// From rest to rest over a signed distance: an acceleration, a constant speed if it is reached, a deceleration
pub fn stroke(distance: f64, speed: f64, accel: f64) -> Vec<Segment> {
    let sign = distance.signum();
    let length = distance.abs();
    let speed = speed.min((length * accel).sqrt());
    let ramp = speed / accel;
    let cruise = (length - speed * ramp) / speed;
    let mut segments = vec![Segment { start_speed: 0.0, accel: sign * accel, seconds: ramp }];
    if cruise > 0.0 {
        segments.push(Segment { start_speed: sign * speed, accel: 0.0, seconds: cruise });
    }
    segments.push(Segment { start_speed: sign * speed, accel: -sign * accel, seconds: ramp });
    segments
}

/// Segments along a line of the machine
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    pub start: Point,
    /// Unit vector
    pub direction: Point,
    pub segments: Vec<Segment>,
}

impl Path {
    pub fn new(start: Point, direction: Point, segments: Vec<Segment>) -> Self {
        let length = direction.iter().map(|part| part * part).sum::<f64>().sqrt();
        Self { start, direction: direction.map(|part| part / length), segments }
    }

    pub fn at(&self, position: f64) -> Point {
        [0, 1, 2].map(|axis| self.start[axis] + position * self.direction[axis])
    }

    pub fn end(&self) -> Point {
        self.at(self.segments.iter().map(Segment::distance).sum())
    }

    pub fn seconds(&self) -> f64 {
        self.segments.iter().map(|segment| segment.seconds).sum()
    }

    pub fn peak_speed(&self) -> f64 {
        self.segments
            .iter()
            .flat_map(|segment| [segment.start_speed, segment.end_speed()])
            .fold(0.0, |peak, speed| peak.max(speed.abs()))
    }

    pub fn peak_accel(&self) -> f64 {
        self.segments.iter().fold(0.0, |peak, segment| peak.max(segment.accel.abs()))
    }

    /// The two ends of the part of the line that the toolhead visits
    pub fn reach(&self) -> [Point; 2] {
        let (mut position, mut low, mut high) = (0.0, 0.0_f64, 0.0_f64);
        for segment in &self.segments {
            // The farthest place of a segment is one of its ends, or where its speed is zero
            let stop = -segment.start_speed / segment.accel;
            if stop > 0.0 && stop < segment.seconds {
                let turn = position + 0.5 * segment.start_speed * stop;
                (low, high) = (low.min(turn), high.max(turn));
            }
            position += segment.distance();
            (low, high) = (low.min(position), high.max(position));
        }
        [self.at(low), self.at(high)]
    }
}

/// What is recorded in one go
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub name: String,
    pub subject: Subject,
    /// Section of the config, such as "adxl345" or "lis2dw bed"
    pub accelerometer: String,
    pub path: Path,
    /// Start and end of the phases at a constant speed, in seconds from the first segment
    pub steady_periods: Option<Vec<[f64; 2]>>,
}

/// A whole test, before any G-code
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Where the toolhead waits before the first measurement, and where it is left
    pub place: Point,
    /// Acceleration limit of the toolhead during the test
    pub max_accel: f64,
    /// False to measure the machine as it prints
    pub disable_input_shaper: bool,
    /// Name and version of the movement, stored with its segments. The version increases when the segments of the
    /// same parameters change
    pub movement: (&'static str, u32),
    pub measurements: Vec<Measurement>,
    /// Parameters of the analysis of the core
    pub analysis: Value,
}

impl Plan {
    pub fn seconds(&self) -> f64 {
        self.measurements.iter().map(|measurement| measurement.path.seconds()).sum()
    }
}

/// A test and its parameters, as `propose` gives them and as `run` takes them
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Test {
    AxesMap(axes_map::Parameters),
    Belts(belts::Parameters),
    InputShaper(input_shaper::Parameters),
    StaticFrequency(static_frequency::Parameters),
    VibrationsProfile(vibrations_profile::Parameters),
}

impl Test {
    /// Compute the moves. Every parameter is checked here, as it can come from anyone
    pub fn plan(&self, machine: &Machine) -> Result<Plan, Failure> {
        machine.validate()?;
        match self {
            Test::AxesMap(parameters) => parameters.plan(machine),
            Test::Belts(parameters) => parameters.plan(machine),
            Test::InputShaper(parameters) => parameters.plan(machine),
            Test::StaticFrequency(parameters) => parameters.plan(machine),
            Test::VibrationsProfile(parameters) => parameters.plan(machine),
        }
    }

    /// Every test with the values chosen from the config, or the reason why it cannot run on this printer
    pub fn proposals(setup: &Setup) -> Vec<Proposal> {
        let tests = [
            ("axes_map", axes_map::propose(setup).map(|(parameters, reasons)| (Test::AxesMap(parameters), reasons))),
            ("belts", belts::propose(setup).map(|(parameters, reasons)| (Test::Belts(parameters), reasons))),
            ("input_shaper", input_shaper::propose(setup, Axis::X).map(|(p, reasons)| (Test::InputShaper(p), reasons))),
            ("input_shaper", input_shaper::propose(setup, Axis::Y).map(|(p, reasons)| (Test::InputShaper(p), reasons))),
            (
                "static_frequency",
                static_frequency::propose(setup)
                    .map(|(parameters, reasons)| (Test::StaticFrequency(parameters), reasons)),
            ),
            (
                "vibrations_profile",
                vibrations_profile::propose(setup).map(|(p, reasons)| (Test::VibrationsProfile(p), reasons)),
            ),
        ];
        tests.into_iter().map(|(kind, proposed)| Proposal { kind, proposed }).collect()
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Test::AxesMap(_) => "axes_map",
            Test::Belts(_) => "belts",
            Test::InputShaper(_) => "input_shaper",
            Test::StaticFrequency(_) => "static_frequency",
            Test::VibrationsProfile(_) => "vibrations_profile",
        }
    }
}

/// Why each value of a proposal was chosen: the name of a parameter, then an identifier
pub type Reasons = BTreeMap<&'static str, &'static str>;

pub struct Proposal {
    pub kind: &'static str,
    pub proposed: Result<(Test, Reasons), Failure>,
}

/// A value chosen from the config, or why there is none
pub type Choice<T> = Result<(T, &'static str), Failure>;

/// What the config of the printer says for the tests
#[derive(Clone, Debug)]
pub struct Setup {
    pub machine: Machine,
    /// Accelerometer of the toolhead along X, and of what moves along Y
    pub accelerometers: [Choice<String>; 2],
    /// `axes_map` of each accelerometer in the config
    pub axes_maps: BTreeMap<String, String>,
    pub place: (Point, &'static str),
    pub sweep: (Sweep, &'static str),
}

impl Setup {
    pub fn accelerometer(&self, axis: Axis) -> Choice<String> {
        self.accelerometers[usize::from(axis == Axis::Y)].clone()
    }

    /// The accelerometer of a test that moves along X and Y: both axes must have the same one
    pub fn single_accelerometer(&self) -> Choice<String> {
        let [x, y] = &self.accelerometers;
        match (x, y) {
            (Ok(x), Ok(y)) if x.0 == y.0 => Ok(x.clone()),
            (Ok(_), Ok(_)) => Err(Code::AccelerometerAmbiguous.into()),
            (Err(failure), _) | (_, Err(failure)) => Err(failure.clone()),
        }
    }
}

/// Height of a test above the bed, when the config gives no place
pub const Z_HEIGHT: f64 = 20.0;

/// Refuse a parameter that is not a number in its range. NaN is in no range
fn check_range(name: &str, value: f64, low: f64, high: f64) -> Result<(), Failure> {
    if value >= low && value <= high { Ok(()) } else { Err(invalid(name)) }
}

fn invalid(name: &str) -> Failure {
    Failure::with(Code::InvalidParameter, json!({ "name": name }))
}

/// Refuse a place where no test may be. The room of the moves around it is checked on the lines
fn check_place(place: &Point, machine: &Machine) -> Result<(), Failure> {
    let [low, high] = machine.room();
    let is_inside = (0..3).all(|axis| place[axis] >= low[axis] && place[axis] <= high[axis]);
    if is_inside { Ok(()) } else { Err(Failure::with(Code::OutsideMachine, json!({ "place": place }))) }
}

fn check_name(name: &str, value: &str) -> Result<(), Failure> {
    let is_valid = !value.is_empty()
        && value.len() <= 64
        && value.chars().all(|c| c.is_ascii_alphanumeric() || " _-.".contains(c));
    if is_valid { Ok(()) } else { Err(invalid(name)) }
}
