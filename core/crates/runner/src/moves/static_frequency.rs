//! Held frequency test: the same vibration for some time, to find by ear or by hand what resonates.

use serde::{Deserialize, Serialize};
use serde_json::json;
use shaketune_core::recording::{Axis, Belt, Subject};

use super::{Measurement, Path, Plan, Reasons, Segment, Setup, check_name, check_place, check_range};
use crate::error::Failure;
use crate::machine::{MAX_ACCEL, Machine, Point};

const FREQUENCY: f64 = 25.0;
const SECONDS: f64 = 30.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    X,
    Y,
    /// Diagonals of the belts of a CoreXY printer
    A,
    B,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    pub axis: Direction,
    pub accelerometer: String,
    pub place: Point,
    pub frequency: f64,
    pub seconds: f64,
    pub accel_per_hz: f64,
}

pub fn propose(setup: &Setup) -> Result<(Parameters, Reasons), Failure> {
    let (accelerometer, accelerometer_reason) = setup.accelerometer(Axis::X)?;
    let parameters = Parameters {
        axis: Direction::X,
        accelerometer,
        place: setup.place.0,
        frequency: FREQUENCY,
        seconds: SECONDS,
        accel_per_hz: setup.sweep.0.accel_per_hz,
    };
    let reasons = Reasons::from([
        ("accelerometer", accelerometer_reason),
        ("place", setup.place.1),
        ("accel_per_hz", setup.sweep.1),
        ("frequency", "default"),
        ("seconds", "default"),
    ]);
    Ok((parameters, reasons))
}

impl Parameters {
    pub fn plan(&self, machine: &Machine) -> Result<Plan, Failure> {
        check_name("accelerometer", &self.accelerometer)?;
        check_place(&self.place, machine)?;
        check_range("frequency", self.frequency, 1.0, 500.0)?;
        check_range("seconds", self.seconds, 1.0, 600.0)?;
        check_range("accel_per_hz", self.accel_per_hz, 1.0, 1000.0)?;
        check_range("accel_per_hz", self.accel_per_hz * self.frequency, 1.0, MAX_ACCEL)?;
        let (name, subject, direction) = match self.axis {
            Direction::X => ("staticfreq_X", Subject::Axis(Axis::X), [1.0, 0.0, 0.0]),
            Direction::Y => ("staticfreq_Y", Subject::Axis(Axis::Y), [0.0, 1.0, 0.0]),
            Direction::A => ("staticfreq_A", Subject::Belt(Belt::A), [1.0, -1.0, 0.0]),
            Direction::B => ("staticfreq_B", Subject::Belt(Belt::B), [1.0, 1.0, 0.0]),
        };

        // One way for a quarter of the period, the other way for a half, and back: each period ends at rest
        let (accel, period) = (self.accel_per_hz * self.frequency, 1.0 / self.frequency);
        let peak = accel * period / 4.0;
        let vibration = [
            Segment { start_speed: 0.0, accel, seconds: period / 4.0 },
            Segment { start_speed: peak, accel: -accel, seconds: period / 2.0 },
            Segment { start_speed: -peak, accel, seconds: period / 4.0 },
        ];
        let count = (self.seconds * self.frequency).floor() as usize;
        let segments = vibration.iter().copied().cycle().take(3 * count).collect();
        Ok(Plan {
            place: self.place,
            max_accel: accel,
            disable_input_shaper: true,
            movement: ("held_frequency", 1),
            measurements: vec![Measurement {
                name: name.to_string(),
                subject,
                accelerometer: self.accelerometer.clone(),
                path: Path::new(self.place, direction, segments),
                steady_periods: None,
            }],
            analysis: json!({ "kind": "static_frequency" }),
        })
    }
}
