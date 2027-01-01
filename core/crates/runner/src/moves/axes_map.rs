//! Sensor test: one straight move along X, then Y, then Z, to find how the accelerometer is mounted.

use serde::{Deserialize, Serialize};
use serde_json::json;
use shaketune_core::recording::{Axis, Subject};

use super::{Measurement, Path, Plan, Reasons, Segment, Setup, Z_HEIGHT, check_name, check_place, check_range, stroke};
use crate::error::Failure;
use crate::machine::{MARGIN, MAX_ACCEL, Machine, Point};

const DISTANCE: f64 = 30.0;
const SPEED: f64 = 80.0;
const ACCEL: f64 = 1500.0;
/// Rest recorded before and after each move: the analysis finds the gravity in it
const REST: f64 = 0.5;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    pub accelerometer: String,
    /// Corner where the moves start: they go towards the higher positions of each axis
    pub place: Point,
    pub distance: f64,
    pub speed: f64,
    pub accel: f64,
    /// Value of the config, already applied by the host to the samples
    pub current_axes_map: Option<String>,
}

pub fn propose(setup: &Setup) -> Result<(Parameters, Reasons), Failure> {
    let machine = &setup.machine;
    let (accelerometer, accelerometer_reason) = setup.single_accelerometer()?;
    let [x, y] = machine.center();
    let [low, high] = machine.room();
    let speed = SPEED.min(machine.max_velocity);
    let parameters = Parameters {
        current_axes_map: setup.axes_maps.get(&accelerometer).cloned(),
        accelerometer,
        place: [x - DISTANCE / 2.0, y - DISTANCE / 2.0, Z_HEIGHT.clamp(low[2], (high[2] - DISTANCE).max(low[2]))],
        distance: DISTANCE,
        speed,
        accel: ACCEL,
    };
    let reasons = Reasons::from([
        ("accelerometer", accelerometer_reason),
        ("place", "bed_center"),
        ("distance", "default"),
        ("speed", if speed < SPEED { "limited_by_max_velocity" } else { "default" }),
        ("accel", "default"),
    ]);
    Ok((parameters, reasons))
}

impl Parameters {
    pub fn plan(&self, machine: &Machine) -> Result<Plan, Failure> {
        check_name("accelerometer", &self.accelerometer)?;
        check_place(&self.place, machine)?;
        check_range("distance", self.distance, 10.0, 100.0)?;
        check_range("speed", self.speed, 20.0, machine.max_velocity)?;
        check_range("accel", self.accel, 100.0, MAX_ACCEL)?;
        let room = machine.axis_maximum[2] - machine.axis_minimum[2] - 2.0 * MARGIN;
        check_range("distance", self.distance, 10.0, room.max(10.0))?;

        let mut start = self.place;
        let mut measurements = Vec::new();
        for (index, (name, axis)) in
            [("axesmap_X", Axis::X), ("axesmap_Y", Axis::Y), ("axesmap_Z", Axis::Z)].into_iter().enumerate()
        {
            // The Z axis has its own limits, far under the ones of the other axes
            let (speed, accel) = match axis {
                Axis::Z => (self.speed.min(machine.max_z_velocity), self.accel.min(machine.max_z_accel)),
                _ => (self.speed, self.accel),
            };
            let mut segments = vec![Segment::rest(REST)];
            segments.extend(stroke(self.distance, speed, accel));
            segments.push(Segment::rest(REST));
            let mut direction = [0.0; 3];
            direction[index] = 1.0;
            let path = Path::new(start, direction, segments);
            start = path.end();
            measurements.push(Measurement {
                name: name.to_string(),
                subject: Subject::Axis(axis),
                accelerometer: self.accelerometer.clone(),
                path,
                steady_periods: None,
            });
        }
        Ok(Plan {
            place: self.place,
            max_accel: self.accel,
            disable_input_shaper: true,
            movement: ("straight_moves", 1),
            measurements,
            analysis: json!({ "kind": "axes_map", "accel": self.accel, "current_axes_map": self.current_axes_map }),
        })
    }
}
