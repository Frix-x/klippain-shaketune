//! Input shaper test: one sweep along an axis.

use serde::{Deserialize, Serialize};
use serde_json::json;
use shaketune_core::recording::{Axis, Subject};

use super::sweep::Sweep;
use super::{Measurement, Path, Plan, Reasons, Setup, check_name, check_place, invalid};
use crate::error::Failure;
use crate::machine::{Machine, Point};

pub const MOVEMENT: (&str, u32) = ("sweep", 1);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    /// "x" or "y"
    pub axis: Axis,
    pub accelerometer: String,
    pub place: Point,
    #[serde(flatten)]
    pub sweep: Sweep,
}

pub fn propose(setup: &Setup, axis: Axis) -> Result<(Parameters, Reasons), Failure> {
    let (accelerometer, accelerometer_reason) = setup.accelerometer(axis)?;
    let parameters = Parameters { axis, accelerometer, place: setup.place.0, sweep: setup.sweep.0 };
    Ok((
        parameters,
        Reasons::from([("accelerometer", accelerometer_reason), ("place", setup.place.1), ("sweep", setup.sweep.1)]),
    ))
}

impl Parameters {
    pub fn plan(&self, machine: &Machine) -> Result<Plan, Failure> {
        let (name, direction) = match self.axis {
            Axis::X => ("axis_X", [1.0, 0.0, 0.0]),
            Axis::Y => ("axis_Y", [0.0, 1.0, 0.0]),
            Axis::Z => return Err(invalid("axis")),
        };
        check_name("accelerometer", &self.accelerometer)?;
        check_place(&self.place, machine)?;
        self.sweep.validate()?;
        let path = Path::new(self.place, direction, self.sweep.segments());
        Ok(Plan {
            place: self.place,
            max_accel: path.peak_accel(),
            disable_input_shaper: true,
            movement: MOVEMENT,
            measurements: vec![Measurement {
                name: name.to_string(),
                subject: Subject::Axis(self.axis),
                accelerometer: self.accelerometer.clone(),
                path,
                steady_periods: None,
            }],
            analysis: json!({ "kind": "input_shaper", "square_corner_velocity": machine.square_corner_velocity }),
        })
    }
}
