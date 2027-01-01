//! Belts test: the same sweep along the direction of each belt of a CoreXY or CoreXZ printer.

use serde::{Deserialize, Serialize};
use serde_json::json;
use shaketune_core::recording::{Axis, Belt, Subject};

use super::sweep::Sweep;
use super::{Measurement, Path, Plan, Reasons, Setup, check_name, check_place};
use crate::error::{Code, Failure};
use crate::machine::{Kinematics, Machine, Point};

/// Share of the Z limits that a sweep of a CoreXZ belt may use
const Z_LIMIT_SHARE: f64 = 0.95;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    pub accelerometer: String,
    pub place: Point,
    #[serde(flatten)]
    pub sweep: Sweep,
}

/// Name, belt and direction of both measurements
fn belts(machine: &Machine) -> Result<[(&'static str, Belt, Point); 2], Failure> {
    match machine.kind()? {
        Kinematics::CoreXy => Ok([("belt_A", Belt::A, [1.0, -1.0, 0.0]), ("belt_B", Belt::B, [1.0, 1.0, 0.0])]),
        Kinematics::CoreXz => Ok([("belt_X", Belt::X, [1.0, 0.0, 1.0]), ("belt_Z", Belt::Z, [-1.0, 0.0, 1.0])]),
        Kinematics::Cartesian => Err(Code::KinematicsWithoutBelts.into()),
    }
}

pub fn propose(setup: &Setup) -> Result<(Parameters, Reasons), Failure> {
    let machine = &setup.machine;
    belts(machine)?;
    // The bed of a CoreXZ printer moves along Y: the accelerometer of the toolhead sees both belts
    let (accelerometer, accelerometer_reason) = match machine.kind()? {
        Kinematics::CoreXz => setup.accelerometer(Axis::X)?,
        _ => setup.single_accelerometer()?,
    };
    let mut parameters = Parameters { accelerometer, place: setup.place.0, sweep: setup.sweep.0 };
    let mut reasons =
        Reasons::from([("accelerometer", accelerometer_reason), ("place", setup.place.1), ("sweep", setup.sweep.1)]);

    // A belt of a CoreXZ printer moves Z as much as X, and the Z limits of the config are never raised
    if machine.kind()? == Kinematics::CoreXz {
        let along_z = std::f64::consts::FRAC_1_SQRT_2;
        let path = Path::new(parameters.place, [1.0, 0.0, 1.0], parameters.sweep.segments());
        let accel_share = Z_LIMIT_SHARE * machine.max_z_accel / (path.peak_accel() * along_z);
        if accel_share < 1.0 {
            parameters.sweep.accel_per_hz *= accel_share;
            parameters.sweep.sweeping_accel *= accel_share;
            reasons.insert("accel_per_hz", "limited_by_z_accel");
        }
        let path = Path::new(parameters.place, [1.0, 0.0, 1.0], parameters.sweep.segments());
        let speed_share = Z_LIMIT_SHARE * machine.max_z_velocity / (path.peak_speed() * along_z);
        if speed_share < 1.0 {
            parameters.sweep.sweeping_accel *= speed_share;
            parameters.sweep.accel_per_hz *= speed_share;
            reasons.insert("sweeping_accel", "limited_by_z_velocity");
        }
    }
    Ok((parameters, reasons))
}

impl Parameters {
    pub fn plan(&self, machine: &Machine) -> Result<Plan, Failure> {
        let belts = belts(machine)?;
        check_name("accelerometer", &self.accelerometer)?;
        check_place(&self.place, machine)?;
        self.sweep.validate()?;
        let segments = self.sweep.segments();
        let measurements = belts.map(|(name, belt, direction)| Measurement {
            name: name.to_string(),
            subject: Subject::Belt(belt),
            accelerometer: self.accelerometer.clone(),
            path: Path::new(self.place, direction, segments.clone()),
            steady_periods: None,
        });
        Ok(Plan {
            place: self.place,
            max_accel: measurements[0].path.peak_accel(),
            disable_input_shaper: true,
            movement: super::input_shaper::MOVEMENT,
            measurements: measurements.into(),
            analysis: json!({ "kind": "belts" }),
        })
    }
}
