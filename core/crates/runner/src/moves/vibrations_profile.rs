//! Vibrations profile: passes at a constant speed, for many speeds, in the direction of each motor. Only what is
//! recorded at a constant speed is analyzed.

use serde::{Deserialize, Serialize};
use serde_json::json;
use shaketune_core::recording::{Axis, Subject};

use super::{Measurement, Path, Plan, Reasons, Setup, Z_HEIGHT, check_name, check_place, check_range, invalid, stroke};
use crate::error::Failure;
use crate::machine::{Kinematics, MAX_ACCEL, Machine, Point};

const SIZE: f64 = 100.0;
const SMALLEST_SIZE: f64 = 50.0;
const MIN_SPEED: f64 = 2.0;
const MAX_SPEED: f64 = 200.0;
const SPEED_INCREMENT: f64 = 2.0;
const ACCEL: f64 = 3000.0;
/// Time for the machine to stop ringing after an acceleration
const SETTLING_TIME: f64 = 0.1;
/// The input shaper starts the deceleration earlier
const END_MARGIN: f64 = 0.05;
/// Constant speed needed to measure the vibrations
const MIN_STEADY_TIME: f64 = 0.1;
const MAX_MEASUREMENTS: f64 = 1000.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Angle {
    /// Direction of the passes in degrees, from the X axis
    pub angle: f64,
    pub accelerometer: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    pub angles: Vec<Angle>,
    /// Middle of the passes
    pub place: Point,
    /// Length of a pass from 100 mm/s. The slower ones are shorter
    pub size: f64,
    pub min_speed: f64,
    pub max_speed: f64,
    pub speed_increment: f64,
    pub accel: f64,
}

/// Highest speed that is held long enough on a pass of this length
fn highest_speed(size: f64, accel: f64) -> f64 {
    let needed = MIN_STEADY_TIME + SETTLING_TIME + END_MARGIN;
    // size / speed - speed / accel = needed
    (-needed + (needed * needed + 4.0 * size / accel).sqrt()) * accel / 2.0
}

pub fn propose(setup: &Setup) -> Result<(Parameters, Reasons), Failure> {
    let machine = &setup.machine;
    // The passes follow the motors: the axes, or the diagonals of a CoreXY printer
    let angles = match machine.kind()? {
        Kinematics::CoreXy => {
            let (accelerometer, _) = setup.single_accelerometer()?;
            [45.0, 135.0].map(|angle| Angle { angle, accelerometer: accelerometer.clone() })
        }
        Kinematics::Cartesian | Kinematics::CoreXz => [(0.0, Axis::X), (90.0, Axis::Y)]
            .map(|(angle, axis)| setup.accelerometer(axis).map(|(accelerometer, _)| Angle { angle, accelerometer }))
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| invalid("angles"))?,
    };
    let [x, y] = machine.center();
    let [low, high] = machine.room();
    let room = (high[0] - low[0]).min(high[1] - low[1]);
    let size = SIZE.min(room);
    if size < SMALLEST_SIZE {
        return Err(Failure::with(crate::error::Code::OutsideMachine, json!({ "size": size })));
    }
    // The last 0.5 mm/s are kept for the rounding of the speeds
    let reachable = (highest_speed(size, ACCEL) - 0.5).min(machine.max_velocity);
    let max_speed =
        if reachable < MAX_SPEED { (reachable / SPEED_INCREMENT).floor() * SPEED_INCREMENT } else { MAX_SPEED };
    let parameters = Parameters {
        angles: angles.into(),
        place: [x, y, Z_HEIGHT.clamp(low[2], high[2])],
        size,
        min_speed: MIN_SPEED,
        max_speed,
        speed_increment: SPEED_INCREMENT,
        accel: ACCEL,
    };
    let reasons = Reasons::from([
        ("angles", "motors_directions"),
        ("place", "bed_center"),
        ("size", if size < SIZE { "limited_by_bed" } else { "default" }),
        ("max_speed", if max_speed < MAX_SPEED { "limited_by_printer" } else { "default" }),
        ("accel", "default"),
    ]);
    Ok((parameters, reasons))
}

impl Parameters {
    pub fn plan(&self, machine: &Machine) -> Result<Plan, Failure> {
        check_place(&self.place, machine)?;
        check_range("size", self.size, SMALLEST_SIZE, 1000.0)?;
        check_range("min_speed", self.min_speed, 1.0, 1000.0)?;
        check_range("max_speed", self.max_speed, self.min_speed, machine.max_velocity.min(1000.0))?;
        check_range("speed_increment", self.speed_increment, 1.0, 1000.0)?;
        check_range("accel", self.accel, 100.0, MAX_ACCEL)?;
        check_range("max_speed", self.max_speed, self.min_speed, highest_speed(self.size, self.accel))?;
        let speeds = ((self.max_speed - self.min_speed) / self.speed_increment + 1.0).floor();
        check_range("angles", self.angles.len() as f64, 1.0, 4.0)?;
        check_range("speed_increment", speeds * self.angles.len() as f64, 1.0, MAX_MEASUREMENTS)?;

        let mut measurements = Vec::new();
        for Angle { angle, accelerometer } in &self.angles {
            check_name("accelerometer", accelerometer)?;
            check_range("angle", *angle, 0.0, 180.0)?;
            let direction = [angle.to_radians().cos(), angle.to_radians().sin(), 0.0];
            for index in 0..speeds as usize {
                let speed = self.min_speed + index as f64 * self.speed_increment;
                // Shorter passes under 100 mm/s, and fewer of them under 250 mm/s, to save time
                let distance = self.size * if speed < 100.0 { 0.2 + 0.8 * speed / 100.0 } else { 1.0 };
                let passes = if speed < 150.0 {
                    1
                } else if speed < 250.0 {
                    2
                } else {
                    3
                };
                let ramp = speed / self.accel;
                let pass = distance / speed + ramp;
                if pass - 2.0 * ramp < MIN_STEADY_TIME + SETTLING_TIME + END_MARGIN {
                    return Err(invalid("size"));
                }
                let segments = (0..2 * passes)
                    .flat_map(|way| stroke(if way % 2 == 0 { distance } else { -distance }, speed, self.accel));
                let steady = (0..2 * passes)
                    .map(|way| [way as f64 * pass + ramp + SETTLING_TIME, (way + 1) as f64 * pass - ramp - END_MARGIN]);
                let start = [0, 1, 2].map(|axis| self.place[axis] - direction[axis] * distance / 2.0);
                measurements.push(Measurement {
                    name: format!("vib_an{angle:.2}sp{speed:.2}").replace('.', "_"),
                    subject: Subject::Speed { angle: *angle, speed },
                    accelerometer: accelerometer.clone(),
                    steady_periods: Some(steady.collect()),
                    path: Path::new(start, direction, segments.collect()),
                });
            }
        }
        Ok(Plan {
            place: self.place,
            max_accel: self.accel,
            disable_input_shaper: false,
            movement: ("constant_speed_passes", 1),
            measurements,
            analysis: json!({ "kind": "vibrations_profile" }),
        })
    }
}
