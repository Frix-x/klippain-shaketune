//! What the moves need to know of a printer. It is read from the host, or given to `shaketune moves`.

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::{Code, Failure};

pub type Point = [f64; 3];

/// Room kept between a move and the end of an axis
pub const MARGIN: f64 = 1.0;
/// Lowest Z of a test. The bed is at zero wherever the axis ends, and a mesh, an offset or a clip is under this
pub const MIN_HEIGHT: f64 = 5.0;
/// Highest acceleration of a test: six times the one of the sweep of the hosts, which no printer needs
pub const MAX_ACCEL: f64 = 50_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kinematics {
    Cartesian,
    CoreXy,
    CoreXz,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Machine {
    /// Name in the config of the host. The limited ones of Kalico have a limit for each axis
    pub kinematics: String,
    pub axis_minimum: Point,
    pub axis_maximum: Point,
    /// Limits of the toolhead before the test. The speed ones are never raised
    pub max_velocity: f64,
    pub max_accel: f64,
    pub max_z_velocity: f64,
    pub max_z_accel: f64,
    pub square_corner_velocity: f64,
}

impl Machine {
    pub fn kind(&self) -> Result<Kinematics, Failure> {
        match self.kinematics.strip_prefix("limited_").unwrap_or(&self.kinematics) {
            "cartesian" => Ok(Kinematics::Cartesian),
            "corexy" => Ok(Kinematics::CoreXy),
            "corexz" => Ok(Kinematics::CoreXz),
            _ => Err(Failure::with(Code::UnsupportedKinematics, json!({ "kinematics": self.kinematics }))),
        }
    }

    pub fn has_axis_limits(&self) -> bool {
        self.kinematics.starts_with("limited_")
    }

    /// Refuse a description that no real printer has, so that the moves never compute with it
    pub fn validate(&self) -> Result<(), Failure> {
        self.kind()?;
        // Speeds from 1 mm/s to 10 m/s and accelerations from 1 mm/s² to 1000 g: nothing is computed outside of them
        let speeds = [self.max_velocity, self.max_z_velocity].iter().all(|limit| (1.0..=1e4).contains(limit));
        let accels = [self.max_accel, self.max_z_accel].iter().all(|limit| (1.0..=1e7).contains(limit));
        let has_limits = speeds && accels;
        let [low, high] = self.room();
        let has_room = (0..3).all(|axis| {
            let ends = [self.axis_minimum[axis], self.axis_maximum[axis]];
            ends.iter().all(|end| end.is_finite() && end.abs() < 1e5) && low[axis] < high[axis]
        });
        let corner = self.square_corner_velocity;
        if has_limits && has_room && corner.is_finite() && corner >= 0.0 {
            Ok(())
        } else {
            Err(Failure::with(Code::InvalidParameter, json!({ "name": "machine" })))
        }
    }

    pub fn center(&self) -> [f64; 2] {
        [0, 1].map(|axis| (self.axis_minimum[axis] + self.axis_maximum[axis]) / 2.0)
    }

    /// Where a test may go: the range of each axis less the margin, and never under the lowest height
    pub fn room(&self) -> [Point; 2] {
        let mut low = self.axis_minimum.map(|low| low + MARGIN);
        low[2] = low[2].max(MIN_HEIGHT);
        [low, self.axis_maximum.map(|high| high - MARGIN)]
    }
}
