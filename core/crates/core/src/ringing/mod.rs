//! Ripples left on a wall after a 90° corner, in closed form. The head brakes along an axis from the speed of the wall
//! to the square corner velocity, then stops at once: each resonance of the axis keeps vibrating, and the wall that
//! follows shows it. The ringing is the highest minus the lowest point of the first wave after the last pulse of the
//! shaper.
//!
//! One speed alone can hide the ripples, when the start and the end of the braking cancel each other. [`WorstCase`]
//! gives the largest ringing of every wall speed up to the one of the outer walls, with the resonances as measured,
//! lower and higher.

mod free;

use serde::{Deserialize, Serialize};

use crate::Error;
use crate::limits::RESONANCE_SHIFT;
use crate::shapers::Pulses;
use free::Vibration;

/// Where the resonances are tried, relative to their measured frequencies. The first one wins when several are equal
const SHIFTS: [f64; 3] = [1.0, 1.0 - RESONANCE_SHIFT, 1.0 + RESONANCE_SHIFT];
/// Braking times tried for each wave of the highest resonance
const TIMES_PER_WAVE: usize = 24;
/// After this many waves the start of the braking is forgotten: the longest braking stands for all the longer ones
const WAVES: usize = 12;

/// One resonance of an axis: the toolhead follows its command as a mass on a spring
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Resonance {
    pub freq: f64,
    pub damping_ratio: f64,
    /// Part of the movement that goes through this resonance. It is negative when it moves against the other ones
    pub gain: f64,
}

/// How the walls are printed
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Walls {
    /// Speed of the outer walls, in mm/s
    pub speed: f64,
    pub accel: f64,
    pub square_corner_velocity: f64,
}

impl Walls {
    fn check(&self) -> Result<(), Error> {
        let is_valid = |value: f64, lowest: f64| value.is_finite() && value >= lowest;
        if !is_valid(self.accel, f64::MIN_POSITIVE) {
            return Err(Error::InvalidParameter("accel".to_string()));
        }
        if !is_valid(self.square_corner_velocity, 0.0) {
            return Err(Error::InvalidParameter("square_corner_velocity".to_string()));
        }
        if !is_valid(self.speed, 0.0) || self.fastest() == 0.0 {
            return Err(Error::InvalidParameter("speed".to_string()));
        }
        Ok(())
    }

    /// A wall is never slower than the corner
    fn fastest(&self) -> f64 {
        self.speed.max(self.square_corner_velocity)
    }

    fn braking_time(&self) -> f64 {
        (self.fastest() - self.square_corner_velocity) / self.accel
    }
}

/// The condition that rings the most
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Worst {
    /// Ringing in mm
    pub ringing: f64,
    /// Wall speed in mm/s
    pub speed: f64,
    /// Frequency of the resonances, relative to the measured one
    pub shift: f64,
    /// Distance between two waves on the wall, in mm
    pub wavelength: f64,
}

/// The resonances of an axis with a shaper, ready to be tried with any walls
pub struct WorstCase {
    cases: Vec<(f64, Vibration)>,
}

impl WorstCase {
    /// The pulses are the ones of [`Pulses::centered`]
    pub fn new(resonances: &[Resonance], pulses: &Pulses) -> Result<Self, Error> {
        let case = |shift: f64| Ok((shift, Vibration::new(resonances, pulses, shift)?));
        Ok(Self { cases: SHIFTS.into_iter().map(case).collect::<Result<_, Error>>()? })
    }

    /// No ringing is given for an axis without any resonance
    pub fn with(&self, walls: &Walls) -> Result<Option<Worst>, Error> {
        walls.check()?;
        let longest = walls.braking_time();
        let Some((_, measured)) = self.cases.first().filter(|(_, vibration)| vibration.shortest_wave().is_some())
        else {
            return Ok(None);
        };
        let mut worst = Worst {
            ringing: 0.0,
            speed: walls.fastest(),
            shift: 1.0,
            wavelength: walls.fastest() * measured.main_wave(),
        };
        for (shift, vibration) in &self.cases {
            let step = vibration.shortest_wave().unwrap_or(f64::INFINITY) / TIMES_PER_WAVE as f64;
            let count = (TIMES_PER_WAVE * WAVES).min((longest / step) as usize);
            let times = (0..=count).map(|index| index as f64 * step).chain([longest]);
            for braking_time in times {
                let ringing = vibration.ringing(walls, braking_time);
                if ringing > worst.ringing {
                    let speed = walls.square_corner_velocity + braking_time * walls.accel;
                    worst = Worst { ringing, speed, shift: *shift, wavelength: speed * vibration.main_wave() };
                }
            }
        }
        Ok(Some(worst))
    }
}

/// The wall behind the corner: its distance to the ideal line in mm, at each distance from the place where the last
/// pulse of the shaper ends, in mm
pub fn wall(
    resonances: &[Resonance],
    pulses: &Pulses,
    walls: &Walls,
    shift: f64,
    distances: &[f64],
) -> Result<Vec<f64>, Error> {
    walls.check()?;
    let vibration = Vibration::new(resonances, pulses, shift)?;
    let wave = vibration.after(walls, walls.braking_time());
    Ok(distances.iter().map(|distance| wave(distance / walls.fastest())).collect())
}
