//! The ringing as it is given to a user: a worst case, in µm, with what may be written of it

use serde::{Deserialize, Serialize};

use super::{Axis, Filter};
use crate::Error;
use crate::limits::{ALIKE_FACTOR, RINGING_FLOOR, VISIBLE_SLOPE};
use crate::ringing::{self, Resonance, Walls, WorstCase};

const UM_PER_MM: f64 = 1000.0;

/// The largest ringing of an axis for every wall speed up to the one of the outer walls, with its resonances as
/// measured, lower and higher
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Ringing {
    /// In µm. It is zero for an axis without any resonance
    pub um: f64,
    /// The value to write, with the only digits that the method knows. Missing under the floor, where the ringing is
    /// only "under" it
    pub shown: Option<f64>,
    /// Wall speed of the worst case, in mm/s
    pub speed: f64,
    /// Frequency of the resonances in the worst case, relative to the measured one
    pub shift: f64,
    /// Distance between two waves of the worst case, in mm
    pub wavelength: f64,
    /// Height in µm from which these waves show in normal light
    pub visible_from: f64,
    pub hard_to_see: bool,
}

/// What a ruler changes
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Varied {
    Speed,
    Accel,
    SquareCornerVelocity,
    /// Frequency of the shaper
    Freq,
}

/// The resonances of all the peaks, or of one of them
fn resonances(axis: &Axis, peak: Option<usize>) -> Vec<Resonance> {
    let of_peak = |resonance: &&super::PeakResonance| peak.is_none_or(|peak| resonance.peak == peak);
    axis.resonances.iter().filter(of_peak).map(|resonance| resonance.resonance).collect()
}

pub fn ringing(axis: &Axis, filter: &Filter, walls: &Walls, peak: Option<usize>) -> Result<Ringing, Error> {
    let worst = WorstCase::new(&resonances(axis, peak), &filter.pulses(axis)?)?.with(walls)?;
    Ok(match worst {
        Some(worst) => {
            let (um, visible_from) = (worst.ringing * UM_PER_MM, VISIBLE_SLOPE * worst.wavelength);
            Ringing {
                um,
                shown: round(um),
                speed: worst.speed,
                shift: worst.shift,
                wavelength: worst.wavelength,
                visible_from,
                hard_to_see: um < visible_from,
            }
        }
        None => Ringing {
            um: 0.0,
            shown: None,
            speed: walls.speed,
            shift: 1.0,
            wavelength: 0.0,
            visible_from: 0.0,
            hard_to_see: true,
        },
    })
}

/// No decimal, and two digits above 100: the method does not know more
fn round(um: f64) -> Option<f64> {
    let rounded = if um < 100.0 { um.round() } else { (um / 10.0).round() * 10.0 };
    (um >= RINGING_FLOOR).then_some(rounded)
}

/// The curve of a ruler: the ringing in µm for each value of one setting, the others staying as they are
pub fn ringing_curve(
    axis: &Axis,
    filter: &Filter,
    walls: &Walls,
    peak: Option<usize>,
    varied: Varied,
    values: &[f64],
) -> Result<Vec<f64>, Error> {
    let resonances = resonances(axis, peak);
    let um = |worst: Option<ringing::Worst>| worst.map_or(0.0, |worst| worst.ringing * UM_PER_MM);
    if varied == Varied::Freq {
        let at = |&freq: &f64| {
            let pulses = Filter { freq, ..filter.clone() }.pulses(axis)?;
            Ok(um(WorstCase::new(&resonances, &pulses)?.with(walls)?))
        };
        return values.iter().map(at).collect();
    }
    let worst_case = WorstCase::new(&resonances, &filter.pulses(axis)?)?;
    let at = |&value: &f64| {
        let walls = match varied {
            Varied::Speed => Walls { speed: value, ..*walls },
            Varied::Accel => Walls { accel: value, ..*walls },
            Varied::SquareCornerVelocity | Varied::Freq => Walls { square_corner_velocity: value, ..*walls },
        };
        Ok(um(worst_case.with(&walls)?))
    };
    values.iter().map(at).collect()
}

/// The wall behind a corner in one condition, such as the worst one: its distance to the ideal line in µm, at each
/// distance in mm from the place where the last pulse of the shaper ends
pub fn wall(
    axis: &Axis,
    filter: &Filter,
    walls: &Walls,
    peak: Option<usize>,
    shift: f64,
    distances: &[f64],
) -> Result<Vec<f64>, Error> {
    let mut wall = ringing::wall(&resonances(axis, peak), &filter.pulses(axis)?, walls, shift, distances)?;
    wall.iter_mut().for_each(|distance| *distance *= UM_PER_MM);
    Ok(wall)
}

/// Two ringings in µm that the method cannot tell apart. With the same shaper, at another speed, acceleration or
/// frequency, the model makes the same error on both: they are alike when closer than the floor. Two shapers are alike
/// when both are under the floor, or within a factor
pub fn alike(first: f64, second: f64, same_shaper: bool) -> bool {
    if same_shaper {
        return (first - second).abs() < RINGING_FLOOR;
    }
    first.max(second).max(RINGING_FLOOR) < ALIKE_FACTOR * first.min(second).max(RINGING_FLOOR)
}
