//! The acceleration to print with. The hosts give the highest one that keeps the details sharp with a shaper. Going
//! up to it is always advised. Going down to it costs time: it is advised only when the part shows the difference,
//! which needs the corner error that the simulation of the page measures

use serde::{Deserialize, Serialize};

use super::ringing::{alike, ringing};
use super::{Axis, Filter, Pair};
use crate::Error;
use crate::limits::{ACCEL_CHANGE, ACCEL_STEP, MIN_ADVISED_ACCEL, VISIBLE_CORNER_ERROR};
use crate::ringing::Walls;
use crate::shapers::find_max_accel;

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct AccelQuestion {
    /// Both axes, each with the shaper that it will have. An axis that was not measured is left out
    pub axes: Vec<(Axis, Filter)>,
    /// How the walls are printed today
    pub walls: Walls,
    /// Corner error in µm at the acceleration of today, then at `guide`, when the simulation has measured them
    #[serde(default)]
    pub corner_errors: Option<Pair>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct AccelAdvice {
    pub accel: f64,
    pub reason: AccelReason,
    /// Highest acceleration that keeps the details sharp on both axes, rounded down. It is never under the lowest
    /// advised one
    pub guide: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AccelReason {
    /// X and Y must both be measured
    NotMeasured,
    /// No shaper limits the acceleration
    NoLimit,
    /// The acceleration of today is kept: the guide is too close to be a change, or it is higher without being sharp
    Close,
    /// The details stay sharp up to the guide
    SharpUpTo,
    /// The guide is lower: its corner errors must be measured before an answer
    NeedsCornerErrors,
    /// The details get round above the guide, and the part shows it
    RoundAbove,
    /// The guide is lower, but the part would not show the difference
    NotVisible,
}

const AXES: usize = 2;

pub fn advise_accel(question: &AccelQuestion) -> Result<AccelAdvice, Error> {
    let AccelQuestion { axes, walls, corner_errors } = question;
    let now = walls.accel;
    let mut sharpest = f64::INFINITY;
    for (axis, filter) in axes.iter().filter(|(_, filter)| filter.has_shaper()) {
        sharpest = sharpest.min(find_max_accel(&filter.pulses(axis)?, walls.square_corner_velocity));
    }
    let guide =
        if sharpest.is_finite() { ((sharpest / ACCEL_STEP).floor() * ACCEL_STEP).max(MIN_ADVISED_ACCEL) } else { now };
    let advice = |accel, reason| Ok(AccelAdvice { accel, reason, guide });
    if axes.len() < AXES {
        return advice(now, AccelReason::NotMeasured);
    }
    if sharpest.is_infinite() {
        return advice(now, AccelReason::NoLimit);
    }
    if (guide - now).abs() <= ACCEL_CHANGE * guide || (guide > now && guide > sharpest) {
        return advice(now, AccelReason::Close);
    }
    if guide > now {
        return advice(guide, AccelReason::SharpUpTo);
    }
    let Some(corner_errors) = corner_errors else {
        return advice(now, AccelReason::NeedsCornerErrors);
    };
    let mut is_visible = corner_errors.before - corner_errors.after >= VISIBLE_CORNER_ERROR;
    for (axis, filter) in axes {
        let with = |accel| ringing(axis, filter, &Walls { accel, ..*walls }, None).map(|ringing| ringing.um);
        is_visible |= !alike(with(now)?, with(guide)?, true);
    }
    if is_visible { advice(guide, AccelReason::RoundAbove) } else { advice(now, AccelReason::NotVisible) }
}
