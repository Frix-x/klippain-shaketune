//! The input shapers of an axis: what each one leaves, which ones cannot be ranked, and the one to use

use serde::{Deserialize, Serialize};

use super::ringing::{Ringing, alike, ringing};
use super::{Axis, Filter, NO_SHAPER};
use crate::Error;
use crate::analyses::input_shaper::Purpose;
use crate::dsp::Grid;
use crate::limits::{FILTER_GAIN, MAX_VIBRATIONS, SAME_FILTER_FREQ};
use crate::ringing::Walls;
use crate::shapers::{Pulses, find_max_accel, response, shaper_smoothing, test_pulses};

/// The result of the test of an axis, with the same names: `freqs`, `psd_sum`, `shapers` and `recommendations` too
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct AxisResult {
    #[serde(flatten)]
    pub axis: Axis,
    pub freqs: Grid,
    pub psd_sum: Vec<f64>,
    pub shapers: Vec<TestedShaper>,
    pub recommendations: Vec<Recommended>,
}

/// A shaper at the frequency that the test found for it
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct TestedShaper {
    pub name: String,
    pub freq: f64,
    pub vibrations: f64,
    pub max_accel: f64,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Recommended {
    pub purpose: Purpose,
    pub shaper: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Filters {
    /// The axis without shaper, then every shaper of the test
    pub rows: Vec<FilterRow>,
    /// When several shapers cannot be ranked by their ringing, the one of them that keeps the details sharp at the
    /// highest acceleration
    pub sharpest_of_ties: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FilterRow {
    #[serde(flatten)]
    pub filter: Filter,
    pub ringing: Ringing,
    /// The method cannot tell its ringing from the lowest one
    pub tie: bool,
    pub notes: Vec<FilterNote>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterNote {
    /// The choice of the host
    Advised,
    /// The one of the settings
    Current,
    /// The one that allows the highest acceleration with few vibrations
    Fastest,
}

/// Every shaper with the ringing that it leaves on walls printed in the same way. The shaper of the settings stays as it
/// is, the other ones are as the test advises to write them. `peak`: one peak alone
pub fn list_filters(
    result: &AxisResult,
    current: &Filter,
    walls: &Walls,
    peak: Option<usize>,
) -> Result<Filters, Error> {
    let none = Filter { shaper: NO_SHAPER.to_string(), freq: 0.0, damping_ratio: None };
    let tested = result.shapers.iter().map(|shaper| {
        if shaper.name == current.shaper {
            return current.clone();
        }
        Filter { shaper: shaper.name.clone(), freq: shaper.freq, damping_ratio: None }
    });
    let is = |purposes: &[Purpose], name: &str| {
        result.recommendations.iter().any(|advice| advice.shaper == name && purposes.contains(&advice.purpose))
    };
    let mut rows = Vec::new();
    for filter in [none].into_iter().chain(tested) {
        let notes = [
            (is(&[Purpose::Best, Purpose::LowVibrations], &filter.shaper), FilterNote::Advised),
            (filter.shaper == current.shaper, FilterNote::Current),
            (is(&[Purpose::Performance], &filter.shaper), FilterNote::Fastest),
        ];
        rows.push(FilterRow {
            ringing: ringing(&result.axis, &filter, walls, peak)?,
            tie: false,
            notes: notes.into_iter().filter(|(applies, _)| *applies).map(|(_, note)| note).collect(),
            filter,
        });
    }
    let lowest = rows.iter().map(|row| row.ringing.um).fold(f64::INFINITY, f64::min);
    rows.iter_mut().for_each(|row| row.tie = alike(row.ringing.um, lowest, false));

    let max_accel = |row: &&FilterRow| {
        let tested = result.shapers.iter().find(|shaper| shaper.name == row.filter.shaper);
        tested.map_or(0.0, |shaper| shaper.max_accel)
    };
    let ties: Vec<&FilterRow> = rows.iter().filter(|row| row.tie && row.filter.has_shaper()).collect();
    let sharpest = ties.iter().max_by(|a, b| max_accel(a).total_cmp(&max_accel(b))).filter(|_| ties.len() > 1);
    let sharpest_of_ties = sharpest.map(|row| row.filter.shaper.clone());
    Ok(Filters { rows, sharpest_of_ties })
}

/// Part of the measured vibrations that a shaper leaves, from 0 to 1, as the hosts compute it
pub fn vibrations_left(result: &AxisResult, filter: &Filter) -> Result<f64, Error> {
    if !filter.has_shaper() {
        return Ok(1.0);
    }
    if result.psd_sum.len() != result.freqs.len || result.psd_sum.iter().any(|power| !power.is_finite()) {
        return Err(Error::InvalidParameter("psd_sum".to_string()));
    }
    Ok(test_pulses(&filter.pulses(&result.axis)?, &result.psd_sum, &result.freqs.values()).0)
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FilterAdvice {
    /// The shaper to use. It is the one of the settings when it still fits
    pub filter: Filter,
    pub changed: bool,
    /// Part of the vibrations that the shaper of the settings leaves, from 0 to 1
    pub current_vibrations: f64,
    /// False when the shaper of the settings leaves too many vibrations for this measurement
    pub current_fits: bool,
}

/// A shaper that already works keeps its place: the choice of the host replaces it only when it leaves fewer vibrations
pub fn advise_filter(result: &AxisResult, current: &Filter) -> Result<FilterAdvice, Error> {
    let current_vibrations = vibrations_left(result, current)?;
    let is_near = |shaper: &TestedShaper| (current.freq - shaper.freq).abs() < SAME_FILTER_FREQ;
    let tested = |name: &str| result.shapers.iter().find(|shaper| shaper.name == name);
    let own = tested(&current.shaper).filter(|own| own.vibrations <= MAX_VIBRATIONS && is_near(own));
    let of_host = || {
        let advised = [Purpose::Best, Purpose::LowVibrations];
        let choice = result.recommendations.iter().find(|advice| advised.contains(&advice.purpose));
        choice.and_then(|advice| tested(&advice.shaper))
    };
    let best = own.or_else(of_host).ok_or_else(|| Error::InvalidParameter("recommendations".to_string()))?;

    let keeps = best.name == current.shaper && is_near(best) && current_vibrations <= best.vibrations + FILTER_GAIN;
    let advised = Filter { shaper: best.name.clone(), freq: best.freq, damping_ratio: None };
    Ok(FilterAdvice {
        filter: if keeps { current.clone() } else { advised },
        changed: !keeps,
        current_vibrations,
        current_fits: current_vibrations <= MAX_VIBRATIONS,
    })
}

/// What a shaper does to the movements, whatever the measurement
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ShaperEffect {
    /// As the host applies them: the simulation of the page uses these ones
    #[serde(flatten)]
    pub pulses: Pulses,
    /// Rounding of the path in mm, at the acceleration of the walls
    pub smoothing: f64,
    /// Highest acceleration that keeps the details sharp, as the host computes it. Missing without a shaper
    pub max_accel: Option<f64>,
}

pub fn describe_shaper(axis: &Axis, filter: &Filter, walls: &Walls) -> Result<ShaperEffect, Error> {
    let pulses = filter.pulses(axis)?;
    let is_valid = |value: f64| value.is_finite() && value >= 0.0;
    if !is_valid(walls.accel) || !is_valid(walls.square_corner_velocity) {
        return Err(Error::InvalidParameter("walls".to_string()));
    }
    Ok(ShaperEffect {
        smoothing: shaper_smoothing(&pulses, walls.accel, walls.square_corner_velocity),
        max_accel: filter.has_shaper().then(|| find_max_accel(&pulses, walls.square_corner_velocity)),
        pulses,
    })
}

/// Part of the vibrations that a shaper leaves at each frequency, from 0 to 1
pub fn shaper_response(axis: &Axis, filter: &Filter, freqs: &[f64]) -> Result<Vec<f64>, Error> {
    Ok(response(&filter.pulses(axis)?, freqs))
}
