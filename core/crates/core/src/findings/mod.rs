//! Automatic detection. One file per detector, and one line for it in `DETECTORS`. The page `docs/issues/<id>.md` of a
//! detector has the sentence shown to the user: a finding only has the values of this sentence.

mod axes_map_differs;
mod motors_not_alike;
mod resonance_at_range_end;
mod rocking_carriage;
mod sensor_axes;
mod two_peaks;
mod wrong_axes_map;

use std::collections::BTreeMap;

use serde::Serialize;

pub use crate::analyses::Confidence;
use crate::analyses::Data;
use crate::recording::Context;

pub static DETECTORS: &[&Detector] = &[
    &resonance_at_range_end::DETECTOR,
    &wrong_axes_map::DETECTOR,
    &two_peaks::DETECTOR,
    &rocking_carriage::DETECTOR,
    &motors_not_alike::DETECTOR,
    &axes_map_differs::DETECTOR,
];

#[derive(Debug)]
pub struct Detector {
    pub id: &'static str,
    pub check: fn(&Input) -> Check,
}

/// What a detector can look at
#[derive(Debug)]
pub struct Input<'a> {
    pub context: &'a Context,
    pub data: &'a Data,
}

#[derive(Debug)]
pub enum Check {
    /// The detector has nothing to say about this test
    NotApplicable,
    Clear,
    Found(Finding),
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// The result must not be used
    Error,
    Warning,
    Info,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Finding {
    pub id: &'static str,
    pub severity: Severity,
    pub confidence: Confidence,
    /// What it is about, when it is not the whole test: an axis of the sensor for example
    pub subject: Option<&'static str>,
    /// Values of the `summary:` line of its page
    pub values: BTreeMap<&'static str, f64>,
    pub marks: Vec<Mark>,
}

/// Where to look on a graph: a range of its horizontal axis
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Mark {
    pub panel: &'static str,
    pub from: f64,
    pub to: f64,
}

/// Findings, and the identifiers of the detectors that could check the result
pub fn run(input: &Input) -> (Vec<Finding>, Vec<&'static str>) {
    let (mut findings, mut checks_run) = (Vec::new(), Vec::new());
    for detector in DETECTORS {
        match (detector.check)(input) {
            Check::NotApplicable => continue,
            Check::Clear => {}
            Check::Found(finding) => findings.push(finding),
        }
        checks_run.push(detector.id);
    }
    (findings, checks_run)
}
