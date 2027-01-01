//! Automatic detection. One file per detector, and one line for it in `DETECTORS`. The page `docs/issues/<id>.md` of a
//! detector has the sentence shown to the user: a finding only has the values of this sentence.

mod resonance_at_range_end;

use std::collections::BTreeMap;

use serde::Serialize;

use crate::analyses::Data;
use crate::recording::Context;

pub static DETECTORS: &[&Detector] = &[&resonance_at_range_end::DETECTOR];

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

/// How sure the observation is. This says nothing about its cause
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    High,
    Medium,
    Low,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Finding {
    pub id: &'static str,
    pub severity: Severity,
    pub confidence: Confidence,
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
