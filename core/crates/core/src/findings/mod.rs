//! Automatic detection. One file per detector, and one line for it in `DETECTORS`. A detector cannot be compiled
//! without its page of documentation, which also has the sentence shown to the user.

mod resonance_at_range_end;

use std::collections::BTreeMap;

use serde::Serialize;

use crate::analyses::Data;
use crate::recording::Context;

pub static DETECTORS: &[&Detector] = &[&resonance_at_range_end::DETECTOR];

#[derive(Debug)]
pub struct Detector {
    pub id: &'static str,
    /// Content of `docs/issues/<id>.md`
    pub doc: &'static str,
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
    /// Values of the sentence of its documentation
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

impl Finding {
    /// The `summary:` line of its documentation, with its values. "{freq:.1}" is the value "freq" with one decimal
    pub fn sentence(&self) -> String {
        let detector = DETECTORS.iter().find(|detector| detector.id == self.id);
        let summary = detector.and_then(|detector| detector.doc.lines().find_map(|line| line.strip_prefix("summary:")));
        let mut sentence = String::new();
        for (index, part) in summary.unwrap_or(self.id).trim().split('{').enumerate() {
            match part.split_once('}') {
                Some((field, text)) if index > 0 => sentence.push_str(&(self.format_value(field) + text)),
                _ => sentence.push_str(part),
            }
        }
        sentence
    }

    fn format_value(&self, field: &str) -> String {
        let (name, decimals) = field.split_once(":.").unwrap_or((field, "0"));
        let value = self.values.get(name).copied().unwrap_or(f64::NAN);
        format!("{value:.*}", decimals.parse().unwrap_or(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_detector_is_documented() {
        for detector in DETECTORS {
            for text in ["title:", "summary:", "## What it means", "## Likely causes", "## Check first", "## Confirm"] {
                assert!(detector.doc.lines().any(|line| line.starts_with(text)), "{}: no \"{text}\"", detector.id);
            }
        }
    }
}
