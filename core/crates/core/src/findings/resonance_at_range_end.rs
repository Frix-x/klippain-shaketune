use serde_json::Value;

use super::{Check, Confidence, Detector, Finding, Input, Mark, Severity};
use crate::analyses::Data;

/// Part of the tested range, at its end, where the peak of a resonance is not complete
const END_OF_RANGE: f64 = 0.05;

pub(super) static DETECTOR: Detector = Detector {
    id: "resonance_at_range_end",
    doc: include_str!("../../../../../docs/issues/resonance_at_range_end.md"),
    check,
};

fn check(input: &Input) -> Check {
    // The oldest recordings do not have the settings of the test
    let last_freq = input.context.test.get("max_freq").and_then(Value::as_f64);
    let (Data::InputShaper(data), Some(last_freq)) = (input.data, last_freq) else {
        return Check::NotApplicable;
    };
    let limit = last_freq * (1.0 - END_OF_RANGE);
    if data.main_resonance < limit {
        return Check::Clear;
    }
    Check::Found(Finding {
        id: DETECTOR.id,
        severity: Severity::Warning,
        confidence: Confidence::High,
        values: [("freq", data.main_resonance), ("max_freq", last_freq)].into(),
        marks: vec![Mark { panel: "spectrum", from: limit, to: last_freq }],
    })
}
