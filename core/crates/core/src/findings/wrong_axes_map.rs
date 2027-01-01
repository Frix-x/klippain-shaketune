use super::sensor_axes::{NAMES, main_position, tested_axis, wrong_axis};
use super::{Check, Confidence, Detector, Finding, Input, Mark, Severity};
use crate::analyses::Data;

pub(super) static DETECTOR: Detector = Detector { id: "wrong_axes_map", check };

fn check(input: &Input) -> Check {
    let Data::InputShaper(data) = input.data else {
        return Check::NotApplicable;
    };
    let (Some(tested), Some(main)) = (tested_axis(data), main_position(data)) else {
        return Check::NotApplicable;
    };
    let Some((axis, [low_part, main_part])) = wrong_axis(data, tested) else {
        return Check::Clear;
    };
    let freq = data.freqs.value(main);
    Check::Found(Finding {
        id: DETECTOR.id,
        severity: Severity::Warning,
        confidence: Confidence::Medium,
        subject: Some(NAMES[axis]),
        values: [("low_part", low_part), ("main_part", main_part)].into(),
        marks: vec![Mark { panel: "spectrum", from: freq, to: freq }],
    })
}
