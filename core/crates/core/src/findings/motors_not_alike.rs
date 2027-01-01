use super::{Check, Confidence, Detector, Finding, Input, Severity};
use crate::analyses::Data;
use crate::limits::MOTORS_ALIKE;

pub(super) static DETECTOR: Detector = Detector { id: "motors_not_alike", check };

/// The two motors of a printer with diagonal belts do the same work, so they must vibrate in the same way
fn check(input: &Input) -> Check {
    let Data::VibrationsProfile(data) = input.data else {
        return Check::NotApplicable;
    };
    if !data.motors_on_diagonals {
        return Check::NotApplicable;
    }
    if data.symmetry >= MOTORS_ALIKE {
        return Check::Clear;
    }
    Check::Found(Finding {
        id: DETECTOR.id,
        severity: Severity::Warning,
        confidence: Confidence::Medium,
        subject: None,
        values: [("symmetry", data.symmetry)].into(),
        marks: Vec::new(),
    })
}
