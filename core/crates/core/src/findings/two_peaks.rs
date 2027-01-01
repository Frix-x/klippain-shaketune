use super::{Check, Confidence, Detector, Finding, Input, Mark, Severity};
use crate::analyses::Data;

pub(super) static DETECTOR: Detector = Detector { id: "two_peaks", check };

/// A good axis has one peak: a second one is something else that moves
fn check(input: &Input) -> Check {
    let Data::InputShaper(data) = input.data else {
        return Check::NotApplicable;
    };
    let Some(main) = data.main_peak else {
        return Check::NotApplicable;
    };
    let others =
        || data.effect_peaks.iter().enumerate().filter(|(position, _)| *position != main).map(|(_, peak)| peak);
    let Some(first) = others().next() else {
        return Check::Clear;
    };
    Check::Found(Finding {
        id: DETECTOR.id,
        severity: Severity::Warning,
        confidence: Confidence::Medium,
        subject: None,
        values: [
            ("peaks", data.effect_peaks.len() as f64),
            ("freq", first.freq),
            ("main_freq", data.effect_peaks[main].freq),
        ]
        .into(),
        marks: others().map(|peak| Mark { panel: "spectrum", from: peak.freq, to: peak.freq }).collect(),
    })
}
