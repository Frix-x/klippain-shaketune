use super::sensor_axes::{NAMES, VERTICAL, parts, tested_axis, wrong_axis};
use super::{Check, Confidence, Detector, Finding, Input, Mark, Severity};
use crate::analyses::Data;
use crate::limits::ROCKING_PART;

pub(super) static DETECTOR: Detector = Detector { id: "rocking_carriage", check };

/// A second peak that also moves in another direction than the one of the test, as a carriage that turns does. Nothing
/// can be said when the axes map is seen to be wrong
fn check(input: &Input) -> Check {
    let Data::InputShaper(data) = input.data else {
        return Check::NotApplicable;
    };
    let (Some(tested), Some(main)) = (tested_axis(data), data.main_peak) else {
        return Check::NotApplicable;
    };
    if data.effect_peaks.len() < 2 || wrong_axis(data, tested).is_some() {
        return Check::NotApplicable;
    }
    let mut strongest: Option<(usize, usize, f64)> = None;
    for peak in (0..data.effect_peaks.len()).filter(|&peak| peak != main) {
        let parts = parts(data, [data.effect_peaks[peak].index].into_iter());
        for axis in (0..NAMES.len()).filter(|&axis| axis != tested) {
            if strongest.is_none_or(|(_, _, part)| parts[axis] > part) {
                strongest = Some((peak, axis, parts[axis]));
            }
        }
    }
    let Some((peak, axis, part)) = strongest.filter(|(_, _, part)| *part > ROCKING_PART) else {
        return Check::Clear;
    };
    let freq = data.effect_peaks[peak].freq;
    Check::Found(Finding {
        id: DETECTOR.id,
        severity: Severity::Info,
        // Only the sensor test proves which axis of the sensor is the vertical one
        confidence: if axis == VERTICAL { Confidence::Medium } else { Confidence::Low },
        subject: Some(NAMES[axis]),
        values: [("freq", freq), ("part", part)].into(),
        marks: vec![Mark { panel: "spectrum", from: freq, to: freq }],
    })
}
