use super::{Check, Confidence, Detector, Finding, Input, Severity};
use crate::analyses::Data;

pub(super) static DETECTOR: Detector = Detector { id: "axes_map_differs", check };

/// The test of the sensor found how the accelerometer is mounted: the configuration must say the same. The map that
/// was found is `axes_map` of the result, which is the line to write
fn check(input: &Input) -> Check {
    let Data::AxesMap(data) = input.data else {
        return Check::NotApplicable;
    };
    let configured = [&input.context.sensor, &input.context.test]
        .into_iter()
        .zip(["axes_map", "current_axes_map"])
        .find_map(|(details, name)| details.get(name)?.as_str());
    // Without a map that is sure, or without the one of the configuration, there is nothing to compare
    let (Some(found), Some(configured)) = (&data.axes_map, configured) else {
        return Check::NotApplicable;
    };
    if normalize(found) == normalize(configured) {
        return Check::Clear;
    }
    Check::Found(Finding {
        id: DETECTOR.id,
        severity: Severity::Warning,
        confidence: if data.warnings.is_empty() { Confidence::High } else { Confidence::Medium },
        subject: None,
        values: [].into(),
        marks: Vec::new(),
    })
}

/// "-Z, y,X" and "-z,y,x" are the same map
fn normalize(axes_map: &str) -> String {
    axes_map.to_lowercase().replace(' ', "")
}
