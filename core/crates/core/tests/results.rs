//! Checks what is stored: format of the result, hosts, findings
#![allow(clippy::unwrap_used, clippy::panic, clippy::print_stdout)]

mod common;

use common::{cases, sweep, write_stream};
use serde_json::{Value, json};
use shaketune_core::findings::DETECTORS;
use shaketune_core::shapers::{KLIPPER, PROBE_DAMPING_RATIO, PROBE_FREQ};
use shaketune_core::{Report, analyze, version};

fn analyze_sweep(context: Value, resonance: f64, parameters: Value) -> Report {
    let content = write_stream(&context, &[sweep(&[[resonance, 0.05, 1.0]])]);
    analyze(&content[..], serde_json::from_value(parameters).unwrap()).unwrap()
}

fn klipper_probe() -> Value {
    let probe = |shaper: &shaketune_core::shapers::ShaperDef| {
        let pulses = (shaper.pulses)(PROBE_FREQ, PROBE_DAMPING_RATIO);
        json!({ "name": shaper.name, "amplitudes": pulses.amplitudes, "times": pulses.times })
    };
    KLIPPER.shapers.iter().map(probe).collect()
}

/// Names and types of the fields of a result, without their values
fn shape(value: &Value) -> Value {
    match value {
        Value::Object(fields) => fields.iter().map(|(name, value)| (name.clone(), shape(value))).collect(),
        Value::Array(items) => items.first().map(shape).into_iter().collect(),
        Value::String(_) => json!("text"),
        Value::Number(_) => json!("number"),
        Value::Bool(_) => json!("boolean"),
        Value::Null => json!("nothing"),
    }
}

#[test]
fn results_have_a_stable_format_and_a_small_size() {
    let mut shapes = serde_json::Map::new();
    for (name, max_size) in [
        ("input_shaper: resonance at the end of the test", 180_000),
        ("belts: weak belt", 20_000),
        ("static_frequency: two measurements", 20_000),
        ("vibrations_profile: healthy motors", 60_000),
        ("axes_map: tilted accelerometer", 150_000),
    ] {
        let case = cases().into_iter().find(|case| case.name == name).unwrap();
        let kind = case.parameters["kind"].as_str().unwrap();
        // With the settings of the test, the result of the input shaper has a finding
        let context = json!({ "host": "kalico", "test": { "max_freq": 133.0 } });
        let content = write_stream(&context, &case.recordings);
        let report = analyze(&content[..], serde_json::from_value(case.parameters.clone()).unwrap()).unwrap();
        let text = serde_json::to_string(&report).unwrap();
        println!("{kind}: {} bytes", text.len());
        assert!(text.len() < max_size, "{kind}: {} bytes", text.len());

        let result: Value = serde_json::from_str(&text).unwrap();
        assert_eq!((&result["schema"], &result["data"]["kind"]), (&json!(version().schemas[kind]), &json!(kind)));
        for (name, value) in case.parameters.as_object().unwrap() {
            assert_eq!(&result["parameters"][name], value, "{name}");
        }
        assert!(result["summary"].as_object().unwrap().values().all(Value::is_number));
        shapes.insert(kind.to_string(), shape(&result));
    }

    // The page and the history read these names: a change must be wanted, and written in the reference
    let expected: Value = serde_json::from_str(include_str!("references/schema.json")).unwrap();
    if Value::Object(shapes.clone()) != expected {
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("schema.json");
        std::fs::write(&path, format!("{:#}\n", Value::Object(shapes))).unwrap();
        panic!(
            "The format of the results has changed. If this is wanted, replace tests/references/schema.json with {}, \
             and increase the schema of the test in SCHEMAS when a field was removed or has another meaning",
            path.display()
        );
    }
}

#[test]
fn the_host_comes_from_the_parameters_or_the_recording() {
    let host = |context: Value, parameters: Value| {
        let data = serde_json::to_value(analyze_sweep(context, 60.0, parameters).data).unwrap();
        (data["host"].as_str().unwrap().to_string(), data["host_verified"] == true)
    };
    let default = json!({ "kind": "input_shaper" });
    assert_eq!(host(json!({}), default.clone()), ("klipper".to_string(), false));
    assert_eq!(host(json!({ "host": "kalico" }), default.clone()), ("kalico".to_string(), false));
    let with_probe = json!({ "host": "klipper", "shapers_probe": klipper_probe() });
    assert_eq!(host(with_probe.clone(), default), ("klipper".to_string(), true));
    let kalico = json!({ "kind": "input_shaper", "host": "kalico" });
    assert_eq!(host(with_probe, kalico), ("kalico".to_string(), false));
}

#[test]
fn a_resonance_at_the_end_of_the_test_is_found() {
    let context = json!({ "test": { "max_freq": 133.0 } });
    let parameters = json!({ "kind": "input_shaper" });

    let report = analyze_sweep(context.clone(), 60.0, parameters.clone());
    assert!(report.checks_run.contains(&"resonance_at_range_end"));
    assert!(report.findings.iter().all(|finding| finding.id != "resonance_at_range_end"));

    let report = analyze_sweep(context, 131.0, parameters.clone());
    let finding = report.findings.iter().find(|finding| finding.id == "resonance_at_range_end").unwrap();
    assert_eq!(finding.marks.len(), 1);
    assert_eq!((finding.marks[0].panel, finding.marks[0].to), ("spectrum", 133.0));
    assert!((finding.marks[0].from - 0.95 * 133.0).abs() < 1e-9, "{}", finding.marks[0].from);
    assert_eq!(finding.values.keys().copied().collect::<Vec<_>>(), ["freq", "max_freq"]);
    assert_eq!(finding.values["max_freq"], 133.0);

    let report = analyze_sweep(json!({}), 131.0, parameters);
    assert!(!report.checks_run.contains(&"resonance_at_range_end"), "the tested range is not known");
}

#[test]
fn every_detector_has_its_page() {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/issues");
    for detector in DETECTORS {
        let name = format!("{}.md", detector.id);
        let page = std::fs::read_to_string(folder.join(&name)).unwrap_or_else(|error| panic!("{name}: {error}"));
        for text in ["title:", "summary:", "## What it means", "## Likely causes", "## Check first", "## Confirm"] {
            assert!(page.lines().any(|line| line.starts_with(text)), "{name}: no \"{text}\"");
        }
    }
}
