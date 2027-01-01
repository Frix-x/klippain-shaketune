//! Checks that a recording is always read or refused, without any panic
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use common::{
    Description, cases, compress, compress_batch, create_samples, encode_samples, sweep, write_chunk, write_stdata,
    write_stream,
};
use miniz_oxide::deflate::core::CompressorOxide;
use serde_json::{Value, json};
use shaketune_core::live::{Frame, Live};
use shaketune_core::recording::{
    Axis, Belt, ChunkReader, MAX_DECOMPRESSED_SIZE, MAX_MEASUREMENTS, MAX_SAMPLES, Measurement, Recording, Subject,
    Warning,
};
use shaketune_core::{Error, Parameters, analyze, analyze_json};

const NEW_FILE: &[u8] = include_bytes!("references/v8.stdata");
const CURRENT_FILE: &[u8] = include_bytes!("references/v7.1.stdata");
const OLD_FILE: &[u8] = include_bytes!("references/v6.stdata");
const START: &str = "{\"chunk\":\"start\",\"format\":2}\n";
const MEASUREMENT: &str =
    "{\"chunk\":\"measurement\",\"name\":\"a\",\"subject\":{\"type\":\"unknown\"},\"nominal_rate\":3200}\n";
const END: &str = "{\"chunk\":\"end\"}\n";

fn read(content: &[u8]) -> Result<Vec<Measurement>, Error> {
    let mut recording = Recording::open(content)?;
    let mut measurements = Vec::new();
    while let Some(measurement) = recording.next_measurement()? {
        measurements.push(measurement);
    }
    Ok(measurements)
}

fn parameters(kind: &str) -> Parameters {
    serde_json::from_value(json!({ "kind": kind })).unwrap()
}

fn error_code(content: &[u8], kind: &str) -> &'static str {
    analyze(content, parameters(kind)).unwrap_err().code()
}

/// Positions of the lines that start the chunks of this kind
fn find_chunks(content: &[u8], kind: &str) -> Vec<usize> {
    let line = format!("{{\"chunk\":\"{kind}\"");
    (0..content.len()).filter(|&position| content[position..].starts_with(line.as_bytes())).collect()
}

/// A Zstandard file made of repeated bytes, which describes a huge content with a few bytes
fn repeat_bytes(parts: &[(u8, usize)]) -> Vec<u8> {
    const BLOCK_SIZE: usize = 1 << 17;
    let mut file = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x38]; // a window of the size of a block, and no checksum
    for (index, &(byte, count)) in parts.iter().enumerate() {
        for start in (0..count).step_by(BLOCK_SIZE) {
            let size = BLOCK_SIZE.min(count - start);
            let is_last = index == parts.len() - 1 && start + size == count;
            let header = (size << 3) | 0b010 | usize::from(is_last);
            file.extend(&header.to_le_bytes()[..3]);
            file.push(byte);
        }
    }
    file
}

/// A recording of version 7, made of one measurement with these samples
fn with_samples(samples: &[[f64; 4]]) -> Vec<u8> {
    compress(&json!({ "name": "axis_X_20261228_120000", "samples": samples }).to_string())
}

/// Vibrations of 50 Hz during this number of samples
fn vibration(count: usize) -> Vec<[f64; 4]> {
    let sample = |i: usize| {
        let time = i as f64 / 3200.0;
        [100.0 + time, 1000.0 * (std::f64::consts::TAU * 50.0 * time).sin(), 0.0, 9800.0]
    };
    (0..count).map(sample).collect()
}

#[test]
fn a_file_written_by_the_plugin_is_read() {
    let mut recording = Recording::open(NEW_FILE).unwrap();
    assert_eq!(recording.context.shaketune_version.as_deref(), Some("v8.0.0"));
    assert_eq!(recording.context.host.as_deref(), Some("kalico"));
    for axis in [Axis::X, Axis::Y] {
        let measurement = recording.next_measurement().unwrap().unwrap();
        assert_eq!(measurement.subject, Subject::Axis(axis));
        let expected = [
            [100.0, 1.5, -2.25, 9806.65],
            [100.0003125, 0.1, 1e-3, -4.0],
            [100.000625, 0.1, 1e-3, -4.0],
            [100.0009375, -1e-9, 2.5e6, 0.0],
        ];
        assert_eq!(measurement.samples, expected);
        assert!(measurement.is_complete);
    }
    assert_eq!(recording.context.test["mode"], "STATIC");
    assert_eq!(recording.next_measurement(), Ok(None));
    assert!(!recording.is_truncated());
    assert_eq!((recording.quality.total, recording.quality.overflows), (8, 2));
}

#[test]
fn all_the_details_are_read() {
    let mut recording = Recording::open(CURRENT_FILE).unwrap();
    let measurement = recording.next_measurement().unwrap().unwrap();
    assert_eq!(measurement.subject, Subject::Belt(Belt::A));
    assert_eq!(measurement.samples, [[100.0, 1.5, -2.25, 9806.65], [100.0003125, 0.1, 1e-3, -4.0]]);
    assert_eq!(measurement.steady_periods, Some(vec![[100.0, 100.1], [100.2, 100.3]]));
    assert_eq!(recording.context.shaketune_version.as_deref(), Some("v7.1.0"));
    assert_eq!(recording.context.printer["limits"]["max_velocity"], 300.0);
    assert_eq!(recording.context.test["mode"], "SWEEPING");
    assert_eq!(recording.next_measurement().unwrap().unwrap().subject, Subject::Belt(Belt::B));
    assert_eq!(recording.next_measurement(), Ok(None));
    assert_eq!((recording.quality.total, recording.quality.overflows), (4, 4));
}

#[test]
fn files_of_previous_versions_are_read() {
    let measurements = read(OLD_FILE).unwrap();
    assert_eq!(measurements.len(), 2);
    assert_eq!(measurements[0].samples.len(), 2);
    assert_eq!(measurements[0].steady_periods, None);
}

#[test]
fn both_formats_give_the_same_measurements() {
    let case = cases().into_iter().find(|case| case.name.starts_with("vibrations_profile")).unwrap();
    let descriptions = &case.recordings[..3];
    let old = read(&write_stdata(descriptions)).unwrap();
    assert_eq!(old, read(&write_stream(&json!({}), descriptions)).unwrap());
    assert_eq!(old.len(), 3);
    assert!(old[0].steady_periods.is_some());
}

#[test]
fn truncated_or_corrupt_old_files_are_refused() {
    for file in [CURRENT_FILE, OLD_FILE] {
        for length in 0..file.len() {
            assert!(matches!(read(&file[..length]), Err(Error::InvalidFile(_))), "{length} bytes");
        }
        for position in 0..file.len() * 8 {
            let mut corrupt = file.to_vec();
            corrupt[position / 8] ^= 1 << (position % 8);
            let _ = read(&corrupt);
        }
    }
}

#[test]
fn invalid_contents_are_refused() {
    for text in [
        "not json",
        "{}",
        r#"{"name": "a"}"#,
        r#"{"name": "a", "samples": null}"#,
        r#"{"name": "a", "samples": [[1, 2, 3]]}"#,
        r#"{"name": "a", "samples": [[1, 2, 3, NaN]]}"#,
        r#"{"name": "a", "samples": [[1, 2, 3, 1e999]]}"#,
        r#"{"name": "a", "samples": [[1, 2, 3, 4]"#,
        r#"{"name": "a", "samples": [], "steady_periods": [[1]]}"#,
    ] {
        assert!(matches!(read(&compress(text)), Err(Error::InvalidFile(_))), "{text}");
    }
    let samples = |count: usize, size: usize| {
        format!("{START}{MEASUREMENT}{{\"chunk\":\"samples\",\"count\":{count},\"size\":{size}}}\n{}", " ".repeat(size))
    };
    for text in [
        "",
        "text",
        "{}\n",
        END,
        "{\"chunk\":\"start\"}\n",
        "{\"chunk\":\"start\",\"format\":1}\n",
        &format!("{START}{{\"chunk\":\"samples\",\"count\":0}}\n"),
        &format!("{START}{{\"chunk\":\"details\",\"size\":-1}}\n"),
        &format!("{START}{{\"count\":0}}\n"),
        &samples(1, 40),       // not compressed data
        &samples(1, 200),      // more data than a sample can need
        &samples(100_000, 40), // less data than the samples can need
    ] {
        assert!(matches!(read(text.as_bytes()), Err(Error::InvalidFile(_))), "{text}");
    }
}

#[test]
fn recordings_of_a_newer_version_are_refused() {
    let unknown_chunk = format!("{START}{{\"chunk\":\"future\",\"required\":true}}\n");
    for text in ["{\"chunk\":\"start\",\"format\":3,\"context\":7}\n", &unknown_chunk] {
        assert!(matches!(read(text.as_bytes()), Err(Error::NewerFormat(_))), "{text}");
    }
}

#[test]
fn unknown_chunks_are_skipped_with_their_data() {
    let description = sweep(&[[60.0, 0.05, 1.0]]);
    let content = write_stream(&json!({}), std::slice::from_ref(&description));
    let mut with_unknown = Vec::new();
    let mut last = 0;
    for position in find_chunks(&content, "samples").into_iter().step_by(50).chain([content.len() - END.len()]) {
        with_unknown.extend(&content[last..position]);
        write_chunk(
            &mut with_unknown,
            json!({ "chunk": "future", "required": false, "value": [1, 2] }),
            END.as_bytes(),
        );
        write_chunk(&mut with_unknown, json!({ "chunk": "other" }), &[]);
        last = position;
    }
    with_unknown.extend(&content[last..]);
    assert_eq!(read(&with_unknown), read(&content));

    // The data of the last chunk is not complete
    let cut = &with_unknown[..with_unknown.len() - END.len() - 3];
    let mut recording = Recording::open(cut).unwrap();
    assert_eq!(recording.next_measurement().unwrap().unwrap().samples, create_samples(&description));
    assert!(recording.is_truncated());
}

#[test]
fn too_large_recordings_are_refused() {
    let too_large = |content: &[u8], kind: &str, what: &str| {
        let error = analyze(content, parameters(kind)).unwrap_err();
        assert_eq!((error.code(), &error.values()["what"]), ("too_large", &json!(what)), "{error}");
    };
    let line_size = 64 * MAX_SAMPLES;

    // A file of a few kB for each of them
    too_large(&repeat_bytes(&[(b' ', line_size + 1), (b'\n', 1)]), "input_shaper", "bytes in a line");
    let lines = [(b' ', line_size - 1), (b'\n', 1)].repeat(MAX_DECOMPRESSED_SIZE as usize / line_size + 1);
    too_large(&repeat_bytes(&lines), "input_shaper", "bytes");
    let samples = format!("{{\"name\":\"a\",\"samples\":[{}[0,0,0,0]]}}", "[0,0,0,0],".repeat(MAX_SAMPLES));
    too_large(&compress(&samples), "input_shaper", "samples in a measurement");

    let huge_chunk = format!("{START}{MEASUREMENT}{{\"chunk\":\"samples\",\"count\":{}}}\n", usize::MAX);
    too_large(huge_chunk.as_bytes(), "input_shaper", "samples in a measurement");
    let mut chunks = format!("{START}{MEASUREMENT}").into_bytes();
    let mut compressor = CompressorOxide::default();
    for _ in 0..3 {
        let batch = vec![[0.0; 4]; MAX_SAMPLES / 2];
        let data = compress_batch(&mut compressor, &encode_samples(&batch));
        write_chunk(&mut chunks, json!({ "chunk": "samples", "count": batch.len() }), &data);
    }
    too_large(&chunks, "input_shaper", "samples in a measurement");

    let measurements = format!("{START}{}{END}", MEASUREMENT.repeat(MAX_MEASUREMENTS + 1));
    too_large(measurements.as_bytes(), "static_frequency", "measurements");
}

#[test]
fn the_host_is_known_from_the_details_of_the_printer() {
    for (content, host) in [(CURRENT_FILE, Some("kalico")), (OLD_FILE, None)] {
        let mut recording = Recording::open(content).unwrap();
        recording.next_measurement().unwrap();
        assert_eq!(recording.context.host.as_deref(), host);
    }
}

#[test]
fn empty_lines_and_unknown_details_are_ignored() {
    let text = "\n{\"name\": \"a\", \"samples\": [[1, 2, 3, 4]], \"future\": {\"b\": 1}}\n \n";
    let measurements = read(&compress(text)).unwrap();
    assert_eq!(measurements.len(), 1);
    assert_eq!(measurements[0].subject, Subject::Unknown);
    assert_eq!(read(&compress("")), Ok(vec![]));
}

#[test]
fn a_stream_cut_anywhere_keeps_its_complete_samples() {
    let case = cases().into_iter().find(|case| case.name.starts_with("axes_map")).unwrap();
    let content = write_stream(&json!({}), &case.recordings[..2]);
    let complete = read(&content).unwrap();
    let first_line = content.iter().position(|&byte| byte == b'\n').unwrap() + 1;
    for length in (first_line..content.len()).step_by(4999) {
        let mut recording = Recording::open(&content[..length]).unwrap();
        for expected in &complete {
            let Some(found) = recording.next_measurement().unwrap() else { break };
            assert_eq!(found.samples, expected.samples[..found.samples.len()]);
            assert!(found.is_complete || found.samples.len() < expected.samples.len(), "{length} bytes");
        }
        assert!(recording.next_measurement().unwrap().is_none() && recording.is_truncated(), "{length} bytes");
        assert_eq!(recording.warnings(), [Warning::Truncated]);
    }
    let mut recording = Recording::open(&content[..]).unwrap();
    while recording.next_measurement().unwrap().is_some() {}
    assert!(!recording.is_truncated() && recording.warnings().is_empty());
}

#[test]
fn a_sweep_stopped_before_its_end_is_refused() {
    let cut = |content: &[u8], percent: usize, kind: &str| error_code(&content[..content.len() * percent / 100], kind);
    let description = sweep(&[[59.4, 0.05, 1.0]]);
    let axis = write_stream(&json!({}), std::slice::from_ref(&description));
    let belt = |belt| Description { subject: Subject::Belt(belt), ..description.clone() };
    let belts = write_stream(&json!({ "printer": { "kinematics": "corexy" } }), &[belt(Belt::A), belt(Belt::B)]);
    for percent in [20, 35, 60, 75, 99] {
        assert_eq!(cut(&axis, percent, "input_shaper"), "incomplete_test", "{percent} %");
        assert_eq!(cut(&belts, percent, "belts"), "incomplete_test", "{percent} %");
    }
    assert!(analyze(&belts[..], parameters("belts")).is_ok());
}

#[test]
fn an_axes_map_cut_during_its_last_movement_is_refused() {
    let recordings = cases().into_iter().find(|case| case.name.starts_with("axes_map")).unwrap().recordings;
    let content = write_stream(&json!({}), &recordings);
    assert_eq!(error_code(&content[..content.len() * 99 / 100], "axes_map"), "incomplete_test");
}

#[test]
fn a_recording_cut_after_its_sweep_is_analyzed_with_a_warning() {
    let content = write_stream(&json!({}), &[sweep(&[[60.0, 0.05, 1.0]])]);
    let report = analyze(&content[..], parameters("input_shaper")).unwrap();
    assert!(!report.truncated && report.warnings.is_empty());
    let report = analyze(&content[..content.len() - END.len()], parameters("input_shaper")).unwrap();
    assert!(report.truncated);
    assert_eq!(report.warnings, [Warning::Truncated]);
}

#[test]
fn the_settings_of_a_sweep_tell_if_it_is_complete() {
    let recording = sweep(&[[60.0, 0.05, 1.0]]);
    let sweep = |hz_per_sec: f64| {
        let test = json!({ "min_freq": 5.0, "max_freq": 133.0, "hz_per_sec": hz_per_sec });
        write_stream(&json!({ "test": test }), std::slice::from_ref(&recording))
    };
    // The synthetic sweep takes 64 seconds
    let content = sweep(2.0);
    assert!(analyze(&content[..], parameters("input_shaper")).is_ok());
    let details = find_chunks(&content, "details")[0];
    let report = analyze(&content[..details], parameters("input_shaper")).unwrap();
    assert_eq!(report.warnings, [Warning::Truncated], "all the samples are there");
    let last_samples = *find_chunks(&content, "samples").last().unwrap();
    assert!(analyze(&content[..last_samples], parameters("input_shaper")).is_ok(), "less than one percent is missing");
    assert_eq!(error_code(&content[..content.len() * 9 / 10], "input_shaper"), "incomplete_test");
    assert_eq!(error_code(&sweep(1.0), "input_shaper"), "incomplete_test", "128 seconds were expected");

    // A test at a single frequency has no sweep
    let test = json!({ "mode": "STATIC", "min_freq": 48.0, "max_freq": 48.0, "hz_per_sec": null });
    let content = write_stream(&json!({ "test": test }), std::slice::from_ref(&recording));
    assert!(analyze(&content[..], parameters("input_shaper")).is_ok());
}

#[test]
fn the_other_analyses_keep_what_was_recorded_before_a_stop() {
    let find = |kind: &str| cases().into_iter().find(|case| case.name.starts_with(kind)).unwrap();
    let case = find("static_frequency");
    let content = write_stream(&json!({}), &case.recordings);
    let report = analyze(&content[..content.len() * 6 / 10], parameters("static_frequency")).unwrap();
    assert!(report.truncated && report.warnings.contains(&Warning::Truncated));

    // The speed that was being measured is left out
    let case = find("vibrations_profile");
    let analyze_motors = |content: &[u8]| {
        let report = analyze(content, serde_json::from_value(case.parameters.clone()).unwrap()).unwrap();
        (serde_json::to_value(&report.data).unwrap(), report.warnings)
    };
    let content = write_stream(&json!({}), &case.recordings);
    let last_measurement = *find_chunks(&content, "measurement").last().unwrap();
    let (data, warnings) = analyze_motors(&content[..(last_measurement + content.len()) / 2]);
    assert_eq!(warnings, [Warning::Truncated]);
    let (expected, warnings) = analyze_motors(&write_stream(&json!({}), &case.recordings[..case.recordings.len() - 1]));
    assert!(warnings.is_empty());
    assert_eq!(data, expected);
}

#[test]
fn unusable_samples_are_refused() {
    let normal = vibration(5000);
    let with = |change: fn(&mut Vec<[f64; 4]>)| {
        let mut samples = normal.clone();
        change(&mut samples);
        with_samples(&samples)
    };
    for (content, code) in [
        (with(|samples| samples[1234][2] = 1e200), "invalid_samples"),
        (with(|samples| samples[1234][2] = 1e19), "invalid_samples"), // too high for the numbers of the result
        (with(|samples| samples.iter_mut().for_each(|sample| sample[0] = 1.0)), "invalid_sample_rate"),
        (with(|samples| samples.reverse()), "invalid_sample_rate"),
        (with(|samples| samples.truncate(2048)), "too_short"),
        (with(|samples| samples.truncate(1)), "invalid_sample_rate"),
        (with(Vec::clear), "no_samples"),
        (with(|samples| drop(samples.drain(200..2900))), "too_many_lost_samples"),
        (with(|samples| samples[4999][0] = 1e18), "stuck_sensor"), // a hole of more than one second
        (with(|samples| samples.iter_mut().for_each(|sample| sample[1] = 0.1)), "stuck_sensor"),
        (compress(""), "wrong_measurement_count"),
    ] {
        assert_eq!(error_code(&content, "input_shaper"), code);
        assert_eq!(error_code(&content, "static_frequency"), code);
    }
    // Constant during less than one second
    let short = with(|samples| {
        samples.truncate(3000);
        samples.iter_mut().for_each(|sample| sample[1] = 0.1);
    });
    assert_eq!(error_code(&short, "input_shaper"), "no_vibration");
}

#[test]
fn recordings_of_another_test_are_refused() {
    let content = with_samples(&vibration(5000));
    assert_eq!(error_code(&content, "belts"), "unexpected_measurement");
    assert_eq!(error_code(&content, "vibrations_profile"), "unexpected_measurement");
    assert_eq!(error_code(&content, "axes_map"), "wrong_measurement_count");

    let find = |kind: &str| cases().into_iter().find(|case| case.name.starts_with(kind)).unwrap().recordings;
    let analyze_part = |kind: &str, count: usize| error_code(&write_stream(&json!({}), &find(kind)[..count]), kind);
    assert_eq!(analyze_part("belts", 1), "wrong_measurement_count");
    assert_eq!(analyze_part("axes_map", 2), "wrong_measurement_count");
    assert_eq!(analyze_part("vibrations_profile", 3), "invalid_parameter");

    let vibrations = |count: usize, kinematics: &str| {
        let content = write_stream(&json!({ "printer": { "kinematics": kinematics } }), &find("vibrations")[..count]);
        error_code(&content, "vibrations_profile")
    };
    let motors = write_stream(&json!({}), &find("vibrations")[..1]);
    assert_eq!(error_code(&motors, "input_shaper"), "unexpected_measurement");
    assert_eq!(vibrations(3, "delta"), "unsupported_kinematics");
    assert_eq!(vibrations(3, "corexy"), "missing_measurement");
    assert_eq!(vibrations(0, "corexy"), "not_enough_speeds");
}

#[test]
fn a_missing_axis_is_reported() {
    let mut recordings = cases().into_iter().find(|case| case.name.starts_with("axes_map")).unwrap().recordings;
    recordings[2].subject = Subject::Axis(Axis::X);
    assert_eq!(error_code(&write_stream(&json!({}), &recordings), "axes_map"), "missing_measurement");
}

#[test]
fn invalid_parameters_are_refused() {
    let content = with_samples(&vibration(5000));
    let analyze = |parameters: Value| analyze_json(&content[..], &parameters.to_string());
    for parameters in [
        json!({ "kind": "unknown" }),
        json!({ "kind": "input_shaper", "max_freq": "200" }),
        json!({ "kind": "input_shaper", "max_freq": 0.0 }),
        json!({ "kind": "input_shaper", "max_freq": -1.0 }),
        json!({ "kind": "input_shaper", "max_freq": 2501.0 }),
        json!({}),
        json!([]),
    ] {
        assert_eq!(analyze(parameters.clone()).unwrap_err().code(), "invalid_parameter", "{parameters}");
    }
    assert_eq!(analyze_json(&content[..], "{").unwrap_err().code(), "invalid_parameter");
}

#[test]
fn unknown_parameters_are_ignored_and_reported() {
    let content = with_samples(&vibration(5000));
    let analyze = |parameters: Value| analyze_json(&content[..], &parameters.to_string()).unwrap();
    let report = analyze(json!({ "kind": "input_shaper", "max_freq": 150, "new_option": 1, "max_fre": 100 }));
    assert_eq!(report.unknown_parameters, ["max_fre", "new_option"]);
    assert_eq!(serde_json::to_value(&report.parameters).unwrap()["max_freq"], 150.0);
    let known = json!({ "kind": "input_shaper", "max_freq": 150, "square_corner_velocity": 5, "host": "kalico" });
    assert!(analyze(known).unknown_parameters.is_empty());
}

#[test]
fn the_last_live_frame_is_the_spectrum_of_the_result() {
    let description = sweep(&[[60.0, 0.05, 1.0]]);
    let content = write_stream(&json!({}), std::slice::from_ref(&description));
    let mut live = Live::new(200.0);
    let frames: Vec<Frame> = ChunkReader::new(&content[..]).filter_map(|chunk| live.feed(chunk.unwrap())).collect();
    let batches = create_samples(&description).len().div_ceil(800);
    assert_eq!(frames.len(), batches - 2, "one frame per batch, once there is a complete window");
    let last = frames.last().unwrap();
    assert_eq!(last.subject, Subject::Axis(Axis::X));
    assert!((last.peak_freq - 60.0).abs() < 2.0, "{}", last.peak_freq);
    let samples = create_samples(&description).len() as f64;
    assert!((frames[0].seconds - 2399.0 / 3200.0).abs() < 1e-9, "{}", frames[0].seconds);
    assert!((last.seconds - (samples - 1.0) / 3200.0).abs() < 1e-9, "{}", last.seconds);

    let report = analyze(&content[..], parameters("static_frequency")).unwrap();
    let data = serde_json::to_value(&report.data).unwrap();
    assert_eq!(serde_json::to_value(last.freqs).unwrap(), data["freqs"]);

    // The input shaper analysis then normalizes the spectrum to the frequencies
    let report = analyze(&content[..], parameters("input_shaper")).unwrap();
    let data = serde_json::to_value(&report.data).unwrap();
    for (index, power) in last.psd.iter().enumerate().skip(20) {
        let normalized = data["psd_sum"][index].as_f64().unwrap();
        assert!((power / (last.freqs.value(index) + 0.1) / normalized - 1.0).abs() < 1e-6);
    }
}
