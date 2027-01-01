//! Creates the same synthetic recordings as `tools/references.py`
#![allow(dead_code)] // each test file only uses a part of it

use std::f64::consts::TAU;

use miniz_oxide::deflate::core::CompressorOxide;
use miniz_oxide::deflate::stream::deflate;
use miniz_oxide::{MZFlush, MZStatus};
use serde::Deserialize;
use serde_json::{Value, json};
use shaketune_core::recording::{Sample, Subject};

const BLOCK_SIZE: usize = 32; // samples lost together when a message is lost
const LIVE_BATCH: usize = 800; // samples sent together during a test
const START_TIME: f64 = 1234.5;

/// Description of a recording and of its analysis
#[derive(Deserialize)]
pub struct Case {
    pub name: String,
    pub parameters: Value,
    pub recordings: Vec<Description>,
}

#[derive(Clone, Deserialize)]
pub struct Description {
    pub name: String,
    pub subject: Subject,
    pub rate: f64,
    pub test: Option<Test>,
    /// End times and accelerations of the movements, when they are not the ones of a resonance test
    pub segments: Option<Vec<Segment>>,
    /// Frequency, damping ratio and weight
    pub resonances: Vec<[f64; 3]>,
    pub direction: [f64; 3],
    pub gravity: [f64; 3],
    /// Frequency and amplitude
    pub tone: [f64; 2],
    pub noise: f64,
    pub lost: f64,
    pub overflows: u32,
    pub steady_periods: Option<Value>,
    pub seed: u32,
}

/// The cases also used to create the references
pub fn cases() -> Vec<Case> {
    serde_json::from_str(include_str!("../references/cases.json")).unwrap()
}

/// Recording of a sweep along the X axis
pub fn sweep(resonances: &[[f64; 3]]) -> Description {
    let mut description = cases().swap_remove(0).recordings.swap_remove(0);
    description.resonances = resonances.to_vec();
    description.noise = 200.0;
    description
}

#[derive(Clone, Deserialize)]
#[serde(tag = "mode")]
pub enum Test {
    #[serde(rename = "PULSE-ONLY")]
    Pulses(Sweep),
    #[serde(rename = "SWEEPING")]
    Sweeping {
        #[serde(flatten)]
        sweep: Sweep,
        sweeping_accel: f64,
        sweeping_period: f64,
    },
    #[serde(rename = "STATIC")]
    Static { min_freq: f64, accel_per_hz: f64, duration: f64 },
}

#[derive(Clone, Deserialize)]
pub struct Sweep {
    min_freq: f64,
    max_freq: f64,
    accel_per_hz: f64,
    hz_per_sec: f64,
}

/// End time and acceleration of a part of the test
pub type Segment = (f64, f64);

impl Sweep {
    fn segments(&self) -> Vec<Segment> {
        let (mut freq, mut sign, mut time) = (self.min_freq, 1.0, 0.0);
        let mut segments = Vec::new();
        while freq <= self.max_freq + 0.000001 {
            let duration = 0.25 / freq;
            let accel = self.accel_per_hz * freq;
            for direction in [sign, -sign] {
                time += duration;
                segments.push((time, direction * accel));
            }
            freq += 2.0 * duration * self.hz_per_sec;
            sign = -sign;
        }
        segments
    }
}

impl Test {
    fn segments(&self) -> Vec<Segment> {
        match self {
            Test::Pulses(sweep) => sweep.segments(),
            Test::Sweeping { sweep, sweeping_accel, sweeping_period } => {
                add_sweeping(sweep.segments(), *sweeping_accel, *sweeping_period)
            }
            Test::Static { min_freq, accel_per_hz, duration } => {
                let accel = accel_per_hz * min_freq;
                let times = std::iter::successors(Some(0.25 / min_freq), |time| Some(time + 0.25 / min_freq));
                let accels = [accel, -accel, -accel, accel].into_iter().cycle();
                times.take_while(|time| time <= duration).zip(accels).collect()
            }
        }
    }
}

/// Add slow movements to the pulses
fn add_sweeping(pulses: Vec<Segment>, sweeping_accel: f64, period: f64) -> Vec<Segment> {
    let mut accel_fraction = 2f64.sqrt() * 0.125;
    let mut remaining = period * accel_fraction;
    accel_fraction += 0.25;
    let (mut last_time, mut sign) = (0.0, 1.0);
    let mut segments = Vec::new();
    for (end_time, accel) in pulses {
        let mut duration = end_time - last_time;
        while remaining <= duration {
            last_time += remaining;
            segments.push((last_time, accel + sweeping_accel * sign));
            duration -= remaining;
            remaining = period * accel_fraction;
            accel_fraction = 0.5;
            sign = -sign;
        }
        remaining -= duration;
        segments.push((end_time, accel + sweeping_accel * sign));
        last_time = end_time;
    }
    segments
}

/// Mass on a spring, moved with a constant acceleration during each sample
struct Resonance {
    cos: f64,
    sin: f64,
    stiffness: f64,
    damping: f64,
    weight: f64,
    offset: f64,
    velocity: f64,
}

impl Resonance {
    fn new([freq, damping_ratio, weight]: [f64; 3], dt: f64) -> Self {
        let omega = TAU * freq;
        let omega_d = omega * (1.0 - damping_ratio.powi(2)).sqrt();
        let decay = (-damping_ratio * omega * dt).exp();
        Self {
            cos: decay * (omega_d * dt).cos(),
            sin: decay * (omega_d * dt).sin() / omega_d,
            stiffness: omega.powi(2),
            damping: damping_ratio * omega,
            weight,
            offset: 0.0,
            velocity: 0.0,
        }
    }

    fn step(&mut self, accel: f64) -> f64 {
        let rest = -accel / self.stiffness;
        let delta = self.offset - rest;
        let drift = self.velocity + self.damping * delta;
        self.offset = rest + delta * self.cos + drift * self.sin;
        self.velocity = self.velocity * self.cos - (self.damping * self.velocity + self.stiffness * delta) * self.sin;
        self.weight * (-2.0 * self.damping * self.velocity - self.stiffness * self.offset)
    }
}

/// Random numbers between 0 and 1
fn random_numbers(mut seed: u32) -> impl FnMut() -> f64 {
    move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(seed) / 2f64.powi(32)
    }
}

pub fn create_samples(description: &Description) -> Vec<Sample> {
    let segments = description.segments.clone().or(description.test.as_ref().map(Test::segments)).unwrap();
    let mut resonances: Vec<Resonance> =
        description.resonances.iter().map(|&resonance| Resonance::new(resonance, 1.0 / description.rate)).collect();
    let mut noise = random_numbers(description.seed);
    let count = (segments[segments.len() - 1].0 * description.rate) as usize;
    let [tone_freq, tone_amplitude] = description.tone;
    let mut segment = 0;
    let mut samples = Vec::with_capacity(count);
    for index in 0..count {
        let time = index as f64 / description.rate;
        while time >= segments[segment].0 {
            segment += 1;
        }
        let mut accel = segments[segment].1 + tone_amplitude * (TAU * tone_freq * time).sin();
        if !resonances.is_empty() {
            accel = resonances.iter_mut().map(|resonance| resonance.step(accel)).sum();
        }
        let mut axis = |axis: usize| {
            accel * description.direction[axis] + description.gravity[axis] + description.noise * (noise() - 0.5)
        };
        samples.push([START_TIME + time, axis(0), axis(1), axis(2)]);
    }

    let mut losses = random_numbers(description.seed + 1);
    let last_block = (count - 1) / BLOCK_SIZE;
    let is_lost: Vec<bool> =
        (0..=last_block).map(|block| losses() < description.lost && block > 0 && block < last_block).collect();
    let blocks = samples.chunks(BLOCK_SIZE).zip(is_lost).filter(|(_, is_lost)| !is_lost);
    blocks.flat_map(|(block, _)| block.to_vec()).collect()
}

/// A recording in the format of version 8, as it is sent during a test
pub fn write_stream(context: &Value, descriptions: &[Description]) -> Vec<u8> {
    let measurements: Vec<_> =
        descriptions.iter().map(|description| (description, create_samples(description))).collect();
    write_measurements(context, &measurements)
}

/// The same recording, with samples that are not the ones of the descriptions
pub fn write_measurements(context: &Value, measurements: &[(&Description, Vec<Sample>)]) -> Vec<u8> {
    let mut content = Vec::new();
    write_chunk(&mut content, json!({ "chunk": "start", "format": 2, "context": context }), &[]);
    for (description, samples) in measurements {
        let Description { name, subject, rate, .. } = description;
        let header = json!({ "chunk": "measurement", "name": name, "subject": subject, "nominal_rate": rate });
        write_chunk(&mut content, header, &[]);
        let mut compressor = CompressorOxide::default();
        for batch in samples.chunks(LIVE_BATCH) {
            let data = compress_batch(&mut compressor, &encode_samples(batch));
            write_chunk(&mut content, json!({ "chunk": "samples", "count": batch.len() }), &data);
        }
        let sensor = json!({ "overflows": description.overflows });
        let details = json!({ "chunk": "details", "sensor": sensor, "steady_periods": description.steady_periods });
        write_chunk(&mut content, details, &[]);
    }
    write_chunk(&mut content, json!({ "chunk": "end" }), &[]);
    content
}

/// A line that describes the chunk, then its data
pub fn write_chunk(content: &mut Vec<u8>, mut header: Value, data: &[u8]) {
    if !data.is_empty() {
        header["size"] = json!(data.len());
    }
    content.extend(header.to_string().bytes());
    content.push(b'\n');
    content.extend(data);
}

/// The times byte by byte, then the accelerations on each axis
pub fn encode_samples(samples: &[Sample]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for byte in 0..8 {
        bytes.extend(samples.iter().map(|sample| sample[0].to_le_bytes()[byte]));
    }
    for axis in 1..4 {
        samples.iter().for_each(|sample| bytes.extend(sample[axis].to_le_bytes()));
    }
    bytes
}

/// Add data to the compressed stream of a measurement, in a way that lets it be read without waiting for the rest
pub fn compress_batch(compressor: &mut CompressorOxide, data: &[u8]) -> Vec<u8> {
    let mut compressed = vec![0; data.len() + 1024];
    let result = deflate(compressor, data, &mut compressed, MZFlush::Sync);
    assert_eq!((result.status, result.bytes_consumed), (Ok(MZStatus::Ok), data.len()));
    compressed.truncate(result.bytes_written);
    compressed
}

/// A recording in the format of versions 5 to 7
pub fn write_stdata(descriptions: &[Description]) -> Vec<u8> {
    let line = |description: &Description| {
        let mut line = json!({
            "name": description.name,
            "samples": create_samples(description),
            "sensor": { "overflows": description.overflows },
        });
        if let Some(periods) = &description.steady_periods {
            line["steady_periods"] = periods.clone();
        }
        format!("{line}\n")
    };
    compress(&descriptions.iter().map(line).collect::<String>())
}

pub fn compress(text: &str) -> Vec<u8> {
    ruzstd::encoding::compress_to_vec(text.as_bytes(), ruzstd::encoding::CompressionLevel::Fastest)
}
