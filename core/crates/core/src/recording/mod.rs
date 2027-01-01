//! Recordings: what the plugin saved during a test. Every file format is converted to these types, so the rest of
//! the core never sees a file format or the name of a measurement.

mod quality;
mod stream;
mod v1;

use std::io::{BufRead, BufReader, Read};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Error;
pub use crate::dsp::Sample;
use crate::shapers::Probe;
pub use quality::{Quality, Warning, fill_lost_samples, is_stuck};
pub use stream::{Chunk, ChunkReader, FORMAT};

/// The longest test, a sweep from 1 to 300 Hz at 1 Hz per second, is 1.35 million samples with the fastest
/// accelerometer (4500 Hz). Three times more uses 340 MB when it is read from a file of version 7, and 190 MB otherwise
pub const MAX_SAMPLES: usize = 4_000_000;
/// A vibrations profile from 1 to 1000 mm/s with steps of 1 mm/s has 2000 measurements, ten times the usual one
pub const MAX_MEASUREMENTS: usize = 2_000;
/// The usual vibrations profile is 0.1 GB once decompressed, and one up to 500 mm/s with steps of 1 mm/s is 0.6 GB
pub const MAX_DECOMPRESSED_SIZE: u64 = 2 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    X,
    Y,
    Z,
}

/// Belts are named after their diagonal on the CoreXY printers, and after their axis on the CoreXZ ones
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Belt {
    A,
    B,
    X,
    Z,
}

/// What was moving during a measurement
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum Subject {
    Axis(Axis),
    Belt(Belt),
    /// Movements at a constant speed in mm/s, in a direction given in degrees
    Speed {
        angle: f64,
        speed: f64,
    },
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub name: String,
    pub subject: Subject,
    pub samples: Vec<Sample>,
    /// Start and end times of the constant speed phases
    pub steady_periods: Option<Vec<[f64; 2]>>,
    /// False when the recording stops before the end of this measurement
    pub is_complete: bool,
}

/// State of the printer and settings of the test. Everything is missing from the oldest recordings, and the details
/// that are not needed by the analysis are kept as they are
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Context {
    pub shaketune_version: Option<String>,
    /// "klipper" or "kalico"
    pub host: Option<String>,
    /// Pulses of the shapers of the host, to check that its definitions are the ones we know
    pub shapers_probe: Vec<Probe>,
    pub printer: Map<String, Value>,
    pub sensor: Map<String, Value>,
    pub test: Map<String, Value>,
}

/// Details that are only known at the end of a measurement
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Details {
    pub shaketune_version: Option<String>,
    pub printer: Option<Map<String, Value>>,
    pub sensor: Option<Map<String, Value>>,
    pub test: Option<Map<String, Value>>,
    pub steady_periods: Option<Vec<[f64; 2]>>,
}

/// First bytes of the files compressed with Zstandard
const ZSTD_MAGIC: &[u8] = &[0x28, 0xb5, 0x2f, 0xfd];

enum Format<'a> {
    V1(Box<v1::Reader<'a>>),
    Stream(Box<stream::Reader<'a>>),
}

/// Recording read one measurement at a time, as a vibrations profile does not fit in the memory of a small board
pub struct Recording<'a> {
    format: Format<'a>,
    /// The details come from the first measurement read
    pub context: Context,
    pub quality: Quality,
    measurements: usize,
}

impl<'a> Recording<'a> {
    /// Open a recording of any supported format
    pub fn open(content: impl Read + 'a) -> Result<Self, Error> {
        let mut content = BufReader::new(content);
        let is_compressed = content.fill_buf().map_err(invalid_file)?.starts_with(ZSTD_MAGIC);
        let content: Box<dyn BufRead + 'a> = Box::new(content);
        let (format, context) = if is_compressed {
            (Format::V1(Box::new(v1::Reader::open(content)?)), Context::default())
        } else {
            let (reader, context) = stream::Reader::open(content)?;
            (Format::Stream(Box::new(reader)), context)
        };
        Ok(Self { format, context, quality: Quality::default(), measurements: 0 })
    }

    /// Read, check and repair the next measurement
    pub fn next_measurement(&mut self) -> Result<Option<Measurement>, Error> {
        let next = match &mut self.format {
            Format::V1(reader) => reader.next_measurement()?,
            Format::Stream(reader) => reader.next_measurement()?,
        };
        let Some((mut measurement, details)) = next else {
            return Ok(None);
        };
        self.measurements += 1;
        if self.measurements > MAX_MEASUREMENTS {
            return Err(Error::TooLarge { what: "measurements", limit: MAX_MEASUREMENTS as u64 });
        }
        measurement.samples = self.quality.check(&measurement.name, measurement.samples, details.sensor.as_ref())?;
        self.context.complete(details);
        Ok(Some(measurement))
    }

    /// Read the first measurement, for the analyses that need only one. The other ones are only checked
    pub fn single_measurement(&mut self) -> Result<Measurement, Error> {
        let first = self.next_measurement()?.ok_or(Error::WrongMeasurementCount { expected: 1, found: 0 })?;
        while self.next_measurement()?.is_some() {
            self.quality.unused_measurements += 1;
        }
        Ok(first)
    }

    /// The end of the recording is missing. This is only known once all the measurements are read
    pub fn is_truncated(&self) -> bool {
        match &self.format {
            Format::V1(_) => false,
            Format::Stream(reader) => reader.is_truncated(),
        }
    }

    /// Problems of the measurements read so far
    pub fn warnings(&self) -> Vec<Warning> {
        let mut warnings = self.quality.warnings();
        if self.is_truncated() {
            warnings.push(Warning::Truncated);
        }
        warnings
    }
}

impl Context {
    fn complete(&mut self, details: Details) {
        self.shaketune_version = self.shaketune_version.take().or(details.shaketune_version);
        if self.host.is_none() {
            let host = details.printer.as_ref().and_then(|printer| printer.get("host")).and_then(Value::as_str);
            self.host = host.map(str::to_lowercase);
        }
        for (known, new) in
            [(&mut self.printer, details.printer), (&mut self.sensor, details.sensor), (&mut self.test, details.test)]
        {
            if known.is_empty() {
                *known = new.unwrap_or_default();
            }
        }
    }
}

fn invalid_file(error: impl ToString) -> Error {
    Error::InvalidFile(error.to_string())
}
