//! The only error type of the core. Each error has a stable identifier, used to find its message and documentation.

use std::fmt;

use serde_json::{Value, json};

/// Why a recording cannot be read or analyzed
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The content is corrupt, or is not a recording of a known format
    InvalidFile(String),
    /// The recording uses a format or a chunk that only a newer version can read
    NewerFormat(String),
    /// The recording is larger than any real test, so reading it could use all the memory
    TooLarge {
        what: &'static str,
        limit: u64,
    },
    /// The parameters cannot be read, or the named one has an impossible value
    InvalidParameter(String),
    /// The kinematics is unknown, or is not supported by the analysis
    UnsupportedKinematics(String),
    WrongMeasurementCount {
        expected: usize,
        found: usize,
    },
    /// The analysis does not use this kind of measurement
    UnexpectedMeasurement(String),
    /// The test was stopped before its end
    IncompleteTest(String),
    /// No measurement was made for this axis or angle
    MissingMeasurement(String),
    NotEnoughSpeeds,
    /// Some values are infinite, not a number, or too high to be computed
    InvalidSamples,
    /// The times of the samples do not match any existing accelerometer
    InvalidSampleRate,
    TooShort {
        samples: usize,
        needed: usize,
    },
    TooManyLostSamples,
    /// The measurement is empty
    NoSamples(String),
    /// The accelerometer returned the same values for a long time
    StuckSensor(String),
    NoVibration(String),
    /// No sample was received while the toolhead was at constant speed
    NoSteadySamples(String),
    /// The accelerometer did not move on several axes
    NoMovement {
        axes: usize,
    },
}

impl Error {
    pub fn code(&self) -> &'static str {
        match self {
            Error::InvalidFile(_) => "invalid_file",
            Error::NewerFormat(_) => "newer_format",
            Error::TooLarge { .. } => "too_large",
            Error::InvalidParameter(_) => "invalid_parameter",
            Error::UnsupportedKinematics(_) => "unsupported_kinematics",
            Error::WrongMeasurementCount { .. } => "wrong_measurement_count",
            Error::UnexpectedMeasurement(_) => "unexpected_measurement",
            Error::IncompleteTest(_) => "incomplete_test",
            Error::MissingMeasurement(_) => "missing_measurement",
            Error::NotEnoughSpeeds => "not_enough_speeds",
            Error::InvalidSamples => "invalid_samples",
            Error::InvalidSampleRate => "invalid_sample_rate",
            Error::TooShort { .. } => "too_short",
            Error::TooManyLostSamples => "too_many_lost_samples",
            Error::NoSamples(_) => "no_samples",
            Error::StuckSensor(_) => "stuck_sensor",
            Error::NoVibration(_) => "no_vibration",
            Error::NoSteadySamples(_) => "no_steady_samples",
            Error::NoMovement { .. } => "no_movement",
        }
    }

    /// Details of the error as a JSON object, to show it without its English sentence
    pub fn values(&self) -> Value {
        match self {
            Error::InvalidFile(reason) | Error::InvalidParameter(reason) => json!({ "reason": reason }),
            Error::NewerFormat(feature) => json!({ "feature": feature }),
            Error::TooLarge { what, limit } => json!({ "what": what, "limit": limit }),
            Error::UnsupportedKinematics(kinematics) => json!({ "kinematics": kinematics }),
            Error::WrongMeasurementCount { expected, found } => json!({ "expected": expected, "found": found }),
            Error::TooShort { samples, needed } => json!({ "samples": samples, "needed": needed }),
            Error::NoMovement { axes } => json!({ "axes": axes }),
            Error::UnexpectedMeasurement(name)
            | Error::IncompleteTest(name)
            | Error::MissingMeasurement(name)
            | Error::NoSamples(name)
            | Error::StuckSensor(name)
            | Error::NoVibration(name)
            | Error::NoSteadySamples(name) => json!({ "name": name }),
            Error::NotEnoughSpeeds | Error::InvalidSamples | Error::InvalidSampleRate | Error::TooManyLostSamples => {
                json!({})
            }
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::InvalidFile(reason) => write!(f, "the file cannot be read: {reason}"),
            Error::NewerFormat(feature) => {
                write!(f, "the recording was made by a newer version of Shake&Tune ({feature})")
            }
            Error::TooLarge { what, limit } => write!(f, "the recording is too large: more than {limit} {what}"),
            Error::InvalidParameter(reason) => write!(f, "the parameters are not valid: {reason}"),
            Error::UnsupportedKinematics(name) => write!(f, "the {name} kinematics is not supported"),
            Error::WrongMeasurementCount { expected, found } => {
                write!(f, "{expected} measurements are needed, but the recording has {found}")
            }
            Error::UnexpectedMeasurement(name) => write!(f, "the measurement {name} is not made for this analysis"),
            Error::IncompleteTest(name) => write!(f, "the test was stopped before its end during {name}"),
            Error::MissingMeasurement(name) => write!(f, "there is no measurement for {name}"),
            Error::NotEnoughSpeeds => write!(f, "at least two speeds must be measured"),
            Error::InvalidSamples => write!(f, "the recording has impossible acceleration values"),
            Error::InvalidSampleRate => write!(f, "the recording has impossible sample times"),
            Error::TooShort { samples, needed } => {
                write!(f, "the recording is too short: {samples} samples instead of at least {needed}")
            }
            Error::TooManyLostSamples => write!(f, "more than half of the accelerometer samples were lost"),
            Error::NoSamples(name) => write!(f, "the accelerometer did not send any sample during {name}"),
            Error::StuckSensor(name) => write!(f, "the accelerometer stopped measuring during {name}"),
            Error::NoVibration(name) => write!(f, "the accelerometer did not measure any vibration on {name}"),
            Error::NoSteadySamples(name) => write!(f, "no sample was received at constant speed during {name}"),
            Error::NoMovement { axes } => write!(f, "the accelerometer did not move on {axes} axes"),
        }
    }
}

impl std::error::Error for Error {}
