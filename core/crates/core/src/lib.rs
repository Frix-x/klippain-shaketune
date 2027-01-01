//! Analysis of the accelerometer recordings made by Shake&Tune.
//!
//! This crate has no access to files, network or clock. Its layers, each one using only the ones before it:
//!
//! 1. [`dsp`]: signal processing on plain numbers; [`shapers`]: the input shapers of each host
//! 2. [`recording`]: what was measured, whatever the format of the file
//! 3. [`analyses`]: one computation per type of test; [`live`]: the spectrum during a test
//! 4. [`findings`]: automatic detection; [`result`]: what is stored, and [`analyze`] that makes it

pub mod analyses;
pub mod compact;
pub mod dsp;
mod error;
pub mod findings;
pub mod live;
pub mod recording;
pub mod result;
pub mod shapers;

pub use analyses::Parameters;
pub use error::Error;
pub use result::{Report, Version, analyze, analyze_json, version};
