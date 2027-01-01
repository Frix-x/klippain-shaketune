//! Analysis of the accelerometer recordings made by Shake&Tune.
//!
//! This crate has no access to files, network or clock. Its layers, each one using only the ones before it:
//!
//! 1. [`limits`]: every number that decides something; [`dsp`]: signal processing on plain numbers
//! 2. [`shapers`]: the input shapers of each host; [`ringing`]: what a corner leaves on a wall
//! 3. [`recording`]: what was measured, whatever the format of the file
//! 4. [`analyses`]: one computation per type of test; [`live`]: the spectrum during a test
//! 5. [`findings`]: automatic detection; [`result`]: what is stored, and [`analyze`] that makes it
//! 6. [`decisions`]: the words and the advice that depend on a stored result and on settings

pub mod analyses;
pub mod compact;
pub mod decisions;
pub mod dsp;
mod error;
pub mod findings;
pub mod limits;
pub mod live;
pub mod recording;
pub mod result;
pub mod ringing;
pub mod shapers;

pub use analyses::Parameters;
pub use error::Error;
pub use result::{Report, Version, analyze, analyze_json, version};
