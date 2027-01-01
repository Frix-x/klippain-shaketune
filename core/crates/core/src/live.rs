//! Follows a test while it is recorded, with the same spectrum as the final analysis. The last frame of a measurement
//! is then the spectrum of the result, unless some samples were lost: they are only repaired at the end.

use serde::Serialize;

use crate::compact;
use crate::dsp::numeric::argmax;
use crate::dsp::{Grid, Welch, sample_rate, window_size};
use crate::recording::{Chunk, Subject};

/// State of the measurement being recorded
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Frame {
    pub measurement: String,
    pub subject: Subject,
    /// Duration recorded so far
    pub seconds: f64,
    pub freqs: Grid,
    #[serde(serialize_with = "compact::curve")]
    pub psd: Vec<f64>,
    /// Frequency of the strongest vibrations
    pub peak_freq: f64,
}

struct Current {
    name: String,
    subject: Subject,
    welch: Welch,
    count: usize,
    start_time: f64,
    end_time: f64,
}

pub struct Live {
    max_freq: f64,
    current: Option<Current>,
}

impl Live {
    pub fn new(max_freq: f64) -> Self {
        Self { max_freq, current: None }
    }

    /// Give the next chunk of the recording. A frame is returned once the spectrum of the measurement is known
    pub fn feed(&mut self, chunk: Chunk) -> Option<Frame> {
        match chunk {
            Chunk::Measurement { name, subject, nominal_rate } => {
                // Without a valid rate, the measurement is not followed
                self.current = sample_rate(1, 1.0 / nominal_rate).ok().map(|rate| Current {
                    name,
                    subject,
                    welch: Welch::new(window_size(rate)),
                    count: 0,
                    start_time: 0.0,
                    end_time: 0.0,
                });
                None
            }
            Chunk::Samples(samples) => {
                let current = self.current.as_mut()?;
                let (first, last) = (samples.first()?, samples.last()?);
                if current.count == 0 {
                    current.start_time = first[0];
                }
                current.end_time = last[0];
                current.count += samples.len();
                current.welch.push(&samples);
                current.frame(self.max_freq)
            }
            Chunk::Start(_) | Chunk::Details(_) | Chunk::End => None,
        }
    }
}

impl Current {
    fn frame(&self, max_freq: f64) -> Option<Frame> {
        let seconds = self.end_time - self.start_time;
        let mut spectrum = self.welch.spectrum(sample_rate(self.count, seconds).ok()?)?;
        spectrum.truncate(max_freq);
        Some(Frame {
            measurement: self.name.clone(),
            subject: self.subject,
            seconds,
            peak_freq: spectrum.freqs.value(argmax(&spectrum.sum)),
            freqs: spectrum.freqs,
            psd: spectrum.sum,
        })
    }
}
