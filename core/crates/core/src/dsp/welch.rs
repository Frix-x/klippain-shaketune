//! Power spectrum averaged over overlapping windows, computed as the hosts do it. It is used for all the spectrums:
//! whole measurements, evolution during a measurement, constant speed phases and live view.
//!
//! The method and its settings come from `shaper_calibrate.py` of Klipper, by Dmitry Butyugin (GPL-3.0).

use std::ops::RangeInclusive;
use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

use super::{Grid, Sample};
use crate::Error;

const WINDOW_TIME: f64 = 0.5; // seconds
const KAISER_BETA: f64 = 6.0;
const SAMPLE_RATES: RangeInclusive<f64> = 100.0..=100_000.0; // no known accelerometer is outside of it
const LOW_FREQUENCIES: f64 = 10.0; // Hz, only noise is expected below it

/// Power spectral density of each axis of the accelerometer, and their sum
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrum {
    pub freqs: Grid,
    pub axes: [Vec<f64>; 3],
    pub sum: Vec<f64>,
}

/// Number of samples per second
pub fn sample_rate(intervals: usize, seconds: f64) -> Result<f64, Error> {
    let rate = intervals as f64 / seconds;
    if SAMPLE_RATES.contains(&rate) { Ok(rate) } else { Err(Error::InvalidSampleRate) }
}

/// Number of samples of a window, rounded up to a power of 2
pub fn window_size(sample_rate: f64) -> usize {
    let last_index = (sample_rate * WINDOW_TIME - 1.0) as usize;
    1 << (usize::BITS - last_index.leading_zeros())
}

/// Weights that reduce the start and the end of the samples before their Fourier transform
struct Window {
    weights: Vec<f64>,
    energy: f64,
}

/// Samples are added as they arrive, and the memory used does not grow with the length of the test
pub struct Welch {
    size: usize,
    fft: Arc<dyn RealToComplex<f64>>,
    input: Vec<f64>,
    output: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    window: Window,
    /// Samples that are not in a complete window yet
    pending: Vec<Sample>,
    sums: [Vec<f64>; 3],
    count: usize,
    history: Option<Vec<Vec<f64>>>,
}

impl Welch {
    /// The size is a number of samples, given by [`window_size`]
    pub fn new(size: usize) -> Self {
        let fft = RealFftPlanner::new().plan_fft_forward(size);
        Self {
            size,
            input: fft.make_input_vec(),
            output: fft.make_output_vec(),
            scratch: fft.make_scratch_vec(),
            fft,
            window: Window::new(size),
            pending: Vec::with_capacity(size),
            sums: [0; 3].map(|_| vec![0.0; size / 2 + 1]),
            count: 0,
            history: None,
        }
    }

    /// Also keep the spectrum of each window, to show its evolution
    pub fn with_history(self) -> Self {
        Self { history: Some(Vec::new()), ..self }
    }

    /// Add the next samples of a continuous recording
    pub fn push(&mut self, mut samples: &[Sample]) {
        while !samples.is_empty() {
            let (added, rest) = samples.split_at(samples.len().min(self.size - self.pending.len()));
            self.pending.extend_from_slice(added);
            samples = rest;
            if self.pending.len() == self.size {
                let mut window = std::mem::take(&mut self.pending);
                self.add_window(&window);
                window.drain(..self.size / 2);
                self.pending = window;
            }
        }
    }

    /// Add samples that are not related to the other ones, as joining them would create a step in the signal. When
    /// they are shorter than a window, they are completed with zeros
    pub fn push_separate(&mut self, samples: &[Sample]) {
        let window_size = samples.len().min(self.size);
        if window_size < 2 {
            return;
        }
        for start in (0..=samples.len() - window_size).step_by(window_size / 2) {
            self.add_window(&samples[start..start + window_size]);
        }
    }

    fn add_window(&mut self, samples: &[Sample]) {
        if self.window.weights.len() != samples.len() {
            self.window = Window::new(samples.len());
        }
        let mut total = self.history.as_ref().map(|_| vec![0.0; self.size / 2 + 1]);
        for axis in 0..3 {
            self.transform(samples, axis + 1);
            for (index, value) in self.output.iter().enumerate() {
                // The negative frequencies are added to the positive ones, except at both ends that have no equivalent
                let sides = if index == 0 || index == self.size / 2 { 1.0 } else { 2.0 };
                let power = sides * value.norm_sqr() / self.window.energy;
                self.sums[axis][index] += power;
                if let Some(total) = &mut total {
                    total[index] += power;
                }
            }
        }
        self.count += 1;
        if let (Some(history), Some(total)) = (&mut self.history, total) {
            history.push(total);
        }
    }

    #[expect(clippy::expect_used, reason = "the buffers were made by this Fourier transform, so it cannot fail")]
    fn transform(&mut self, samples: &[Sample], column: usize) {
        // Working around the first value gives an exact zero when the accelerometer always returns the same one
        let first = samples[0][column];
        let mean = samples.iter().map(|sample| sample[column] - first).sum::<f64>() / samples.len() as f64;
        self.input.fill(0.0);
        for ((input, sample), weight) in self.input.iter_mut().zip(samples).zip(&self.window.weights) {
            *input = (sample[column] - first - mean) * weight;
        }
        self.fft.process_with_scratch(&mut self.input, &mut self.output, &mut self.scratch).expect("valid buffers");
    }

    /// Average of the windows received so far, or nothing before the first complete one
    pub fn spectrum(&self, sample_rate: f64) -> Option<Spectrum> {
        if self.count == 0 {
            return None;
        }
        let scale = 1.0 / (sample_rate * self.count as f64);
        let axes = self.sums.each_ref().map(|sums| sums.iter().map(|sum| sum * scale).collect::<Vec<f64>>());
        let sum = (0..axes[0].len()).map(|index| axes[0][index] + axes[1][index] + axes[2][index]).collect();
        let freqs = Grid { start: 0.0, step: 1.0 / (self.size as f64 * (1.0 / sample_rate)), len: self.size / 2 + 1 };
        Some(Spectrum { freqs, axes, sum })
    }

    /// Times of the middle of the windows, and their power spectral density for the three axes together. It is empty
    /// without [`Welch::with_history`]
    pub fn into_history(self, sample_rate: f64) -> (Grid, Vec<Vec<f64>>) {
        let mut history = self.history.unwrap_or_default();
        history.iter_mut().flatten().for_each(|power| *power /= sample_rate);
        let half_window = self.size as f64 / (2.0 * sample_rate);
        (Grid { start: half_window, step: half_window, len: history.len() }, history)
    }
}

impl Spectrum {
    /// Turn the response to an acceleration into the response to a velocity, and remove the low frequency noise
    pub fn normalize_to_frequencies(&mut self) {
        let freqs = self.freqs;
        for psd in self.axes.iter_mut().chain([&mut self.sum]) {
            for (index, power) in psd.iter_mut().enumerate() {
                let freq = freqs.value(index);
                *power /= freq + 0.1;
                if freq < LOW_FREQUENCIES {
                    *power *= (1.0 - (LOW_FREQUENCIES / (freq + 0.1)).powi(2)).exp();
                }
            }
        }
    }

    /// Only keep the frequencies up to this one
    pub fn truncate(&mut self, max_freq: f64) {
        self.freqs.truncate(max_freq);
        self.axes.iter_mut().chain([&mut self.sum]).for_each(|psd| psd.truncate(self.freqs.len));
    }
}

impl Window {
    /// Kaiser window
    fn new(size: usize) -> Self {
        let half = (size.max(2) - 1) as f64 / 2.0;
        let weight = |index: usize| {
            let position = (index as f64 - half) / half;
            bessel_i0(KAISER_BETA * (1.0 - position * position).sqrt()) / bessel_i0(KAISER_BETA)
        };
        let weights: Vec<f64> = (0..size).map(weight).collect();
        Self { energy: weights.iter().map(|weight| weight * weight).sum(), weights }
    }
}

/// Modified Bessel function of order 0, given by its power series
fn bessel_i0(x: f64) -> f64 {
    let (mut term, mut sum, mut k) = (1.0, 1.0, 1.0);
    while term > sum * f64::EPSILON / 4.0 {
        term *= (x / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}
