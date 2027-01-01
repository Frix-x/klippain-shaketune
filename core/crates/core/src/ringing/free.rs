//! Free vibration of the resonances after a braking. Each resonance is the imaginary part of `K B exp(p t)`, with
//! `p = decay + i pulsation`: K holds the shaper and the gain, B the braking. The time 0 is the end of the braking of
//! the first pulse.

use std::f64::consts::PI;

use super::{Resonance, Walls};
use crate::Error;
use crate::shapers::Pulses;

/// Points of the first wave where the ringing is read
const POINTS: usize = 32;

struct Free {
    decay: f64,
    pulsation: f64,
    /// Real and imaginary parts of K
    shaped: [f64; 2],
}

pub(super) struct Vibration {
    resonances: Vec<Free>,
    /// Time of the last pulse of the shaper
    last_pulse: f64,
    /// Period of the strongest resonance
    main_wave: f64,
    shortest_wave: f64,
    /// For each resonance, real and imaginary parts of `K exp(p t)` at each point of the first wave
    first_wave: Vec<[f64; 2]>,
}

impl Vibration {
    pub(super) fn new(resonances: &[Resonance], pulses: &Pulses, shift: f64) -> Result<Self, Error> {
        let invalid = |name: &str| Err(Error::InvalidParameter(name.to_string()));
        if pulses.amplitudes.len() != pulses.times.len() || pulses.times.iter().any(|time| !time.is_finite()) {
            return invalid("pulses");
        }
        let (mut strongest, mut main_wave, mut shortest_wave) = (0.0, 0.0, f64::INFINITY);
        let mut free = Vec::with_capacity(resonances.len());
        for resonance in resonances {
            let Resonance { damping_ratio, gain, .. } = *resonance;
            let freq = resonance.freq * shift;
            if !(freq.is_finite() && freq > 0.0 && gain.is_finite()) || !(0.0..1.0).contains(&damping_ratio) {
                return invalid("resonances");
            }
            let strength = gain.abs() / (freq * freq);
            if strength > strongest || free.is_empty() {
                (strongest, main_wave) = (strength, 1.0 / freq);
            }
            shortest_wave = shortest_wave.min(1.0 / freq);
            let decay = -damping_ratio * 2.0 * PI * freq;
            let pulsation = 2.0 * PI * freq * (1.0 - damping_ratio * damping_ratio).sqrt();
            let (mut real, mut imaginary) = (0.0, 0.0);
            for (amplitude, time) in pulses.amplitudes.iter().zip(&pulses.times) {
                let (sin, cos) = (pulsation * time).sin_cos();
                let weight = amplitude * (-decay * time).exp();
                real += weight * cos;
                imaginary -= weight * sin;
            }
            free.push(Free { decay, pulsation, shaped: [gain * real / pulsation, gain * imaginary / pulsation] });
        }
        let last_pulse = pulses.times.iter().copied().fold(0.0, f64::max);
        let mut first_wave = Vec::with_capacity(free.len() * (POINTS + 1));
        for resonance in &free {
            for point in 0..=POINTS {
                first_wave.push(resonance.at(last_pulse + point as f64 / POINTS as f64 * main_wave, resonance.shaped));
            }
        }
        Ok(Self { resonances: free, last_pulse, main_wave, shortest_wave, first_wave })
    }

    /// Period of the strongest resonance, which is the time between two waves on the wall
    pub(super) fn main_wave(&self) -> f64 {
        self.main_wave
    }

    /// Nothing when there is no resonance
    pub(super) fn shortest_wave(&self) -> Option<f64> {
        self.shortest_wave.is_finite().then_some(self.shortest_wave)
    }

    /// Highest minus lowest point, in mm, of the first wave after the last pulse
    pub(super) fn ringing(&self, walls: &Walls, braking_time: f64) -> f64 {
        if self.resonances.is_empty() {
            return 0.0;
        }
        let (mut highest, mut lowest) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut points = [0.0; POINTS + 1];
        for (resonance, wave) in self.resonances.iter().zip(self.first_wave.chunks(POINTS + 1)) {
            let [real, imaginary] = resonance.braking(walls, braking_time);
            for (point, [wave_real, wave_imaginary]) in points.iter_mut().zip(wave) {
                *point += wave_real * imaginary + wave_imaginary * real;
            }
        }
        for point in points {
            highest = highest.max(point);
            lowest = lowest.min(point);
        }
        highest - lowest
    }

    /// Distance to the ideal line in mm, for a time after the last pulse
    pub(super) fn after(&self, walls: &Walls, braking_time: f64) -> impl Fn(f64) -> f64 {
        let braked: Vec<(&Free, [f64; 2])> = self
            .resonances
            .iter()
            .map(|resonance| {
                let ([k_real, k_imaginary], [b_real, b_imaginary]) =
                    (resonance.shaped, resonance.braking(walls, braking_time));
                let product =
                    [k_real * b_real - k_imaginary * b_imaginary, k_real * b_imaginary + k_imaginary * b_real];
                (resonance, product)
            })
            .collect();
        let last_pulse = self.last_pulse;
        move |time: f64| braked.iter().map(|(resonance, product)| resonance.at(last_pulse + time, *product)[1]).sum()
    }
}

impl Free {
    /// Real and imaginary parts of `value exp(p time)`
    fn at(&self, time: f64, [real, imaginary]: [f64; 2]) -> [f64; 2] {
        let envelope = (self.decay * time).exp();
        let (sin, cos) = (self.pulsation * time).sin_cos();
        let (cos, sin) = (envelope * cos, envelope * sin);
        [real * cos - imaginary * sin, real * sin + imaginary * cos]
    }

    /// `B = accel (exp(p braking_time) - 1) / p + square corner velocity`
    fn braking(&self, walls: &Walls, braking_time: f64) -> [f64; 2] {
        let [x, y] = self.at(braking_time, [1.0, 0.0]);
        let x = x - 1.0;
        let norm = self.decay * self.decay + self.pulsation * self.pulsation;
        [
            walls.accel * (x * self.decay + y * self.pulsation) / norm + walls.square_corner_velocity,
            walls.accel * (y * self.decay - x * self.pulsation) / norm,
        ]
    }
}
