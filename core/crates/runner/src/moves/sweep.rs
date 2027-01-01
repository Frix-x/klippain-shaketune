//! A sweep of frequencies designed for G-code: vibrations whose frequency rises, on top of a slow back-and-forth
//! that spreads them over the belt. It is used by the input shaper and belts tests.
//!
//! The planner of a host makes one move of an acceleration followed by a deceleration of the same size. So above
//! the junction frequency a vibration only uses `+A` and `-A`, and the slow movement comes from halves of unequal
//! lengths: two lines of G-code for each vibration. Below it, the slow acceleration is added to the fast one, as
//! version 7 did everywhere, which needs four lines: there the unequal halves would differ too much.
//!
//! Unequal halves weaken the vibration at its own frequency by `cos(pi * d / 2)`, where `d` is the share of the
//! period moved from one half to the other. `A` is raised to cancel it, so both kinds of movement excite the
//! machine as version 7 did: `fundamental_is_the_one_of_version_7` proves it.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::{Segment, check_range};
use crate::error::Failure;
use crate::machine::MAX_ACCEL;

/// The unequal halves are used when the fast acceleration is this many times the slow one
const JUNCTION: f64 = 2.5;
/// The acceleration has one size for each step of frequency, so that few lines change it
const ACCEL_STEP: f64 = 0.5;
const MAX_SECONDS: f64 = 900.0;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sweep {
    pub min_freq: f64,
    pub max_freq: f64,
    /// Size of the fast acceleration for each Hz
    pub accel_per_hz: f64,
    pub hz_per_sec: f64,
    /// Acceleration and period of the slow back-and-forth. No acceleration: the vibrations stay in place
    pub sweeping_accel: f64,
    pub sweeping_period: f64,
}

impl Sweep {
    pub fn validate(&self) -> Result<(), Failure> {
        check_range("min_freq", self.min_freq, 1.0, 500.0)?;
        check_range("max_freq", self.max_freq, self.min_freq, 500.0)?;
        check_range("accel_per_hz", self.accel_per_hz, 1.0, 1000.0)?;
        check_range("hz_per_sec", self.hz_per_sec, 0.1, 100.0)?;
        check_range("accel_per_hz", self.accel_per_hz * self.max_freq, 1.0, MAX_ACCEL)?;
        check_range("sweeping_accel", self.sweeping_accel, 0.0, 5000.0)?;
        check_range("sweeping_period", self.sweeping_period, 0.1, 10.0)?;
        check_range("hz_per_sec", (self.max_freq - self.min_freq) / self.hz_per_sec, 0.0, MAX_SECONDS)
    }

    /// Speed of the slow movement: from rest to a triangle around zero, whose positions are around the start
    fn slow_speed(&self, time: f64) -> f64 {
        // A first acceleration of this length ends on the triangle that is centred on the start
        let first = self.sweeping_period * std::f64::consts::SQRT_2 / 8.0;
        if time < first {
            return self.sweeping_accel * time;
        }
        let peak = self.sweeping_accel * self.sweeping_period / 4.0;
        let phase = ((time - 2.0 * first) / self.sweeping_period + 0.25).rem_euclid(1.0);
        peak * (4.0 * (phase - 0.5).abs() - 1.0)
    }

    /// Fast acceleration of version 7 at this frequency, in steps
    fn nominal_accel(&self, freq: f64) -> f64 {
        self.accel_per_hz * ((freq / ACCEL_STEP).floor() * ACCEL_STEP + ACCEL_STEP / 2.0)
    }

    /// Acceleration of the unequal halves that vibrates as much as `nominal` with equal ones
    fn raised_accel(&self, nominal: f64) -> f64 {
        let mut accel = nominal;
        for _ in 0..50 {
            accel = nominal / (PI * self.sweeping_accel / (2.0 * accel)).cos();
        }
        accel
    }

    /// The three accelerations of each vibration, with their durations
    fn vibrations(&self) -> Vec<(f64, f64)> {
        let mut pulses = Vec::new();
        let (mut time, mut freq) = (0.0, self.min_freq);
        while freq <= self.max_freq {
            let period = 1.0 / freq;
            let slow_change = self.slow_speed(time + period) - self.slow_speed(time);
            let nominal = self.nominal_accel(freq);
            if nominal > JUNCTION * self.sweeping_accel {
                let accel = self.raised_accel(nominal);
                let moved_share = slow_change / (accel * period);
                let (faster, slower) = ((1.0 + moved_share) / 2.0 * period, (1.0 - moved_share) / 2.0 * period);
                pulses.extend([(accel, faster / 2.0), (-accel, slower), (accel, faster / 2.0)]);
            } else {
                let slow = slow_change / period;
                pulses.extend([
                    (nominal + slow, period / 4.0),
                    (slow - nominal, period / 2.0),
                    (nominal + slow, period / 4.0),
                ]);
            }
            time += period;
            freq += period * self.hz_per_sec;
        }
        pulses
    }

    pub fn segments(&self) -> Vec<Segment> {
        let mut speed = 0.0;
        let mut segments: Vec<Segment> = Vec::new();
        for (accel, seconds) in self.vibrations() {
            segments.push(Segment { start_speed: speed, accel, seconds });
            speed += accel * seconds;
        }
        // The slow movement is not always at rest when the last vibration ends
        if let Some(last) = segments.last().copied()
            && speed.abs() > 1e-9
        {
            let accel = -speed.signum() * last.accel.abs();
            segments.push(Segment { start_speed: speed, accel, seconds: -speed / accel });
        }
        segments
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    const KLIPPER: Sweep = Sweep {
        min_freq: 5.0,
        max_freq: 135.0,
        accel_per_hz: 60.0,
        hz_per_sec: 1.0,
        sweeping_accel: 400.0,
        sweeping_period: 1.2,
    };

    /// Size of the vibration at its own frequency: first Fourier coefficient of the three accelerations of a period
    fn fundamental(pulses: &[(f64, f64)]) -> f64 {
        let period: f64 = pulses.iter().map(|(_, seconds)| seconds).sum();
        let (mut time, mut real, mut imaginary) = (0.0, 0.0, 0.0);
        for (accel, seconds) in pulses {
            let (start, end) = (2.0 * PI * time / period, 2.0 * PI * (time + seconds) / period);
            real += accel * (end.sin() - start.sin());
            imaginary -= accel * (end.cos() - start.cos());
            time += seconds;
        }
        real.hypot(imaginary) / PI
    }

    #[test]
    fn fundamental_is_the_one_of_version_7() {
        let pulses = KLIPPER.vibrations();
        let (mut freq, mut lowest, mut highest, mut sum) = (KLIPPER.min_freq, f64::MAX, 0.0_f64, 0.0);
        for vibration in pulses.chunks(3) {
            // Version 7 accelerates by accel_per_hz * freq one way then the other: a square of 4/pi at its frequency
            let ratio = fundamental(vibration) / (4.0 / PI * KLIPPER.nominal_accel(freq));
            (lowest, highest, sum) = (lowest.min(ratio), highest.max(ratio), sum + ratio);
            freq += KLIPPER.hz_per_sec / freq;
        }
        let mean = sum / (pulses.len() / 3) as f64;
        // Without the raised acceleration, the lowest is 0.81 just above the junction, at 16.5 Hz
        assert!(lowest > 0.999, "lowest {lowest}");
        // The vibrations that hold a turn of the slow movement have more equal halves: they are a bit stronger
        assert!(highest < 1.17 && mean < 1.006, "highest {highest}, mean {mean}");
    }

    #[test]
    fn the_sweep_follows_the_slow_movement_and_ends_at_rest() {
        let segments = KLIPPER.segments();
        let (mut time, mut position, mut farthest) = (0.0, 0.0, 0.0_f64);
        for (index, segment) in segments.iter().enumerate() {
            if index % 3 == 0 && index + 1 < segments.len() {
                assert!((segment.start_speed - KLIPPER.slow_speed(time)).abs() < 1e-6, "at {time} s");
            }
            time += segment.seconds;
            position += segment.distance();
            farthest = farthest.max(position.abs());
        }
        assert!(segments.last().unwrap().end_speed().abs() < 1e-9);
        assert!((time - 130.04).abs() < 0.5, "{time} s");
        assert!(farthest < 19.5, "{farthest} mm");
        assert!(segments.iter().all(|segment| segment.seconds > 0.0 && segment.accel.abs() <= 8200.0));
    }

    #[test]
    fn without_a_slow_movement_the_halves_are_equal() {
        let sweep = Sweep { sweeping_accel: 0.0, ..KLIPPER };
        for vibration in sweep.vibrations().chunks(3) {
            assert_eq!(vibration[0].0, -vibration[1].0);
            assert!((vibration[1].1 - 2.0 * vibration[0].1).abs() < 1e-12);
        }
    }

    #[test]
    fn hostile_values_are_refused() {
        for (name, sweep) in [
            ("min_freq", Sweep { min_freq: f64::NAN, ..KLIPPER }),
            ("min_freq", Sweep { min_freq: 0.0, ..KLIPPER }),
            ("max_freq", Sweep { max_freq: 2.0, ..KLIPPER }),
            ("max_freq", Sweep { max_freq: f64::INFINITY, ..KLIPPER }),
            ("accel_per_hz", Sweep { accel_per_hz: -60.0, ..KLIPPER }),
            ("hz_per_sec", Sweep { hz_per_sec: 0.0, ..KLIPPER }),
            ("hz_per_sec", Sweep { hz_per_sec: 0.1, ..KLIPPER }),
            ("sweeping_accel", Sweep { sweeping_accel: 1e9, ..KLIPPER }),
            ("sweeping_period", Sweep { sweeping_period: 0.0, ..KLIPPER }),
        ] {
            assert_eq!(sweep.validate().unwrap_err().values["name"], name);
        }
    }
}
