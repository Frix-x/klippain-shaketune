//! Input shapers. Each host has its own set: the definitions of its `shaper_defs.py`, and the rules of its
//! `shaper_calibrate.py` to choose one of them. The pulses computed by the host itself, when they are saved in the
//! recording, tell if it has changed its definitions.
//!
//! The formulas come from Klipper and Kalico, by Dmitry Butyugin (GPL-3.0).

mod calibrate;
mod common;
mod kalico;
mod klipper;

use serde::{Deserialize, Serialize};

pub use calibrate::{
    Calibration, Choice, FittedShaper, Reason, Selection, find_best_shaper, find_max_accel, response, shaper_smoothing,
    test_pulses,
};
pub use kalico::SET as KALICO;
pub use klipper::SET as KLIPPER;

/// For each host, the newest definitions first. An older version of a host is one more set with the same host
const SETS: [&ShaperSet; 2] = [&KLIPPER, &KALICO];

/// Frequency and damping ratio of the pulses saved in the recordings
pub const PROBE_FREQ: f64 = 50.0;
pub const PROBE_DAMPING_RATIO: f64 = 0.1;
const PROBE_TOLERANCE: f64 = 1e-9;

/// Pulses of a shaper computed by the host, for `PROBE_FREQ` and `PROBE_DAMPING_RATIO`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Probe {
    pub name: String,
    #[serde(flatten)]
    pub pulses: Pulses,
}

/// Pulses replacing each movement, with their amplitudes and times
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pulses {
    pub amplitudes: Vec<f64>,
    pub times: Vec<f64>,
}

#[derive(Debug)]
pub struct ShaperDef {
    pub name: &'static str,
    /// Lowest frequency to test
    pub min_freq: f64,
    /// Its arguments are the frequency of the shaper and the damping ratio of the printer
    pub pulses: fn(f64, f64) -> Pulses,
}

/// Shapers of a host, and how it chooses one of them
#[derive(Debug)]
pub struct ShaperSet {
    pub host: &'static str,
    pub shapers: &'static [ShaperDef],
    /// Step of the frequencies of the shaper curves, when they are not the ones of the spectrum
    pub response_step: Option<f64>,
    pub rules: SelectionRules,
}

/// Rules that are not the same for all the hosts
#[derive(Debug)]
pub struct SelectionRules {
    /// Additional vibrations accepted to have a lower smoothing, from 0 to 1
    pub vibrations_tolerance: f64,
    /// Any tested frequency with fewer vibrations and a lower smoothing than the best shaper replaces it
    pub prefers_lower_smoothing: bool,
    /// ZV is not recommended when another shaper leaves fewer vibrations
    pub avoids_zv: bool,
}

/// Find the definitions of a host that give the same pulses as the ones it has saved, and true. When there are none, the
/// newest definitions of this host are returned with false. Klipper is used for the unknown hosts
pub fn select(host: Option<&str>, probes: &[Probe]) -> (&'static ShaperSet, bool) {
    let host = host.unwrap_or(KLIPPER.host);
    let mut sets = SETS.into_iter().filter(|set| set.host == host);
    match sets.clone().find(|set| !probes.is_empty() && probes.iter().all(|probe| set.matches(probe))) {
        Some(set) => (set, true),
        None => (sets.next().unwrap_or(&KLIPPER), false),
    }
}

/// The newest definitions of a host. Klipper is used for the unknown hosts
pub fn of_host(host: Option<&str>) -> &'static ShaperSet {
    select(host, &[]).0
}

impl Pulses {
    /// A movement that no shaper changes
    pub fn none() -> Self {
        Self { amplitudes: vec![1.0], times: vec![0.0] }
    }

    /// As the hosts apply them: the amplitudes add up to one, and the times are around their mean, so that a movement
    /// at a constant speed is not changed
    pub fn centered(mut self) -> Self {
        let total: f64 = self.amplitudes.iter().sum();
        self.amplitudes.iter_mut().for_each(|amplitude| *amplitude /= total);
        let shift: f64 = self.amplitudes.iter().zip(&self.times).map(|(amplitude, time)| amplitude * time).sum();
        self.times.iter_mut().for_each(|time| *time -= shift);
        self
    }
}

impl ShaperSet {
    /// Pulses of a shaper of this host, or none when the shaper is not known
    pub fn pulses(&self, name: &str, freq: f64, damping_ratio: f64) -> Option<Pulses> {
        let shaper = self.shapers.iter().find(|shaper| shaper.name == name)?;
        Some((shaper.pulses)(freq, damping_ratio))
    }

    fn matches(&self, probe: &Probe) -> bool {
        let is_close = |ours: &[f64], saved: &[f64]| {
            ours.len() == saved.len() && ours.iter().zip(saved).all(|(a, b)| (a - b).abs() < PROBE_TOLERANCE)
        };
        self.shapers.iter().filter(|shaper| shaper.name == probe.name).any(|shaper| {
            let pulses = (shaper.pulses)(PROBE_FREQ, PROBE_DAMPING_RATIO);
            is_close(&pulses.amplitudes, &probe.pulses.amplitudes) && is_close(&pulses.times, &probe.pulses.times)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probes(set: &ShaperSet) -> Vec<Probe> {
        let pulses = |shaper: &ShaperDef| (shaper.pulses)(PROBE_FREQ, PROBE_DAMPING_RATIO);
        set.shapers.iter().map(|shaper| Probe { name: shaper.name.to_string(), pulses: pulses(shaper) }).collect()
    }

    #[test]
    fn the_pulses_of_the_host_confirm_its_definitions() {
        for set in SETS {
            let (selected, is_verified) = select(Some(set.host), &probes(set));
            assert_eq!((selected.host, is_verified), (set.host, true));
        }
    }

    #[test]
    fn a_host_that_changed_its_definitions_is_not_verified() {
        let (set, is_verified) = select(Some("klipper"), &probes(&KALICO));
        assert_eq!((set.host, is_verified), ("klipper", false));
        let mut unknown_shaper = probes(&KLIPPER);
        unknown_shaper[0].name = "future".to_string();
        assert!(!select(Some("klipper"), &unknown_shaper).1);
    }

    #[test]
    fn klipper_is_used_when_the_host_is_not_known() {
        for host in [None, Some("other"), Some("klipper")] {
            let (set, is_verified) = select(host, &[]);
            assert_eq!((set.host, is_verified), ("klipper", false));
        }
        assert_eq!(select(Some("kalico"), &[]).0.host, "kalico");
    }
}
