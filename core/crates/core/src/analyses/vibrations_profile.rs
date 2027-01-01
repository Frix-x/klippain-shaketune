//! Vibrations of the motors at each speed and in each direction

use serde::{Deserialize, Serialize};

use super::{Summary, check_max_freq, check_spectrum, compute_spectrum, duration, find_kinematics};
use crate::Error;
use crate::compact::{self, Map};
use crate::dsp::numeric::{
    correlation, interp, interp_all, max, mean, min, moving_average_same, moving_average_valid, trapezoid, variance,
};
use crate::dsp::{
    Grid, PeakDetection, Resonance, Spectrum, Welch, Zone, detect_peaks, find_resonance, identify_low_energy_zones,
    sample_rate, window_size,
};
use crate::limits::{NOISY_SPEED_DISTANCE, QUIET_ZONE_MIN_WIDTH};
use crate::recording::{Measurement, Recording, Subject};

const PEAKS_DETECTION_THRESHOLD: f64 = 0.05; // relative to the highest value
const PEAKS_RELATIVE_HEIGHT: f64 = 0.04;
const SPEEDS_VALLEY_DETECTION_THRESHOLD: f64 = 0.7; // lower is more sensitive
const ANGLES_VALLEY_DETECTION_THRESHOLD: f64 = 1.1; // lower is more sensitive
const MIN_MOTOR_RESONANCE: f64 = 30.0; // Hz
const ANGLES_COUNT: usize = 720;
const SPEEDS_PER_MEASURED_SPEED: usize = 6;
const MOTOR_PROFILE_SMOOTHING: usize = 20;
const ENERGY_SMOOTHING: usize = 15;

/// Directions of the detailed profiles, in degrees
const PROFILE_ANGLES: [f64; 4] = [0.0, 45.0, 90.0, 135.0];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Parameters {
    /// Taken from the recording when it is missing
    pub kinematics: Option<String>,
    pub max_freq: f64,
}

impl Default for Parameters {
    fn default() -> Self {
        Self { kinematics: None, max_freq: 1000.0 }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Data {
    /// False when the accelerations are part of the analysis, which increases the energy at high speeds
    pub only_steady_speeds: bool,
    pub speeds: Grid,
    /// Directions of the movements, in degrees
    pub angles: Grid,
    /// Vibration energy for each direction then each speed. It is not stored: `energies_map` makes it again from
    /// `motor_energies`
    #[serde(skip)]
    pub energies: Map,
    /// What was measured in the direction of each motor, which is all that the energies come from
    pub motor_energies: [MotorEnergies; 2],
    /// True when both motors do the same work, on diagonal belts: they are then expected to vibrate in the same way
    pub motors_on_diagonals: bool,
    pub angle_profiles: Vec<AngleProfile>,
    /// Energy in each direction for all the speeds together
    #[serde(serialize_with = "compact::curve")]
    pub angles_energy: Vec<f64>,
    pub speeds_energy: SpeedsEnergy,
    /// Positions in `speeds` of the ones to avoid
    pub speed_peaks: Vec<usize>,
    /// Best speeds, given by their positions in `speeds`
    pub good_speeds: Vec<Zone>,
    /// Ranges of speeds, in mm/s, that are quiet and wide enough to aim at, from the slowest
    pub quiet_speeds: Vec<[f64; 2]>,
    /// Speeds to avoid, in mm/s
    pub noisy_speeds: Vec<f64>,
    /// Best directions, given by their positions in `angles`
    pub good_angles: Vec<Zone>,
    /// Similarity of the vibrations of both motors, in percent
    pub symmetry: f64,
    pub freqs: Grid,
    pub motor_profiles: [MotorProfile; 2],
    #[serde(serialize_with = "compact::curve")]
    pub global_motor_profile: Vec<f64>,
    pub motor_resonance: Option<Resonance>,
    /// True when the strongest vibrations are below the frequencies of the motors, usually because of a too high
    /// acceleration
    pub has_low_frequency_vibrations: bool,
}

/// Energy at each speed in one direction
#[derive(Clone, Debug, Serialize)]
pub struct AngleProfile {
    pub angle: f64,
    #[serde(serialize_with = "compact::curve")]
    pub energies: Vec<f64>,
}

/// Energy at each speed for all the directions together
#[derive(Clone, Debug, Serialize)]
pub struct SpeedsEnergy {
    #[serde(serialize_with = "compact::curve")]
    pub min: Vec<f64>,
    #[serde(serialize_with = "compact::curve")]
    pub max: Vec<f64>,
    #[serde(serialize_with = "compact::curve")]
    pub variance: Vec<f64>,
    /// Low when the energy is low and similar in all the directions
    #[serde(serialize_with = "compact::curve")]
    pub vibration_metric: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MotorProfile {
    pub angle: f64,
    #[serde(serialize_with = "compact::curve")]
    pub psd: Vec<f64>,
}

/// Vibrations measured at a constant speed in one direction
struct SpeedSpectrum {
    angle: f64,
    speed: f64,
    psd: Vec<f64>,
    energy: f64,
}

/// Directions where only one motor is moving, and how the speed of the toolhead is shared between the motors
#[derive(Clone, Copy)]
enum Motors {
    /// One motor for each of the X and Y axes
    Cartesian,
    /// Motors on the diagonals
    CoreXy,
}

impl Motors {
    fn new(kinematics: &str) -> Result<Self, Error> {
        match kinematics {
            "cartesian" | "limited_cartesian" | "corexz" | "limited_corexz" => Ok(Motors::Cartesian),
            "corexy" | "limited_corexy" => Ok(Motors::CoreXy),
            _ => Err(Error::UnsupportedKinematics(kinematics.to_string())),
        }
    }

    fn angles(self) -> [f64; 2] {
        match self {
            Motors::Cartesian => [0.0, 90.0],
            Motors::CoreXy => [45.0, 135.0],
        }
    }

    /// Speeds of the motors when the toolhead moves at 1 mm/s in this direction
    fn speeds(self, angle: f64) -> [f64; 2] {
        let (sin, cos) = angle.to_radians().sin_cos();
        match self {
            Motors::Cartesian => [cos.abs(), sin.abs()],
            Motors::CoreXy => [(cos + sin).abs(), (cos - sin).abs()].map(|speed| speed / 2f64.sqrt()),
        }
    }
}

pub fn compute(recording: &mut Recording, parameters: &Parameters) -> Result<Data, Error> {
    check_max_freq(parameters.max_freq)?;
    let spectra = compute_spectra(recording, parameters.max_freq)?;
    let kinematics = find_kinematics(recording, &parameters.kinematics);
    let motors = Motors::new(kinematics.ok_or(Error::InvalidParameter("kinematics".to_string()))?)?;
    let motor_angles = motors.angles();
    let Spectra { freqs, only_steady_speeds, spectra } = spectra;
    for angle in motor_angles {
        if !spectra.iter().any(|spectrum| spectrum.angle == angle) {
            return Err(Error::MissingMeasurement(angle.to_string()));
        }
    }

    let angles = Grid::between(0.0, 360.0, ANGLES_COUNT);
    let motor_energies = motor_angles.map(|angle| MotorEnergies::new(&spectra, angle));
    let speeds = measured_speeds(&spectra)?;
    let energies = project_energies(&motor_energies, motors, &speeds, &angles);
    let angles_energy = compute_angles_energy(&energies);
    let speeds_energy = compute_speeds_energy(&energies);
    let highest = max(&speeds_energy.vibration_metric);
    if highest <= 0.0 || !highest.is_finite() {
        return Err(Error::NoVibration("all the measurements".to_string()));
    }

    let (motor_profiles, global_motor_profile) =
        compute_motor_profiles(&freqs.values(), &spectra, motor_angles, &angles.values(), &angles_energy);
    let motor_resonance = find_resonance(&global_motor_profile, &freqs.values(), MIN_MOTOR_RESONANCE..=f64::INFINITY);
    let detection = PeakDetection {
        threshold: PEAKS_DETECTION_THRESHOLD * highest,
        relative_height: Some(PEAKS_RELATIVE_HEIGHT),
        window_size: 10,
        vicinity: 10,
    };
    let speed_peaks = detect_peaks(&speeds_energy.vibration_metric, &detection);
    let quiet_speeds = identify_low_energy_zones(&speeds_energy.vibration_metric, SPEEDS_VALLEY_DETECTION_THRESHOLD);
    let deletion_range = (NOISY_SPEED_DISTANCE / speeds.step) as usize;
    let good_speeds = exclude_peaks(quiet_speeds, &speed_peaks, deletion_range);

    Ok(Data {
        only_steady_speeds,
        quiet_speeds: wide_zones(&good_speeds, &speeds),
        noisy_speeds: speed_peaks.iter().map(|&peak| speeds.value(peak)).collect(),
        good_speeds,
        motor_energies,
        motors_on_diagonals: matches!(motors, Motors::CoreXy),
        good_angles: identify_low_energy_zones(&angles_energy, ANGLES_VALLEY_DETECTION_THRESHOLD),
        symmetry: compute_symmetry(&energies, motor_angles),
        has_low_frequency_vibrations: motor_resonance
            .is_some_and(|resonance| max(&global_motor_profile) > global_motor_profile[resonance.index]),
        speeds,
        angle_profiles: PROFILE_ANGLES.map(|angle| describe_angle(angle, &angles, &energies)).to_vec(),
        angles,
        energies: Map::from_rows(&energies),
        angles_energy,
        speeds_energy,
        speed_peaks,
        freqs,
        motor_profiles,
        global_motor_profile,
        motor_resonance,
    })
}

fn describe_angle(angle: f64, angles: &Grid, energies: &[Vec<f64>]) -> AngleProfile {
    let position = angles.values().partition_point(|&known| known < angle);
    AngleProfile { angle, energies: energies[position].clone() }
}

/// Spectrums of all the measurements at the same frequencies
struct Spectra {
    freqs: Grid,
    only_steady_speeds: bool,
    spectra: Vec<SpeedSpectrum>,
}

/// Only the spectrum of each measurement is kept. The common frequencies are the ones of the first measurement
fn compute_spectra(recording: &mut Recording, max_freq: f64) -> Result<Spectra, Error> {
    let mut common_freqs = None;
    let mut only_steady_speeds = true;
    let mut spectra: Vec<SpeedSpectrum> = Vec::new();
    while let Some(measurement) = recording.next_measurement()? {
        let Subject::Speed { angle, speed } = measurement.subject else {
            return Err(Error::UnexpectedMeasurement(measurement.name));
        };
        // A speed that was not measured until its end is left out
        if !measurement.is_complete {
            continue;
        }
        let mut spectrum = match &measurement.steady_periods {
            Some(periods) => compute_steady_spectrum(&measurement, periods)?,
            None => {
                only_steady_speeds = false;
                compute_spectrum(&measurement)?
            }
        };
        spectrum.truncate(max_freq);
        let freqs = spectrum.freqs.values();
        let common_freqs: &Grid = common_freqs.get_or_insert(spectrum.freqs);
        spectra.retain(|other| (other.angle, other.speed) != (angle, speed)); // the last measurement is the good one
        spectra.push(SpeedSpectrum {
            angle,
            speed,
            energy: trapezoid(&spectrum.sum, &freqs),
            psd: interp_all(&common_freqs.values(), &freqs, &spectrum.sum),
        });
    }
    let freqs = common_freqs.ok_or(Error::NotEnoughSpeeds)?;
    Ok(Spectra { freqs, only_steady_speeds, spectra })
}

/// Average spectrum of the constant speed phases
fn compute_steady_spectrum(measurement: &Measurement, periods: &[[f64; 2]]) -> Result<Spectrum, Error> {
    let samples = &measurement.samples;
    let sample_rate = sample_rate(samples.len().saturating_sub(1), duration(samples))?;
    let mut welch = Welch::new(window_size(sample_rate));
    let position = |time: f64| samples.partition_point(|sample| sample[0] < time);
    for &[start_time, end_time] in periods {
        welch.push_separate(samples.get(position(start_time)..position(end_time)).unwrap_or_default());
    }
    let spectrum = welch.spectrum(sample_rate);
    check_spectrum(&measurement.name, spectrum.ok_or_else(|| Error::NoSteadySamples(measurement.name.clone()))?)
}

/// The speeds of the graphs: several ones between each pair of the measured ones
fn measured_speeds(spectra: &[SpeedSpectrum]) -> Result<Grid, Error> {
    let mut measured_speeds: Vec<f64> = spectra.iter().map(|spectrum| spectrum.speed).collect();
    measured_speeds.sort_by(f64::total_cmp);
    measured_speeds.dedup();
    let [slowest, .., fastest] = measured_speeds[..] else {
        return Err(Error::NotEnoughSpeeds);
    };
    Ok(Grid::between(slowest, fastest, measured_speeds.len() * SPEEDS_PER_MEASURED_SPEED))
}

/// Estimate the energy in all the directions from the ones where only one motor is moving: for each angle, the energy
/// at each speed
fn project_energies(curves: &[MotorEnergies; 2], motors: Motors, speeds: &Grid, angles: &Grid) -> Vec<Vec<f64>> {
    let speeds = speeds.values();
    let project = |angle: f64| {
        let motor_speeds = motors.speeds(angle);
        let energy =
            |&speed: &f64| curves.iter().zip(motor_speeds).map(|(curve, factor)| curve.energy(factor * speed)).sum();
        speeds.iter().map(energy).collect()
    };
    angles.values().into_iter().map(project).collect()
}

/// The energies of a result for each direction then each speed, which it does not store
pub fn energies_map(curves: &[MotorEnergies; 2], speeds: &Grid, angles: &Grid) -> Result<Vec<Vec<f64>>, Error> {
    let motors = [Motors::Cartesian, Motors::CoreXy]
        .into_iter()
        .find(|motors| motors.angles() == curves.each_ref().map(|curve| curve.angle));
    let has_curves = curves.iter().all(|curve| !curve.speeds.is_empty() && curve.speeds.len() == curve.energies.len());
    match motors {
        Some(motors) if has_curves => Ok(project_energies(curves, motors, speeds, angles)),
        _ => Err(Error::InvalidParameter("motor_energies".to_string())),
    }
}

/// Energy of a motor at the speeds that were measured in its direction
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotorEnergies {
    /// Direction where only this motor moves, in degrees
    pub angle: f64,
    pub speeds: Vec<f64>,
    pub energies: Vec<f64>,
}

impl MotorEnergies {
    fn new(spectra: &[SpeedSpectrum], angle: f64) -> Self {
        let mut measured: Vec<&SpeedSpectrum> = spectra.iter().filter(|spectrum| spectrum.angle == angle).collect();
        measured.sort_by(|a, b| a.speed.total_cmp(&b.speed));
        Self {
            angle,
            speeds: measured.iter().map(|spectrum| spectrum.speed).collect(),
            energies: measured.iter().map(|spectrum| spectrum.energy).collect(),
        }
    }

    /// The extrapolation can go below zero, which is not possible for an energy
    fn energy(&self, speed: f64) -> f64 {
        extrapolate(speed, &self.speeds, &self.energies).max(0.0)
    }
}

/// Interpolate a curve, and extend both ends with straight lines
fn extrapolate(x: f64, curve_x: &[f64], curve_y: &[f64]) -> f64 {
    let last = curve_x.len() - 1;
    if last == 0 {
        return curve_y[0];
    }
    let line = |from: usize, a: usize, b: usize| {
        curve_y[from] + (x - curve_x[from]) * ((curve_y[b] - curve_y[a]) / (curve_x[b] - curve_x[a]))
    };
    if x < curve_x[0] {
        line(0, 0, 1)
    } else if x > curve_x[last] {
        line(last, last - 1, last)
    } else {
        interp(x, curve_x, curve_y)
    }
}

fn compute_angles_energy(energies: &[Vec<f64>]) -> Vec<f64> {
    const MARGIN: usize = 9;
    let powers: Vec<f64> =
        energies.iter().map(|row| row.iter().sum::<f64>() - (row[0] + row[row.len() - 1]) / 2.0).collect();
    // Repeat both ends as the angles are on a circle, to have a continuous curve once it is smoothed
    let extended = [&powers[powers.len() - MARGIN..], &powers[..], &powers[..MARGIN]].concat();
    let smoothed = moving_average_same(&extended, ENERGY_SMOOTHING);
    smoothed[MARGIN..smoothed.len() - MARGIN].to_vec()
}

fn compute_speeds_energy(energies: &[Vec<f64>]) -> SpeedsEnergy {
    let (mut lowest, mut highest, mut variances) = (Vec::new(), Vec::new(), Vec::new());
    for speed in 0..energies[0].len() {
        let column: Vec<f64> = energies.iter().map(|row| row[speed]).collect();
        lowest.push(min(&column));
        highest.push(max(&column));
        variances.push(variance(&column));
    }
    // Use the same range for the variance as for the maximum, to compare them on the same graph
    let scale = max(&highest) / max(&variances);
    variances.iter_mut().for_each(|variance| *variance *= scale);
    let metric: Vec<f64> = highest.iter().zip(&variances).map(|(highest, variance)| highest * variance).collect();

    SpeedsEnergy {
        min: smooth(&lowest, ENERGY_SMOOTHING),
        max: smooth(&highest, ENERGY_SMOOTHING),
        variance: smooth(&variances, ENERGY_SMOOTHING),
        vibration_metric: smooth(&metric, ENERGY_SMOOTHING),
    }
}

/// Moving average with the first and last values repeated, to avoid wrong values at both ends
fn smooth(values: &[f64], window: usize) -> Vec<f64> {
    let before = window / 2;
    let after = window - 1 - before;
    let padded = [vec![values[0]; before], values.to_vec(), vec![values[values.len() - 1]; after]].concat();
    moving_average_valid(&padded, window)
}

/// Average the spectra of each motor. In the global profile, the motors count according to their energy
fn compute_motor_profiles(
    freqs: &[f64],
    spectra: &[SpeedSpectrum],
    motor_angles: [f64; 2],
    angles: &[f64],
    angles_energy: &[f64],
) -> ([MotorProfile; 2], Vec<f64>) {
    let mut weighted_sum = vec![0.0; freqs.len()];
    let mut total_weight = 0.0;
    let profiles = motor_angles.map(|angle| {
        let mut average = vec![0.0; freqs.len()];
        let mut count = 0;
        for spectrum in spectra.iter().filter(|spectrum| spectrum.angle == angle) {
            average.iter_mut().zip(&spectrum.psd).for_each(|(sum, power)| *sum += power);
            count += 1;
        }
        average.iter_mut().for_each(|power| *power /= count as f64);
        let psd = smooth(&average, MOTOR_PROFILE_SMOOTHING);

        let weight = (interp(angle, angles, angles_energy) * trapezoid(&psd, freqs)).powi(2);
        weighted_sum.iter_mut().zip(&psd).for_each(|(sum, power)| *sum += power * weight);
        total_weight += weight;
        MotorProfile { angle, psd }
    });
    if total_weight != 0.0 {
        weighted_sum.iter_mut().for_each(|power| *power /= total_weight);
    }
    (profiles, weighted_sum)
}

/// Remove the surroundings of the peaks from the zones, which can split them
fn exclude_peaks(zones: Vec<Zone>, peaks: &[usize], deletion_range: usize) -> Vec<Zone> {
    let mut filtered = Vec::new();
    for zone in zones {
        let mut peaks_inside: Vec<usize> =
            peaks.iter().copied().filter(|peak| (zone.start..=zone.end).contains(peak)).collect();
        peaks_inside.sort_unstable();
        peaks_inside.dedup();
        if peaks_inside.is_empty() {
            filtered.push(zone);
            continue;
        }
        let mut start = zone.start;
        for peak in peaks_inside {
            if let Some(end) = peak.checked_sub(deletion_range + 1).filter(|&end| start <= end) {
                filtered.push(Zone { start, end, ..zone });
            }
            start = peak + deletion_range + 1;
        }
        if start <= zone.end {
            filtered.push(Zone { start, ..zone });
        }
    }

    filtered.sort_by_key(|zone| zone.start);
    let mut merged: Vec<Zone> = Vec::new();
    for zone in filtered {
        match merged.last_mut() {
            Some(last) if zone.start <= last.end => {
                last.end = last.end.max(zone.end);
                last.energy = last.energy.min(zone.energy);
            }
            _ => merged.push(zone),
        }
    }
    merged.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    merged
}

/// The zones that are wide enough to aim at, as ranges of speeds from the slowest
fn wide_zones(zones: &[Zone], speeds: &Grid) -> Vec<[f64; 2]> {
    let mut ranges: Vec<[f64; 2]> =
        zones.iter().map(|zone| [speeds.value(zone.start), speeds.value(zone.end)]).collect();
    ranges.retain(|[start, end]| end - start > QUIET_ZONE_MIN_WIDTH);
    ranges.sort_by(|a, b| a[0].total_cmp(&b[0]));
    ranges
}

/// Compare the quarters of the energies on each side of the direction that is between both motors
fn compute_symmetry(energies: &[Vec<f64>], motor_angles: [f64; 2]) -> f64 {
    let count = energies.len();
    let quarter = count / 4;
    let split = (mean(&motor_angles) * (count as f64 / 360.0)) as usize + count;
    // The angles are on a circle, so the quarter before the split can start at the end of the table
    let quarter_from =
        |start: usize| (start..start + quarter).flat_map(|row| &energies[row % count]).copied().collect();
    let (before, after): (Vec<f64>, Vec<f64>) = (quarter_from(split - quarter), quarter_from(split));
    let correlation = correlation(&before, &after);
    (100.0 * correlation.max(0.0).powf(0.75) + 10.0).clamp(0.0, 100.0)
}

impl Data {
    pub fn summary(&self) -> Summary {
        let mut summary = Summary::from([("motors_symmetry", self.symmetry)]);
        if let Some(resonance) = &self.motor_resonance {
            summary.insert("motors_resonance", resonance.freq);
        }
        summary
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::recording::Sample;

    const ZONE: Zone = Zone { start: 0, end: 0, energy: 0.0 };

    #[test]
    fn zones_are_split_around_the_peaks_and_sorted() {
        let zones = vec![
            Zone { start: 10, end: 20, energy: 30.0 },
            Zone { start: 40, end: 60, energy: 10.0 },
            Zone { start: 80, end: 90, energy: 20.0 },
        ];
        let expected = vec![
            Zone { start: 40, end: 46, energy: 10.0 },
            Zone { start: 54, end: 60, energy: 10.0 },
            Zone { start: 80, end: 90, energy: 20.0 },
            Zone { start: 10, end: 20, energy: 30.0 },
        ];
        assert_eq!(exclude_peaks(zones, &[50], 3), expected);
    }

    #[test]
    fn a_zone_can_be_a_single_point() {
        let zone = Zone { start: 99, end: 99, ..ZONE };
        assert_eq!(exclude_peaks(vec![zone], &[50], 3), vec![zone]);
        let around_a_peak = Zone { start: 46, end: 54, ..ZONE };
        let expected = vec![Zone { start: 46, end: 46, ..ZONE }, Zone { start: 54, end: 54, ..ZONE }];
        assert_eq!(exclude_peaks(vec![around_a_peak], &[50], 3), expected);
    }

    #[test]
    fn smoothing_keeps_constant_curves() {
        for window in [15, 20] {
            assert!(smooth(&[2.0; 40], window).iter().all(|value| (value - 2.0).abs() < 1e-12));
            assert_eq!(smooth(&[2.0; 40], window).len(), 40);
        }
    }

    #[test]
    fn a_peak_can_cover_a_whole_zone() {
        assert_eq!(exclude_peaks(vec![Zone { start: 48, end: 52, ..ZONE }], &[50], 3), vec![]);
        assert_eq!(exclude_peaks(vec![Zone { start: 0, end: 3, ..ZONE }], &[1], 5), vec![]);
    }

    #[test]
    fn curves_are_extended_with_straight_lines() {
        let (x, y) = ([1.0, 2.0, 4.0], [10.0, 20.0, 60.0]);
        let values = [0.0, 1.0, 3.0, 5.0].map(|value| extrapolate(value, &x, &y));
        assert_eq!(values, [0.0, 10.0, 40.0, 80.0]);
        assert_eq!(extrapolate(3.0, &x[..1], &y[..1]), 10.0);
    }

    #[test]
    fn only_the_constant_speed_phases_are_analyzed() {
        let steady_periods = vec![[100.5, 102.5], [103.0, 105.0]];
        let sample = |i: usize| -> Sample {
            let time = 100.0 + i as f64 / 3200.0;
            let tone = |freq: f64, amplitude: f64| amplitude * (std::f64::consts::TAU * freq * time).sin();
            let signal = match time {
                _ if (100.5..102.5).contains(&time) => tone(80.0, 300.0),
                _ if (103.0..105.0).contains(&time) => tone(300.0, 200.0),
                _ => 50_000.0,
            };
            [time, signal, 0.0, 9800.0]
        };
        let measurement = Measurement {
            name: String::new(),
            subject: Subject::Unknown,
            samples: (0..17_600).map(sample).collect(),
            steady_periods: None,
            is_complete: true,
        };
        let spectrum = compute_steady_spectrum(&measurement, &steady_periods).unwrap();
        // Each phase is half of the average, and the energy of a sine is half of its squared amplitude
        let energy = spectrum.sum.iter().sum::<f64>() * spectrum.freqs.step;
        let expected = 300.0f64.powi(2) / 4.0 + 200.0f64.powi(2) / 4.0;
        assert!((energy / expected - 1.0).abs() < 0.02, "{energy} instead of {expected}");
        let error = compute_steady_spectrum(&measurement, &[[500.0, 600.0]]).unwrap_err();
        assert_eq!(error.code(), "no_steady_samples");
    }
}
