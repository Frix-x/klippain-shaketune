//! Orientation of the accelerometer, from the movements along each axis of the printer

use serde::{Deserialize, Serialize};

use super::{Summary, duration};
use crate::Error;
use crate::compact;
use crate::dsp::numeric::{argmax, max, mean, median, min, moving_average_same};
use crate::dsp::{Grid, sample_rate};
use crate::recording::{Axis, Measurement, Recording, Subject};

type Vector = [f64; 3];
type Matrix = [Vector; 3];

const AXES: [&str; 3] = ["x", "y", "z"];
/// An axis with a lower confidence did not move, if its velocity is also low
const NOISE_CONFIDENCE: f64 = 0.3;
const MIN_CONFIDENCE: f64 = 0.5;
const MAX_ANGLE_ERROR: f64 = 15.0; // degrees
const EXPECTED_GRAVITY: std::ops::RangeInclusive<f64> = 9810.0 * (1.0 - 0.2)..=9810.0 * (1.0 + 0.2); // mm/s²
const MAX_NOISE: f64 = 0.3; // relative to the acceleration of the test
const HIGH_NOISE: f64 = 350.0; // mm/s²
const TOO_HIGH_NOISE: f64 = 700.0; // mm/s²
const FILTER_CUTOFF: f64 = 25.0; // Hz, to remove the resonances of the printer but keep its movements
const CURVES_STEP: usize = 8; // only a part of the filtered samples is needed to draw them
const NOISE_WINDOW_TIME: f64 = 0.01; // seconds

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Parameters {
    /// Acceleration of the movements in mm/s², to know if the noise is too high
    pub accel: Option<f64>,
    /// Value in the config of the printer, already applied by the host to the samples
    pub current_axes_map: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Data {
    /// Value for the config of the printer, such as "-x, z, y". Missing when the same axis was detected several times
    pub axes_map: Option<String>,
    /// Movements along the X, Y and Z axes of the printer
    pub movements: [Movement; 3],
    /// Position of the axis that did not move, on the printers that move their bed. It is deduced from the other ones
    pub extrapolated_axis: Option<usize>,
    /// Orientation of the accelerometer. Missing when the directions of the movements are all the same
    pub rotation_matrix: Option<Matrix>,
    /// Roll, pitch and yaw in degrees
    pub euler_angles: Option<Vector>,
    pub gravity: f64,
    pub noise_level: f64,
    pub noise: NoiseClass,
    pub warnings: Vec<Warning>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseClass {
    Normal,
    High,
    TooHigh,
}

#[derive(Clone, Debug, Serialize)]
pub struct Movement {
    /// Closest axis of the accelerometer
    pub detected_direction: Vector,
    pub measured_direction: Vector,
    /// Angle between the detected and the measured directions, in degrees
    pub angle_error: f64,
    pub confidence: f64,
    /// Velocities with the highest magnitude, with their signs
    pub peak_velocities: Vector,
    pub peak_times: Vector,
    pub gravity: f64,
    pub noise_level: f64,
    /// Times of the curves
    pub times: Grid,
    pub accelerations: AxesCurves,
    pub velocities: AxesCurves,
}

#[derive(Clone, Debug, Serialize)]
pub struct AxesCurves {
    #[serde(serialize_with = "compact::curve")]
    pub x: Vec<f64>,
    #[serde(serialize_with = "compact::curve")]
    pub y: Vec<f64>,
    #[serde(serialize_with = "compact::curve")]
    pub z: Vec<f64>,
}

impl AxesCurves {
    fn new(curves: &[Vec<f64>; 3]) -> Self {
        let [x, y, z] = curves.each_ref().map(|curve| curve.iter().copied().step_by(CURVES_STEP).collect());
        Self { x, y, z }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Warning {
    /// The same axis of the accelerometer was detected several times, so the result cannot be used
    DuplicateAxis,
    /// This orientation does not exist, so an axis of the printer is probably reversed
    MirroredOrientation,
    LowConfidence,
    HighAngleError,
    UnusualGravity,
    HighNoise,
}

pub fn compute(recording: &mut Recording, parameters: &Parameters) -> Result<Data, Error> {
    let configured_axes = parameters.current_axes_map.as_deref().and_then(parse_axes_map);
    let mut found = [None, None, None];
    let mut count = 0;
    while let Some(measurement) = recording.next_measurement()? {
        let position = match measurement.subject {
            Subject::Axis(Axis::X) => 0,
            Subject::Axis(Axis::Y) => 1,
            Subject::Axis(Axis::Z) => 2,
            _ => return Err(Error::UnexpectedMeasurement(measurement.name)),
        };
        if !measurement.is_complete {
            return Err(Error::IncompleteTest(measurement.name));
        }
        found[position] = Some(analyze_movement(&measurement, configured_axes.as_ref())?);
        count += 1;
    }
    if count != 3 {
        return Err(Error::WrongMeasurementCount { expected: 3, found: count });
    }
    let [Some(x), Some(y), Some(z)] = found else {
        return Err(Error::MissingMeasurement("each axis".to_string()));
    };
    let mut movements = [x, y, z];

    let extrapolated_axis = find_motionless_axis(&movements)?;
    if let Some(axis) = extrapolated_axis {
        extrapolate_axis(&mut movements, axis);
    }
    let rotation_matrix = closest_rotation(&movements.each_ref().map(|movement| movement.measured_direction));
    let gravity = mean(&movements.each_ref().map(|movement| movement.gravity));
    let noise_level = mean(&movements.each_ref().map(|movement| movement.noise_level));

    Ok(Data {
        axes_map: format_axes_map(&movements),
        warnings: find_warnings(&movements, gravity, noise_level, parameters.accel),
        movements,
        extrapolated_axis,
        rotation_matrix,
        euler_angles: rotation_matrix.as_ref().map(euler_angles),
        gravity,
        noise_level,
        noise: match noise_level {
            level if level <= HIGH_NOISE => NoiseClass::Normal,
            level if level <= TOO_HIGH_NOISE => NoiseClass::High,
            _ => NoiseClass::TooHigh,
        },
    })
}

/// For each axis given by the host, the axis of the accelerometer that is used and its sign. Missing when there is
/// nothing to convert, or when the text is not valid
fn parse_axes_map(axes_map: &str) -> Option<[(usize, f64); 3]> {
    let normalized = axes_map.trim().to_lowercase().replace(' ', "");
    if normalized == "x,y,z" {
        return None;
    }
    let mut axes = Vec::new();
    for part in normalized.split(',') {
        let name = part.trim_start_matches('-');
        let axis = AXES.iter().position(|axis| *axis == name)?;
        axes.push((axis, if part.starts_with('-') { -1.0 } else { 1.0 }));
    }
    axes.try_into().ok()
}

fn analyze_movement(measurement: &Measurement, configured_axes: Option<&[(usize, f64); 3]>) -> Result<Movement, Error> {
    let samples = &measurement.samples;
    let sample_rate = sample_rate(samples.len(), duration(samples))?;
    let filter_window = ((sample_rate / FILTER_CUTOFF / 2.0) as usize | 1).max(3);
    let noise_window = ((sample_rate * NOISE_WINDOW_TIME) as usize).max(5) | 1;
    let needed = filter_window.max(noise_window);
    if samples.len() < needed {
        return Err(Error::TooShort { samples: samples.len(), needed });
    }

    let times: Vec<f64> = samples.iter().map(|sample| sample[0]).collect();
    let mut raw = [1, 2, 3].map(|axis| samples.iter().map(|sample| sample[axis]).collect::<Vec<f64>>());
    if let Some(axes) = configured_axes {
        // Find the original values of the accelerometer, before the host applied its axes_map
        let mut original = [0; 3].map(|_| vec![0.0; samples.len()]);
        for (values, &(axis, sign)) in raw.iter().zip(axes) {
            original[axis].iter_mut().zip(values).for_each(|(sum, value)| *sum += sign * value);
        }
        raw = original;
    }

    let gravity = raw.each_ref().map(|values| median(values));
    for (values, gravity) in raw.iter_mut().zip(gravity) {
        values.iter_mut().for_each(|value| *value -= gravity);
    }
    let noise_level = mean(&raw.each_ref().map(|values| estimate_noise(values, noise_window)));

    let accelerations = raw.map(|values| {
        // Two moving averages are close to a second order low-pass filter
        moving_average_same(&moving_average_same(&values, filter_window), filter_window)
    });
    let velocities = accelerations.each_ref().map(|values| integrate(values, &times));
    let peaks = velocities.each_ref().map(|velocity| {
        let is_forward = max(velocity).abs() >= min(velocity).abs();
        let signed: Vec<f64> = velocity.iter().map(|&value| if is_forward { value } else { -value }).collect();
        argmax(&signed)
    });
    let peak_velocities = [0, 1, 2].map(|axis| velocities[axis][peaks[axis]]);
    let gravity = norm(&gravity);
    if !(gravity + noise_level + norm(&peak_velocities)).is_finite() {
        return Err(Error::InvalidSamples);
    }

    let magnitudes = peak_velocities.map(f64::abs);
    let axis = argmax(&magnitudes);
    let mut detected_direction = [0.0; 3];
    detected_direction[axis] = if peak_velocities[axis] > 0.0 { 1.0 } else { -1.0 };
    let speed = norm(&peak_velocities);
    let measured_direction = if speed > 0.0 { peak_velocities.map(|velocity| velocity / speed) } else { [0.0; 3] };

    let mut sorted = magnitudes;
    sorted.sort_by(|a, b| b.total_cmp(a));
    let confidence = if sorted[1] > 0.0 { ((sorted[0] / sorted[1] - 1.0) / 4.0).clamp(0.0, 1.0) } else { 1.0 };

    Ok(Movement {
        angle_error: dot(&measured_direction, &detected_direction).clamp(-1.0, 1.0).acos().to_degrees(),
        detected_direction,
        measured_direction,
        confidence,
        peak_velocities,
        peak_times: peaks.map(|position| times[position]),
        gravity,
        noise_level,
        times: Grid {
            start: times[0],
            step: duration(samples) / (samples.len() - 1) as f64 * CURVES_STEP as f64,
            len: samples.len().div_ceil(CURVES_STEP),
        },
        accelerations: AxesCurves::new(&accelerations),
        velocities: AxesCurves::new(&velocities),
    })
}

/// Estimate the high frequency noise from its median deviation, which ignores the movements
fn estimate_noise(values: &[f64], window: usize) -> f64 {
    let smoothed = moving_average_same(values, window);
    let noise: Vec<f64> = values.iter().zip(smoothed).map(|(value, smoothed)| value - smoothed).collect();
    let center = median(&noise);
    let deviations: Vec<f64> = noise.iter().map(|value| (value - center).abs()).collect();
    1.4826 * median(&deviations)
}

/// Compute the velocity from the acceleration, knowing that it is zero at the start and at the end
fn integrate(accelerations: &[f64], times: &[f64]) -> Vec<f64> {
    let mut velocity = 0.0;
    let mut velocities = vec![0.0];
    for (accel, time) in accelerations.windows(2).zip(times.windows(2)) {
        velocity += (accel[0] + accel[1]) / 2.0 * (time[1] - time[0]);
        velocities.push(velocity);
    }
    let drift = Grid::between(0.0, velocity, velocities.len());
    velocities.iter().zip(drift.values()).map(|(velocity, drift)| velocity - drift).collect()
}

/// Find the axis without any movement of the accelerometer, as some printers move their bed instead
fn find_motionless_axis(movements: &[Movement; 3]) -> Result<Option<usize>, Error> {
    let speeds = movements.each_ref().map(|movement| max(&movement.peak_velocities.map(f64::abs)));
    let min_speed = max(&speeds) / 4.0;
    let motionless: Vec<usize> =
        (0..3).filter(|&axis| movements[axis].confidence < NOISE_CONFIDENCE && speeds[axis] < min_speed).collect();
    match motionless[..] {
        [] => Ok(None),
        [axis] => Ok(Some(axis)),
        _ => Err(Error::NoMovement { axes: motionless.len() }),
    }
}

/// Deduce the direction of an axis from the two other ones, as they are perpendicular
fn extrapolate_axis(movements: &mut [Movement; 3], axis: usize) {
    let next = movements[(axis + 1) % 3].detected_direction;
    let after_next = movements[(axis + 2) % 3].detected_direction;
    let direction = cross(&next, &after_next);
    let movement = &mut movements[axis];
    movement.detected_direction = direction;
    movement.measured_direction = direction;
    movement.confidence = 0.0;
    movement.angle_error = 0.0;
}

fn main_axis(direction: &Vector) -> usize {
    argmax(&direction.map(f64::abs))
}

fn has_duplicate_axis(movements: &[Movement; 3]) -> bool {
    let [x, y, z] = movements.each_ref().map(|movement| main_axis(&movement.detected_direction));
    x == y || y == z || x == z
}

fn format_axes_map(movements: &[Movement; 3]) -> Option<String> {
    if has_duplicate_axis(movements) {
        return None;
    }
    let axes = movements.each_ref().map(|movement| {
        let axis = main_axis(&movement.detected_direction);
        let sign = if movement.detected_direction[axis] > 0.0 { "" } else { "-" };
        format!("{sign}{}", AXES[axis])
    });
    Some(axes.join(", "))
}

fn find_warnings(movements: &[Movement; 3], gravity: f64, noise_level: f64, accel: Option<f64>) -> Vec<Warning> {
    let confidence = mean(&movements.each_ref().map(|movement| movement.confidence));
    let angle_error = max(&movements.each_ref().map(|movement| movement.angle_error));
    let [x, y, z] = movements.each_ref().map(|movement| movement.detected_direction);
    let is_noisy = accel.is_some_and(|accel| accel != 0.0 && noise_level > accel * MAX_NOISE);
    let checks = [
        (has_duplicate_axis(movements), Warning::DuplicateAxis),
        (dot(&cross(&x, &y), &z) < 0.0, Warning::MirroredOrientation),
        (confidence < MIN_CONFIDENCE, Warning::LowConfidence),
        (angle_error > MAX_ANGLE_ERROR, Warning::HighAngleError),
        (!EXPECTED_GRAVITY.contains(&gravity), Warning::UnusualGravity),
        (is_noisy, Warning::HighNoise),
    ];
    checks.into_iter().filter(|(failed, _)| *failed).map(|(_, warning)| warning).collect()
}

fn dot(a: &Vector, b: &Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(vector: &Vector) -> f64 {
    dot(vector, vector).sqrt()
}

fn cross(a: &Vector, b: &Vector) -> Vector {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(vector: &Vector) -> Option<Vector> {
    let length = norm(vector);
    (length > 1e-6).then(|| vector.map(|value| value / length))
}

/// Find the rotation closest to a matrix that is not exactly one because of the noise. This is the result of a singular
/// value decomposition: two directions are enough, as the third one is perpendicular to them in a rotation
fn closest_rotation(matrix: &Matrix) -> Option<Matrix> {
    let [v1, v2] = main_directions(matrix);
    let apply = |vector: &Vector| matrix.each_ref().map(|row| dot(row, vector));
    let u1 = normalize(&apply(&v1))?;
    let u2 = normalize(&apply(&v2))?;
    let (u3, v3) = (cross(&u1, &u2), cross(&v1, &v2));
    let mut rotation = [[0.0; 3]; 3];
    for (row, values) in rotation.iter_mut().enumerate() {
        for (column, value) in values.iter_mut().enumerate() {
            *value = u1[row] * v1[column] + u2[row] * v2[column] + u3[row] * v3[column];
        }
    }
    Some(rotation)
}

/// Directions that the matrix lengthens the most, which are the eigenvectors of its product with its transpose. They
/// are found with the Jacobi method
fn main_directions(matrix: &Matrix) -> [Vector; 2] {
    let column = |index: usize| matrix.each_ref().map(|row| row[index]);
    let mut product = [0, 1, 2].map(|i| [0, 1, 2].map(|j| dot(&column(i), &column(j))));
    let mut vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..20 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let (sin, cos) = (0.5 * (2.0 * product[p][q]).atan2(product[p][p] - product[q][q])).sin_cos();
            let rotate = |a: f64, b: f64| (cos * a + sin * b, cos * b - sin * a);
            for row in &mut product {
                (row[p], row[q]) = rotate(row[p], row[q]);
            }
            for index in 0..3 {
                (product[p][index], product[q][index]) = rotate(product[p][index], product[q][index]);
                (vectors[p][index], vectors[q][index]) = rotate(vectors[p][index], vectors[q][index]);
            }
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| product[b][b].total_cmp(&product[a][a]));
    [vectors[order[0]], vectors[order[1]]]
}

/// Roll, pitch and yaw in degrees, for rotations around X, then Y, then Z
fn euler_angles(rotation: &Matrix) -> Vector {
    let [x, y, z] = rotation;
    let horizontal = z[1].hypot(z[2]);
    let pitch = (-z[0]).atan2(horizontal);
    let (roll, yaw) = if horizontal > 1e-6 {
        (z[1].atan2(z[2]), y[0].atan2(x[0]))
    } else {
        ((-y[2]).atan2(y[1]), 0.0) // roll and yaw are around the same axis when the pitch is 90 degrees
    };
    [roll, pitch, yaw].map(f64::to_degrees)
}

impl Data {
    pub fn summary(&self) -> Summary {
        Summary::from([("noise_level", self.noise_level), ("gravity", self.gravity)])
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn axes_map_is_parsed_only_when_it_changes_something() {
        assert_eq!(parse_axes_map(" -Y, x,Z "), Some([(1, -1.0), (0, 1.0), (2, 1.0)]));
        for text in ["x, y, z", "", "x,y", "x,y,z,x", "a,b,c"] {
            assert_eq!(parse_axes_map(text), None, "{text}");
        }
    }

    #[test]
    fn a_rotation_is_its_own_closest_rotation() {
        let (sin, cos) = 0.3f64.sin_cos();
        let rotation = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]];
        let found = closest_rotation(&rotation).unwrap();
        for (found, expected) in found.iter().flatten().zip(rotation.iter().flatten()) {
            assert!((found - expected).abs() < 1e-14);
        }
        let angles = euler_angles(&found);
        assert!((angles[2] - 0.3f64.to_degrees()).abs() < 1e-12 && angles[0].abs() < 1e-12);
    }

    #[test]
    fn identical_directions_have_no_orientation() {
        assert!(closest_rotation(&[[1.0, 0.0, 0.0]; 3]).is_none());
        assert!(closest_rotation(&[[0.0; 3]; 3]).is_none());
    }
}
