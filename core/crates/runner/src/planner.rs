//! What the planner of Klipper and Kalico makes of G1 lines, when `minimum_cruise_ratio` is zero: the speeds at the
//! ends of each line, and the time of its acceleration, constant speed and deceleration. The check of the lines
//! computes the duration of a test with it, before anything is sent. `tests/host` compares it with the real hosts.

use crate::machine::Point;

/// A line of G-code as the planner sees it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub start: Point,
    pub end: Point,
    /// Speed asked by the line
    pub speed: f64,
    /// Acceleration limit when the line was read
    pub accel: f64,
}

/// A planned line: it accelerates, holds its speed, then decelerates
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Move {
    pub start: Point,
    /// Unit vector
    pub direction: Point,
    pub distance: f64,
    pub accel: f64,
    pub start_speed: f64,
    pub cruise_speed: f64,
    pub end_speed: f64,
    pub accel_seconds: f64,
    pub cruise_seconds: f64,
    pub decel_seconds: f64,
}

impl Move {
    pub fn seconds(&self) -> f64 {
        self.accel_seconds + self.cruise_seconds + self.decel_seconds
    }
}

/// The hosts ignore a shorter line
const SHORTEST_LINE: f64 = 0.000_000_001;

/// Square of the highest speed at the start of each line, then the speeds found from the last line to the first
struct Candidate {
    direction: Point,
    distance: f64,
    accel: f64,
    max_cruise_v2: f64,
    /// Square of the speed gained over the whole line
    delta_v2: f64,
    max_start_v2: f64,
}

/// Plan lines that follow each other without a pause. The toolhead has the given speed before the first, along its
/// direction, and is at rest after the last
pub fn plan(lines: &[Line], start_speed: f64, square_corner_velocity: f64) -> Vec<Move> {
    let mut candidates: Vec<(Point, Candidate)> = Vec::new();
    for line in lines {
        let delta = [0, 1, 2].map(|axis| line.end[axis] - line.start[axis]);
        let distance = delta.iter().map(|part| part * part).sum::<f64>().sqrt();
        if distance < SHORTEST_LINE {
            continue;
        }
        let mut candidate = Candidate {
            direction: delta.map(|part| part / distance),
            distance,
            accel: line.accel,
            max_cruise_v2: line.speed * line.speed,
            delta_v2: 2.0 * distance * line.accel,
            max_start_v2: start_speed * start_speed,
        };
        if let Some((_, previous)) = candidates.last() {
            candidate.max_start_v2 = junction_v2(previous, &candidate, square_corner_velocity);
        }
        candidates.push((line.start, candidate));
    }

    let mut moves = Vec::with_capacity(candidates.len());
    let mut next_start_v2 = 0.0;
    for (start, candidate) in candidates.iter().rev() {
        let reachable_v2 = next_start_v2 + candidate.delta_v2;
        let start_v2 = candidate.max_start_v2.min(reachable_v2);
        let cruise_v2 = candidate.max_cruise_v2.min((start_v2 + reachable_v2) / 2.0);
        let (start_speed, cruise_speed, end_speed) = (start_v2.sqrt(), cruise_v2.sqrt(), next_start_v2.sqrt());
        let half_inverse_accel = 0.5 / candidate.accel;
        let accel_distance = (cruise_v2 - start_v2) * half_inverse_accel;
        let decel_distance = (cruise_v2 - next_start_v2) * half_inverse_accel;
        let cruise_distance = candidate.distance - accel_distance - decel_distance;
        moves.push(Move {
            start: *start,
            direction: candidate.direction,
            distance: candidate.distance,
            accel: candidate.accel,
            start_speed,
            cruise_speed,
            end_speed,
            accel_seconds: accel_distance / ((start_speed + cruise_speed) / 2.0),
            cruise_seconds: (cruise_distance / cruise_speed).max(0.0),
            decel_seconds: decel_distance / ((end_speed + cruise_speed) / 2.0),
        });
        next_start_v2 = start_v2;
    }
    moves.reverse();
    moves
}

/// Square of the highest speed between two lines: it depends on the angle between them
fn junction_v2(previous: &Candidate, next: &Candidate, square_corner_velocity: f64) -> f64 {
    let mut limit = next.max_cruise_v2.min(previous.max_cruise_v2).min(previous.max_start_v2 + previous.delta_v2);
    let cos_theta = -(0..3).map(|axis| previous.direction[axis] * next.direction[axis]).sum::<f64>();
    let sin_half = (0.5 * (1.0 - cos_theta)).max(0.0).sqrt();
    let cos_half = (0.5 * (1.0 + cos_theta)).max(0.0).sqrt();
    // Two lines in the same direction have no corner
    if 1.0 - sin_half > 0.0 && cos_half > 0.0 {
        let deviation_v2 = square_corner_velocity * square_corner_velocity * (std::f64::consts::SQRT_2 - 1.0);
        let quarter_tan = 0.25 * sin_half / cos_half;
        limit = limit
            .min(sin_half / (1.0 - sin_half) * deviation_v2)
            .min(previous.delta_v2 * quarter_tan)
            .min(next.delta_v2 * quarter_tan);
    }
    limit
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    fn line(from: f64, to: f64, speed: f64, accel: f64) -> Line {
        Line { start: [from, 0.0, 0.0], end: [to, 0.0, 0.0], speed, accel }
    }

    fn close(value: f64, expected: f64) -> bool {
        (value - expected).abs() < 1e-9
    }

    #[test]
    fn a_line_reaches_its_speed_or_the_highest_one_of_its_length() {
        let moves = plan(&[line(0.0, 20.0, 100.0, 2000.0)], 0.0, 5.0);
        assert!(
            close(moves[0].accel_seconds, 0.05)
                && close(moves[0].cruise_seconds, 0.15)
                && close(moves[0].decel_seconds, 0.05)
        );

        let moves = plan(&[line(0.0, 1.0, 1000.0, 4000.0)], 0.0, 5.0);
        assert!(close(moves[0].cruise_speed, 4000.0_f64.sqrt()) && close(moves[0].cruise_seconds, 0.0));
    }

    #[test]
    fn lines_in_the_same_direction_only_slow_down_to_the_slower_one() {
        let moves = plan(
            &[
                line(0.0, 10.0, 100.0, 2000.0),
                line(10.0, 10.000004, 20.0, 2000.0),
                line(10.000004, 20.0, 100.0, 2000.0),
            ],
            0.0,
            5.0,
        );
        assert!(
            close(moves[0].end_speed, 20.0) && close(moves[1].cruise_speed, 20.0) && close(moves[2].start_speed, 20.0)
        );
        assert!(close(moves[2].end_speed, 0.0));
    }

    #[test]
    fn a_line_that_comes_back_starts_at_rest_and_a_corner_slows_down() {
        let moves = plan(&[line(0.0, 10.0, 100.0, 2000.0), line(10.0, 0.0, 100.0, 2000.0)], 0.0, 5.0);
        assert!(close(moves[0].end_speed, 0.0) && close(moves[1].start_speed, 0.0));

        let corner = Line { start: [10.0, 0.0, 0.0], end: [10.0, 10.0, 0.0], speed: 100.0, accel: 2000.0 };
        let moves = plan(&[line(0.0, 10.0, 100.0, 2000.0), corner], 0.0, 5.0);
        assert!(close(moves[0].end_speed, 5.0), "{}", moves[0].end_speed);
    }
}
