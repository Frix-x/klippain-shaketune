//! Compares the moves that the planner of the host made with the ones that were commanded, while they are made. A
//! piece that came late, a command of another client or a limit of the host that we do not know all change them:
//! the measurement is then not the commanded one, and the test stops.

use serde_json::json;

use crate::error::{Code, Failure};
use crate::machine::Point;
use crate::moves::Segment;

/// A shorter move is counted with the one before it: the tiny lines that hold a speed, and the constant speed of a
/// few microseconds that the planner adds when the speed of a line was rounded down
const SHORTEST: f64 = 2e-5;
/// Seconds, then share of the time since the first move
const TIME_TOLERANCE: (f64, f64) = (2e-3, 1e-4);
/// Seconds, then share of the duration
const DURATION_TOLERANCE: (f64, f64) = (1e-4, 1e-3);
/// mm/s
const SPEED_TOLERANCE: f64 = 0.5;
/// mm/s², then share of the acceleration
const ACCEL_TOLERANCE: (f64, f64) = (1.0, 1e-3);

/// An acceleration held for some time, after the ones of the same size that follow each other are joined
#[derive(Clone, Copy, Debug, PartialEq)]
struct Entry {
    /// Seconds since the first move for a commanded one, time of the printer for a planned one
    time: f64,
    seconds: f64,
    start_speed: f64,
    accel: f64,
}

impl Entry {
    fn continues(&self, next: &Entry) -> bool {
        (self.time + self.seconds - next.time).abs() < SHORTEST
            && same_accel(self.accel, next.accel)
            && (self.start_speed + self.accel * self.seconds - next.start_speed).abs() < SPEED_TOLERANCE
    }
}

fn same_accel(left: f64, right: f64) -> bool {
    (left - right).abs() <= ACCEL_TOLERANCE.0 + ACCEL_TOLERANCE.1 * left.abs()
}

pub struct Follower {
    direction: Point,
    expected: Vec<Entry>,
    /// Number of commanded moves that the planner made
    seen: usize,
    /// Moves of the planner before this time belong to what came before
    not_before: f64,
    /// End of the last move of the planner: the host gives a long move again until it is over
    last_end: f64,
    /// Time of the first move, in the clock of the printer
    first_time: Option<f64>,
    /// Planned move that the next one can still continue
    open: Option<Entry>,
}

impl Follower {
    pub fn new(moves: &[Segment], direction: Point, not_before: f64) -> Self {
        let mut expected: Vec<Entry> = Vec::new();
        let mut time = 0.0;
        for segment in moves {
            let entry =
                Entry { time, seconds: segment.seconds, start_speed: segment.start_speed, accel: segment.accel };
            time += segment.seconds;
            if segment.is_rest() {
                continue;
            }
            match expected.last_mut() {
                Some(last) if entry.seconds < SHORTEST || last.continues(&entry) => last.seconds += entry.seconds,
                _ if entry.seconds < SHORTEST => {}
                _ => expected.push(entry),
            }
        }
        let start = expected.first().map_or(0.0, |first| first.time);
        expected.iter_mut().for_each(|entry| entry.time -= start);
        Self { direction, expected, seen: 0, not_before, last_end: f64::MIN, first_time: None, open: None }
    }

    /// Give a move of the planner: its time, duration, start speed, acceleration and direction
    pub fn push(
        &mut self,
        time: f64,
        seconds: f64,
        start_speed: f64,
        accel: f64,
        direction: Point,
    ) -> Result<(), Failure> {
        // The host fills the rests with moves that do not move
        if time < self.not_before || time + seconds <= self.last_end || (start_speed == 0.0 && accel == 0.0) {
            return Ok(());
        }
        self.last_end = time + seconds;
        let way: f64 = (0..3).map(|axis| direction[axis] * self.direction[axis]).sum();
        if (way.abs() - 1.0).abs() > 1e-3 {
            return Err(self.differs("direction", time, way, 1.0));
        }
        let entry = Entry { time, seconds, start_speed: way.signum() * start_speed, accel: way.signum() * accel };
        match &mut self.open {
            Some(open) if seconds < SHORTEST || open.continues(&entry) => open.seconds += seconds,
            Some(open) => {
                let complete = *open;
                self.open = Some(entry);
                self.compare(complete)?;
            }
            None if seconds < SHORTEST => {}
            None => self.open = Some(entry),
        }
        Ok(())
    }

    /// True once the planner made the last commanded move
    pub fn is_complete(&self) -> bool {
        match (&self.open, self.expected.last()) {
            (Some(open), Some(last)) => {
                self.seen + 1 == self.expected.len() && open.seconds >= last.seconds - DURATION_TOLERANCE.0
            }
            (None, None) => true,
            _ => false,
        }
    }

    /// Check the last move. The time of the first one is returned, in the clock of the printer
    pub fn finish(mut self) -> Result<Option<f64>, Failure> {
        if let Some(open) = self.open.take() {
            self.compare(open)?;
        }
        if self.seen < self.expected.len() {
            return Err(Failure::with(
                Code::MovesDiffer,
                json!({ "what": "count", "moves": self.seen, "expected": self.expected.len() }),
            ));
        }
        Ok(self.first_time)
    }

    fn compare(&mut self, planned: Entry) -> Result<(), Failure> {
        let first_time = *self.first_time.get_or_insert(planned.time);
        let Some(expected) = self.expected.get(self.seen).copied() else {
            return Err(self.differs("count", planned.time, self.seen as f64 + 1.0, self.expected.len() as f64));
        };
        self.seen += 1;
        let time = planned.time - first_time;
        let checks = [
            ("time", time, expected.time, TIME_TOLERANCE.0 + TIME_TOLERANCE.1 * expected.time),
            (
                "duration",
                planned.seconds,
                expected.seconds,
                DURATION_TOLERANCE.0 + DURATION_TOLERANCE.1 * expected.seconds,
            ),
            ("speed", planned.start_speed, expected.start_speed, SPEED_TOLERANCE),
            ("accel", planned.accel, expected.accel, ACCEL_TOLERANCE.0 + ACCEL_TOLERANCE.1 * expected.accel.abs()),
        ];
        for (what, value, wanted, tolerance) in checks {
            let is_close = (value - wanted).abs() <= tolerance;
            if !is_close {
                return Err(self.differs(what, planned.time, value, wanted));
            }
        }
        Ok(())
    }

    fn differs(&self, what: &str, time: f64, value: f64, expected: f64) -> Failure {
        Failure::with(
            Code::MovesDiffer,
            json!({ "what": what, "move": self.seen, "time": time, "value": value, "expected": expected }),
        )
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::moves::stroke;

    const X: Point = [1.0, 0.0, 0.0];
    const BACK: Point = [-1.0, 0.0, 0.0];

    /// There and back, with a rest between
    fn moves() -> Vec<Segment> {
        let mut moves = stroke(20.0, 100.0, 2000.0);
        moves.push(Segment::rest(0.5));
        moves.extend(stroke(-20.0, 100.0, 2000.0));
        moves
    }

    /// What the planner makes of them, 100 s after the start of the printer: (time, duration, speed, acceleration, direction)
    fn planned() -> Vec<(f64, f64, f64, f64, Point)> {
        vec![
            (100.0, 0.05, 0.0, 2000.0, X),
            (100.05, 0.1, 100.0, 0.0, X),
            (100.15, 0.05, 100.0, 0.0, X),
            (100.2, 0.05, 100.0, -2000.0, X),
            (100.25, 0.5, 0.0, 0.0, [0.0; 3]),
            (100.75, 0.05, 0.0, 2000.0, BACK),
            (100.8, 0.15, 100.0, 0.0, BACK),
            (100.95, 0.05, 100.0, -2000.0, BACK),
        ]
    }

    fn follow(planned: &[(f64, f64, f64, f64, Point)]) -> Result<Option<f64>, Failure> {
        let mut follower = Follower::new(&moves(), X, 99.0);
        for (time, seconds, speed, accel, direction) in planned {
            follower.push(*time, *seconds, *speed, *accel, *direction)?;
        }
        assert_eq!(follower.is_complete(), follower.seen == 5);
        follower.finish()
    }

    fn what(planned: &[(f64, f64, f64, f64, Point)]) -> String {
        follow(planned).unwrap_err().values["what"].as_str().unwrap().to_string()
    }

    #[test]
    fn the_commanded_moves_are_accepted_however_the_planner_cuts_them() {
        assert_eq!(follow(&planned()), Ok(Some(100.0)));
        let mut repeated = planned();
        repeated.insert(2, repeated[1]);
        repeated.insert(0, (98.0, 1.0, 50.0, 0.0, X));
        assert_eq!(follow(&repeated), Ok(Some(100.0)));
    }

    #[test]
    fn other_moves_are_refused() {
        let mut late = planned();
        late[5..].iter_mut().for_each(|entry| entry.0 += 0.3);
        assert_eq!(what(&late), "time");

        let mut slower = planned();
        slower[0].3 = 1500.0;
        assert_eq!(what(&slower), "accel");

        let mut stopped = planned();
        stopped.splice(
            1..3,
            [(100.05, 0.05, 100.0, -2000.0, X), (100.1, 0.05, 0.0, 2000.0, X), (100.15, 0.05, 100.0, 0.0, X)],
        );
        assert_eq!(what(&stopped), "duration");

        let mut shorter = planned();
        shorter[6].1 = 0.1;
        shorter[7].0 = 100.9;
        assert_eq!(what(&shorter), "duration");

        let mut sideways = planned();
        sideways[6].4 = [0.0, 1.0, 0.0];
        assert_eq!(what(&sideways), "direction");

        assert_eq!(what(&planned()[..6]), "count");
        let mut more = planned();
        more.push((101.2, 0.05, 0.0, 2000.0, X));
        more.push((101.25, 0.05, 100.0, -2000.0, X));
        assert_eq!(what(&more), "count");
    }
}
