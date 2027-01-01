//! The check of the lines of G-code, before anything is sent. It reads the text that the host will read, follows the
//! position line by line, and knows nothing of the code that wrote the lines: a mistake there is caught here.
//!
//! A test is refused unless:
//! 1. every line is `G90`, `M400`, `G4 P`, `M204 S` or `G1` with `X`, `Y`, `Z` and `F`, written as plain numbers,
//!    under a name that a host reads as one word: a letter and a number;
//! 2. the absolute mode and the acceleration are set before the first move;
//! 3. every position is inside the machine, and inside the room that the test announced;
//! 4. every speed and acceleration is under the limits, and the share of a move along Z under the Z limits. No
//!    acceleration is above the highest one of any test, whatever the limits say;
//! 5. no line lasts longer than what a stop may wait for;
//! 6. the lines end at the announced place;
//! 7. they last the announced time, in the planner of the hosts.

use serde_json::{Value, json};

use crate::error::{Code, Failure};
use crate::machine::{MAX_ACCEL, Point};
use crate::planner;

/// Longest text of a line, far above the ones that are written
const MAX_LINE_LENGTH: usize = 120;
/// Between a position that a line writes and a limit or the announced end
const PLACE_TOLERANCE: f64 = 1e-6;
/// Seconds, and share of the duration. The rounding of the lines costs up to 30 millionths with the slowest sweeps
const TIME_TOLERANCE: (f64, f64) = (1e-3, 1e-4);

/// Names of the commands that the lines may use
#[derive(Clone, Copy, Debug)]
pub struct Commands<'a> {
    pub absolute: &'a str,
    pub wait: &'a str,
    pub dwell: &'a str,
    pub accel: &'a str,
    pub linear_move: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// Lowest and highest position of the machine, on each axis
    pub machine: [Point; 2],
    /// Lowest and highest position that the test announced
    pub announced: [Point; 2],
    pub max_speed: f64,
    pub max_accel: f64,
    pub max_z_speed: f64,
    pub max_z_accel: f64,
    pub square_corner_velocity: f64,
    pub max_line_seconds: f64,
    /// Where the toolhead is before the first line, and where the last one must leave it
    pub start: Point,
    pub end: Point,
    pub seconds: f64,
}

/// What the planner of the host makes of the lines: a constant acceleration for some time, or a rest
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Planned {
    pub seconds: f64,
    pub start_speed: f64,
    pub accel: f64,
    /// Unit vector. A rest has none
    pub direction: Point,
}

struct State<'a> {
    limits: &'a Limits,
    is_absolute: bool,
    accel: Option<f64>,
    position: Point,
    /// Moves that follow each other without a pause
    queue: Vec<planner::Line>,
    planned: Vec<Planned>,
    seconds: f64,
}

/// Check lines that are sent in a row. What the planner of the host will make of them is returned
pub fn check<'a>(
    lines: impl IntoIterator<Item = &'a str>,
    commands: &Commands,
    limits: &Limits,
) -> Result<Vec<Planned>, Failure> {
    let mut state = State {
        limits,
        is_absolute: false,
        accel: None,
        position: limits.start,
        queue: Vec::new(),
        planned: Vec::new(),
        seconds: 0.0,
    };
    let names = [commands.absolute, commands.wait, commands.dwell, commands.accel, commands.linear_move];
    if let Some(name) = names.into_iter().find(|name| !is_command(name)) {
        return Err(Failure::with(Code::UnknownCommand, json!({ "command": name })));
    }
    for (index, line) in lines.into_iter().enumerate() {
        state.read(line, commands).map_err(|(code, mut values)| {
            values["line"] = json!(line.chars().take(MAX_LINE_LENGTH).collect::<String>());
            values["number"] = json!(index + 1);
            Failure::with(code, values)
        })?;
    }
    state.flush().map_err(|(code, values)| Failure::with(code, values))?;

    if !(0..3).all(|axis| (state.position[axis] - limits.end[axis]).abs() <= PLACE_TOLERANCE) {
        return Err(Failure::with(Code::EndsElsewhere, json!({ "end": state.position, "expected": limits.end })));
    }
    let tolerance = TIME_TOLERANCE.0 + TIME_TOLERANCE.1 * limits.seconds;
    if !(tolerance.is_finite() && (state.seconds - limits.seconds).abs() <= tolerance) {
        return Err(Failure::with(
            Code::DurationDiffers,
            json!({ "seconds": state.seconds, "expected": limits.seconds }),
        ));
    }
    Ok(state.planned)
}

type Refusal = (Code, Value);

impl State<'_> {
    fn read(&mut self, line: &str, commands: &Commands) -> Result<(), Refusal> {
        if line.len() > MAX_LINE_LENGTH {
            return Err((Code::InvalidLine, json!({})));
        }
        let mut words = line.split(' ');
        let command = words.next().unwrap_or_default();
        let words: Vec<&str> = words.collect();
        if command == commands.absolute && words.is_empty() {
            self.is_absolute = true;
        } else if command == commands.wait && words.is_empty() {
            self.flush()?;
        } else if command == commands.dwell {
            let [milliseconds] = parameters(&words, ['P'])?;
            let seconds = milliseconds.ok_or((Code::InvalidLine, json!({})))? / 1000.0;
            if !(seconds > 0.0 && seconds <= self.limits.max_line_seconds) {
                return Err((Code::LineTooLong, json!({ "seconds": seconds })));
            }
            self.flush()?;
            self.seconds += seconds;
            self.planned.push(Planned { seconds, start_speed: 0.0, accel: 0.0, direction: [0.0; 3] });
        } else if command == commands.accel {
            let [accel] = parameters(&words, ['S'])?;
            let accel = accel.ok_or((Code::InvalidLine, json!({})))?;
            if !(accel > 0.0 && accel <= self.limits.max_accel && accel <= MAX_ACCEL) {
                let limit = self.limits.max_accel.min(MAX_ACCEL);
                return Err((Code::AccelAboveLimit, json!({ "accel": accel, "limit": limit })));
            }
            self.accel = Some(accel);
        } else if command == commands.linear_move {
            self.read_move(&words)?;
        } else {
            return Err((Code::UnknownCommand, json!({})));
        }
        Ok(())
    }

    fn read_move(&mut self, words: &[&str]) -> Result<(), Refusal> {
        let limits = self.limits;
        let [x, y, z, feedrate] = parameters(words, ['X', 'Y', 'Z', 'F'])?;
        let (Some(feedrate), true) = (feedrate, x.is_some() || y.is_some() || z.is_some()) else {
            return Err((Code::InvalidLine, json!({})));
        };
        let (true, Some(accel)) = (self.is_absolute, self.accel) else {
            return Err((Code::UnknownPosition, json!({})));
        };
        let end = [x.unwrap_or(self.position[0]), y.unwrap_or(self.position[1]), z.unwrap_or(self.position[2])];
        for (code, [low, high]) in [(Code::OutsideMachine, limits.machine), (Code::OutsideTest, limits.announced)] {
            if !(0..3).all(|axis| end[axis] >= low[axis] - PLACE_TOLERANCE && end[axis] <= high[axis] + PLACE_TOLERANCE)
            {
                return Err((code, json!({ "position": end })));
            }
        }
        let speed = feedrate / 60.0;
        if !(speed > 0.0 && speed <= limits.max_speed) {
            return Err((Code::SpeedAboveLimit, json!({ "speed": speed, "limit": limits.max_speed })));
        }
        let delta = [0, 1, 2].map(|axis| end[axis] - self.position[axis]);
        let distance = delta.iter().map(|part| part * part).sum::<f64>().sqrt();
        // The hosts slow a move down to its Z limits without a word: it would not be the commanded one
        if delta[2] != 0.0 {
            let share = delta[2].abs() / distance;
            if speed * share > limits.max_z_speed {
                return Err((Code::ZSpeedAboveLimit, json!({ "speed": speed * share, "limit": limits.max_z_speed })));
            }
            if accel * share > limits.max_z_accel {
                return Err((Code::ZAccelAboveLimit, json!({ "accel": accel * share, "limit": limits.max_z_accel })));
            }
        }
        self.queue.push(planner::Line { start: self.position, end, speed, accel });
        self.position = end;
        Ok(())
    }

    /// Plan the moves read so far: the toolhead rests after them
    fn flush(&mut self) -> Result<(), Refusal> {
        for planned in planner::plan(&self.queue, 0.0, self.limits.square_corner_velocity) {
            let seconds = planned.seconds();
            let is_short = seconds <= self.limits.max_line_seconds;
            if !is_short {
                return Err((Code::LineTooLong, json!({ "seconds": seconds })));
            }
            self.seconds += seconds;
            let phases = [
                (planned.accel_seconds, planned.start_speed, planned.accel),
                (planned.cruise_seconds, planned.cruise_speed, 0.0),
                (planned.decel_seconds, planned.cruise_speed, -planned.accel),
            ];
            let moving = phases.into_iter().filter(|(seconds, ..)| *seconds > 0.0);
            self.planned.extend(moving.map(|(seconds, start_speed, accel)| Planned {
                seconds,
                start_speed,
                accel,
                direction: planned.direction,
            }));
        }
        self.queue.clear();
        Ok(())
    }
}

/// The values of the given letters, each one at most once and nothing else
fn parameters<const N: usize>(words: &[&str], letters: [char; N]) -> Result<[Option<f64>; N], Refusal> {
    let mut values = [None; N];
    for word in words {
        let mut characters = word.chars();
        let index = characters.next().and_then(|letter| letters.iter().position(|known| *known == letter));
        let value = number(characters.as_str());
        match (index, value) {
            (Some(index), Some(value)) if values[index].is_none() => values[index] = Some(value),
            _ => return Err((Code::InvalidLine, json!({}))),
        }
    }
    Ok(values)
}

/// A letter and a plain number, as `M204.1`. A host cuts any other name at its next letter, and runs another command
fn is_command(name: &str) -> bool {
    let mut characters = name.chars();
    let is_letter = characters.next().is_some_and(|letter| letter.is_ascii_uppercase());
    let digits = characters.as_str();
    is_letter && !digits.starts_with('-') && number(digits).is_some()
}

/// A plain decimal number: no exponent, no name of a special value, no sign but a minus
fn number(text: &str) -> Option<f64> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, "0"));
    let is_plain = |part: &str| !part.is_empty() && part.len() <= 12 && part.bytes().all(|byte| byte.is_ascii_digit());
    if is_plain(whole) && is_plain(fraction) { text.parse().ok() } else { None }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    const COMMANDS: Commands =
        Commands { absolute: "G90", wait: "M400", dwell: "G4", accel: "M204", linear_move: "G1" };

    fn limits() -> Limits {
        Limits {
            machine: [[1.0, 1.0, 1.0], [249.0, 249.0, 249.0]],
            announced: [[100.0, 100.0, 20.0], [150.0, 150.0, 50.0]],
            max_speed: 300.0,
            max_accel: 10_000.0,
            max_z_speed: 15.0,
            max_z_accel: 350.0,
            square_corner_velocity: 5.0,
            max_line_seconds: 1.0,
            start: [125.0, 125.0, 20.0],
            end: [125.0, 125.0, 20.0],
            // 20 mm at 100 mm/s with 2000 mm/s², there and back, then a dwell
            seconds: 0.25 + 0.25 + 0.5,
        }
    }

    const VALID: [&str; 6] =
        ["G90", "M204 S2000.000", "G1 X145.00000000 F6000.000", "G1 X125 F6000", "G4 P500", "M400"];

    fn code(lines: &[&str], limits: &Limits) -> &'static str {
        check(lines.iter().copied(), &COMMANDS, limits).map_or_else(|failure| failure.code.id(), |_| "accepted")
    }

    /// The valid lines, with one of them replaced
    fn with(index: usize, line: &'static str) -> Vec<&'static str> {
        let mut lines = VALID.to_vec();
        lines[index] = line;
        lines
    }

    #[test]
    fn valid_lines_are_accepted() {
        assert_eq!(check(VALID, &COMMANDS, &limits()).map(|planned| planned.len()), Ok(7));
        let replaced = Commands { accel: "M204.1", linear_move: "G1.1", ..COMMANDS };
        assert_eq!(
            check(["G90", "M204.1 S2000", "G1.1 X145 F6000", "G1.1 X125 F6000", "G4 P500"], &replaced, &limits())
                .map(|planned| planned[1]),
            Ok(Planned { seconds: 0.15, start_speed: 100.0, accel: 0.0, direction: [1.0, 0.0, 0.0] })
        );
    }

    #[test]
    fn rule_1_other_commands_and_other_ways_to_write_are_refused() {
        for line in [
            "G28",
            "G91",
            "M104 S200",
            "SET_VELOCITY_LIMIT ACCEL=99999",
            "g1 X130 F600",
            "G0 X130 F600",
            "",
            " G90",
            "G90 ",
            "M204.1 S2000",
            "G1\tX130 F600",
            "G90\nG28",
        ] {
            assert_eq!(code(&with(4, line), &limits()), "unknown_command", "{line:?}");
        }
        for line in [
            "G1 X130",
            "G1 F600",
            "G1 E5 F600",
            "G1 X130 X131 F600",
            "G1 X130 F600 F700",
            "G1 X1e2 F600",
            "G1 Xnan F600",
            "G1 Xinf F600",
            "G1 X+130 F600",
            "G1 X130. F600",
            "G1 X.5 F600",
            "G1 X F600",
            "G1 X130  F600",
            "G1 X130 F0x10",
            "G1 X130 F600 ",
            "G1 X130 F600 ; home",
            "G1 X--130 F600",
            "G1 X1234567890123 F600",
            "G1 X130,5 F600",
            "G1 X130 F６００",
        ] {
            assert_eq!(code(&with(4, line), &limits()), "invalid_line", "{line:?}");
        }
        for line in ["G4", "G4 S1", "G4 P500 P500", "M204", "M204 P2000 T2000", "M204 S"] {
            assert_eq!(code(&with(4, line), &limits()), "invalid_line", "{line:?}");
        }
        let long = format!("G1 X130 F600{}", " ".repeat(200));
        assert_eq!(code(&with(4, &long.clone().leak()[..]), &limits()), "invalid_line");
    }

    #[test]
    fn rule_1_a_name_that_a_host_does_not_read_as_one_word_is_refused() {
        for name in ["M204E2", "_M204", "M204_BASE", "M-204", "m204.1", "M204.1.2", "M", "", "204", "M204 "] {
            let replaced = Commands { accel: name, ..COMMANDS };
            let lines = [name, "S2000"].join(" ");
            let lines = ["G90", &lines, "G1 X145 F6000", "G1 X125 F6000", "G4 P500"];
            let refused = check(lines, &replaced, &limits()).unwrap_err();
            assert_eq!((refused.code.id(), &refused.values["command"]), ("unknown_command", &json!(name)));
        }
    }

    #[test]
    fn rule_2_a_move_needs_the_absolute_mode_and_an_acceleration() {
        assert_eq!(code(&VALID[1..], &limits()), "unknown_position");
        assert_eq!(code(&with(1, "M400"), &limits()), "unknown_position");
    }

    #[test]
    fn rule_3_positions_outside_the_machine_or_the_test_are_refused() {
        assert_eq!(code(&with(2, "G1 X250 F6000"), &limits()), "outside_machine");
        assert_eq!(code(&with(2, "G1 X-5 F6000"), &limits()), "outside_machine");
        assert_eq!(code(&with(2, "G1 X145 Z0.5 F600"), &limits()), "outside_machine");
        assert_eq!(code(&with(2, "G1 X151 F6000"), &limits()), "outside_test");
        assert_eq!(code(&with(2, "G1 X145 Y99 F6000"), &limits()), "outside_test");
        assert_eq!(code(&with(2, "G1 X145 Z19 F600"), &limits()), "outside_test");
    }

    #[test]
    fn rule_4_speeds_and_accelerations_above_the_limits_are_refused() {
        assert_eq!(code(&with(2, "G1 X145 F18000.001"), &limits()), "speed_above_limit");
        assert_eq!(code(&with(2, "G1 X145 F0"), &limits()), "speed_above_limit");
        assert_eq!(code(&with(2, "G1 X145 F-600"), &limits()), "speed_above_limit");
        assert_eq!(code(&with(1, "M204 S10000.001"), &limits()), "accel_above_limit");
        assert_eq!(code(&with(1, "M204 S0"), &limits()), "accel_above_limit");
        assert_eq!(code(&with(1, "M204 S-2000"), &limits()), "accel_above_limit");
        // A test that announces more than any test may ask for does not get it
        let announced = Limits { max_accel: 80_000.0, ..limits() };
        assert_eq!(code(&with(1, "M204 S50000.001"), &announced), "accel_above_limit");
        assert_eq!(code(&with(1, "M204 S50000"), &announced), "duration_differs");
        // 100 mm/s on a diagonal that rises: 70.7 mm/s along Z
        assert_eq!(code(&with(2, "G1 X145 Z40 F6000"), &limits()), "z_speed_above_limit");
        assert_eq!(code(&with(2, "G1 X145 Z40 F1200"), &limits()), "z_accel_above_limit");
        assert_eq!(
            code(&["G90", "M204 S350", "G1 Z30 F900", "G1 Z20 F900"], &Limits { seconds: 1.419_047_619, ..limits() }),
            "accepted"
        );
        assert_eq!(code(&["G90", "M204 S350", "G1 Z30 F901", "G1 Z20 F900"], &limits()), "z_speed_above_limit");
    }

    #[test]
    fn rule_5_a_line_that_lasts_too_long_is_refused() {
        assert_eq!(code(&with(4, "G4 P1000.001"), &limits()), "line_too_long");
        assert_eq!(code(&with(4, "G4 P0"), &limits()), "line_too_long");
        assert_eq!(code(&with(4, "G4 P-5"), &limits()), "line_too_long");
        assert_eq!(code(&with(2, "G1 X145 F600"), &limits()), "line_too_long");
    }

    #[test]
    fn rule_6_the_lines_must_end_at_the_announced_place() {
        assert_eq!(code(&with(3, "G1 X125.00001 F6000"), &limits()), "ends_elsewhere");
        assert_eq!(code(&VALID[..3], &limits()), "ends_elsewhere");
    }

    #[test]
    fn rule_7_the_lines_must_last_the_announced_time() {
        assert_eq!(code(&with(4, "G4 P498"), &limits()), "duration_differs");
        assert_eq!(code(&with(1, "M204 S2500"), &limits()), "duration_differs");
        assert_eq!(code(&with(2, "G1 X145 F5000"), &limits()), "duration_differs");
        // Without the dwell between them, the planner does not stop between two lines that go the same way
        let lines = ["G90", "M204 S2000", "G1 X135 F6000", "G1 X145 F6000", "G1 X125 F6000", "G4 P500"];
        assert_eq!(code(&lines, &limits()), "accepted");
        let lines = ["G90", "M204 S2000", "G1 X135 F6000", "M400", "G1 X145 F6000", "G1 X125 F6000", "G4 P500"];
        assert_eq!(code(&lines, &limits()), "duration_differs");
    }

    #[test]
    fn hostile_limits_accept_nothing() {
        for hostile in [
            Limits { max_speed: f64::NAN, ..limits() },
            Limits { max_accel: f64::NAN, ..limits() },
            Limits { max_speed: 0.0, ..limits() },
            Limits { max_accel: -1.0, ..limits() },
            Limits { seconds: f64::NAN, ..limits() },
            Limits { seconds: f64::INFINITY, ..limits() },
            Limits { max_line_seconds: f64::NAN, ..limits() },
            Limits { machine: [[f64::NAN; 3], [249.0; 3]], ..limits() },
            Limits { announced: [[200.0; 3], [100.0; 3]], ..limits() },
            Limits { end: [f64::NAN; 3], ..limits() },
            Limits { start: [f64::NAN, 125.0, 20.0], ..limits() },
        ] {
            assert_ne!(code(&VALID, &hostile), "accepted", "{hostile:?}");
        }
    }
}
