//! Every movement with random and hostile values: the moves are accepted with lines that stay in the machine, or
//! refused with a code, and never anything else.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;

use shaketune_core::recording::Axis;
use shaketune_runner::gcode::Names;
use shaketune_runner::machine::{MAX_ACCEL, MIN_HEIGHT, Machine};
use shaketune_runner::moves::sweep::Sweep;
use shaketune_runner::moves::{Test, axes_map, belts, input_shaper, static_frequency, vibrations_profile};
use shaketune_runner::{Code, sequence};

/// Numbers that look random and are the same at each run
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next()
    }

    fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[(self.next() * choices.len() as f64) as usize]
    }

    /// A value of the range, or sometimes one that no printer has
    fn hostile(&mut self, low: f64, high: f64) -> f64 {
        if self.next() < 0.97 {
            return self.between(low, high);
        }
        self.pick(&[
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            -1.0,
            1e-300,
            1e300,
            f64::MAX,
            f64::MIN_POSITIVE,
            -high,
        ])
    }
}

fn machine(random: &mut Random) -> Machine {
    let kinematics =
        random.pick(&["cartesian", "corexy", "corexz", "limited_cartesian", "limited_corexy", "limited_corexz"]);
    // Small beds, large ones, and beds whose positions do not start at zero
    let minimum = [random.pick(&[0.0, 0.0, -150.0, 37.5]), random.pick(&[0.0, -60.0]), random.pick(&[0.0, 0.0, -2.0])];
    let size = [random.hostile(40.0, 600.0), random.hostile(40.0, 600.0), random.hostile(40.0, 600.0)];
    Machine {
        kinematics: kinematics.to_string(),
        axis_minimum: minimum,
        axis_maximum: [minimum[0] + size[0], minimum[1] + size[1], minimum[2] + size[2]],
        max_velocity: random.hostile(20.0, 1000.0),
        max_accel: random.hostile(200.0, 50_000.0),
        max_z_velocity: random.hostile(2.0, 100.0),
        max_z_accel: random.hostile(20.0, 2000.0),
        square_corner_velocity: random.hostile(0.0, 20.0),
    }
}

fn test(random: &mut Random, machine: &Machine) -> Test {
    let accelerometer = random.pick(&["adxl345", "lis2dw bed", "", "adxl345\nG28", "beacon"]).to_string();
    let mut place =
        [0, 1, 2].map(|axis| random.hostile(machine.axis_minimum[axis] - 5.0, machine.axis_maximum[axis] + 5.0));
    if random.next() < 0.7 {
        // Most tests are near the middle of the bed, where they have room
        place = [0, 1, 2]
            .map(|axis| (machine.axis_minimum[axis] + machine.axis_maximum[axis]) / 2.0 + random.between(-5.0, 5.0));
    }
    let sweep = Sweep {
        min_freq: random.hostile(1.0, 60.0),
        max_freq: random.hostile(20.0, 80.0),
        accel_per_hz: random.hostile(1.0, 150.0),
        hz_per_sec: random.hostile(2.0, 20.0),
        sweeping_accel: if random.next() < 0.3 { 0.0 } else { random.hostile(0.0, 800.0) },
        sweeping_period: random.hostile(0.2, 3.0),
    };
    match random.pick(&[0, 1, 2, 3, 4]) {
        0 => Test::InputShaper(input_shaper::Parameters {
            axis: random.pick(&[Axis::X, Axis::Y, Axis::Z]),
            accelerometer,
            place,
            sweep,
        }),
        1 => Test::Belts(belts::Parameters { accelerometer, place, sweep }),
        2 => Test::StaticFrequency(static_frequency::Parameters {
            axis: random.pick(&[
                static_frequency::Direction::X,
                static_frequency::Direction::Y,
                static_frequency::Direction::A,
                static_frequency::Direction::B,
            ]),
            accelerometer,
            place,
            frequency: random.hostile(1.0, 300.0),
            seconds: random.hostile(1.0, 8.0),
            accel_per_hz: random.hostile(1.0, 150.0),
        }),
        3 => Test::AxesMap(axes_map::Parameters {
            accelerometer,
            place,
            distance: random.hostile(10.0, 60.0),
            speed: random.hostile(20.0, 200.0),
            accel: random.hostile(100.0, 10_000.0),
            current_axes_map: None,
        }),
        _ => Test::VibrationsProfile(vibrations_profile::Parameters {
            angles: (0..random.pick(&[0, 1, 2, 2, 2, 5]))
                .map(|_| vibrations_profile::Angle {
                    angle: random.hostile(0.0, 180.0),
                    accelerometer: accelerometer.clone(),
                })
                .collect(),
            place,
            size: random.hostile(50.0, 150.0),
            min_speed: random.hostile(1.0, 50.0),
            max_speed: random.hostile(20.0, 300.0),
            speed_increment: random.hostile(5.0, 50.0),
            accel: random.hostile(500.0, 20_000.0),
        }),
    }
}

#[test]
fn random_and_hostile_values_are_accepted_inside_the_machine_or_refused_with_a_code() {
    let mut random = Random(0x5eed_1234_abcd_ef01);
    let (mut accepted, mut codes, mut lines) = (BTreeSet::new(), BTreeSet::new(), 0);
    for round in 0..4000 {
        let machine = machine(&mut random);
        let test = test(&mut random, &machine);
        let position = [0, 1, 2].map(|axis| random.hostile(machine.axis_minimum[axis], machine.axis_maximum[axis]));
        let sequence = match sequence::prepare(&test, &machine, position, &Names::default()) {
            Ok(sequence) => sequence,
            Err(failure) => {
                assert!(Code::ALL.contains(&failure.code));
                codes.insert(failure.code.id());
                continue;
            }
        };
        accepted.insert(test.kind());
        lines += sequence.lines;
        assert!(sequence.seconds().is_finite() && sequence.seconds() > 0.0, "round {round}");
        assert_eq!(
            sequence.steps.iter().filter(|step| step.measurement.is_some()).count(),
            sequence.plan.measurements.len()
        );
        for step in &sequence.steps {
            assert!(!step.pieces.is_empty() && !step.moves.is_empty(), "round {round}");
            // The toolhead can be parked low, but a test stays above the bed wherever the Z axis ends
            let lowest = if step.measurement.is_some() { MIN_HEIGHT } else { machine.axis_minimum[2] };
            assert!(step.measurement.is_none() || step.path.start[2] >= lowest, "round {round}: {:?}", step.path.start);
            for piece in &step.pieces {
                let mut lines = piece.script.split('\n');
                assert_eq!(lines.next(), Some("G90"), "round {round}");
                for accel in piece.script.split('\n').filter_map(|line| line.strip_prefix("M204 S")) {
                    assert!(accel.parse::<f64>().unwrap() <= MAX_ACCEL, "round {round}: {accel}");
                }
                assert!(
                    piece.seconds.is_finite() && piece.seconds <= 1.0,
                    "round {round}: a piece of {} s",
                    piece.seconds
                );
                // Read as a host does: every position is a plain number inside of the machine
                for word in lines.filter(|line| line.starts_with("G1 ")).flat_map(|line| line.split(' ').skip(1)) {
                    let value: f64 = word[1..].parse().unwrap();
                    assert!(value.is_finite() && !word.contains(['e', 'E', 'n', 'N', 'i']), "round {round}: {word}");
                    if let Some(axis) = "XYZ".find(&word[..1]) {
                        assert!(
                            value >= machine.axis_minimum[axis] && value <= machine.axis_maximum[axis],
                            "round {round}: {word}"
                        );
                        assert!(axis != 2 || value >= lowest - 1e-6, "round {round}: {word}");
                    } else {
                        assert!(
                            word.starts_with('F') && value > 0.0 && value / 60.0 <= machine.max_velocity,
                            "round {round}: {word}"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(accepted.len(), 5, "every test is accepted with some values: {accepted:?}");
    assert!(lines > 100_000, "{lines} lines were checked");
    for code in [
        "invalid_parameter",
        "outside_machine",
        "speed_above_limit",
        "kinematics_without_belts",
        "z_accel_above_limit",
        "z_speed_above_limit",
    ] {
        assert!(codes.contains(code), "{code} is not among {codes:?}");
    }
}
