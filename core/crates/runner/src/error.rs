//! Why a test was refused or stopped. A code never changes its meaning: the page has a sentence for each one.

use std::fmt;

use serde_json::{Value, json};

macro_rules! codes {
    ($($(#[$doc:meta])* $name:ident => $id:literal,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Code { $($(#[$doc])* $name,)* }

        impl Code {
            pub const ALL: &'static [Code] = &[$(Code::$name,)*];

            pub fn id(self) -> &'static str {
                match self { $(Code::$name => $id,)* }
            }
        }
    };
}

codes! {
    // Refusals: nothing was sent to the printer
    /// The request of the command line cannot be read, or a parameter has a value that no printer accepts
    InvalidParameter => "invalid_parameter",
    /// The socket of the host cannot be opened
    HostUnreachable => "host_unreachable",
    /// The host is starting, in error or shut down
    HostNotReady => "host_not_ready",
    /// The host does not have a setting that the test relies on
    HostTooOld => "host_too_old",
    /// A print runs or is paused
    Printing => "printing",
    /// An axis is not homed. Nothing homes by itself
    NotHomed => "not_homed",
    UnsupportedKinematics => "unsupported_kinematics",
    /// The test compares two belts, and this printer has none to compare
    KinematicsWithoutBelts => "kinematics_without_belts",
    NoAccelerometer => "no_accelerometer",
    /// Several accelerometers, and the config does not say which one measures this axis
    AccelerometerAmbiguous => "accelerometer_ambiguous",
    AccelerometerUnknown => "accelerometer_unknown",
    /// The host does not stream the samples of this accelerometer
    AccelerometerWithoutStream => "accelerometer_without_stream",
    /// A bed mesh is active and has no profile to load it again from
    UnnamedBedMesh => "unnamed_bed_mesh",
    /// A skew correction is active, and no profile of the config gives it again
    UnnamedSkew => "unnamed_skew",
    /// The host did not answer to an empty script at once: another command runs
    HostBusy => "host_busy",
    /// A journal exists: the printer was not restored after a previous test
    NotRestored => "not_restored",
    /// A setting of the printer has no readable value, so it could not be put back
    UnreadableSetting => "unreadable_setting",
    // Refusals of the check of the lines
    UnknownCommand => "unknown_command",
    InvalidLine => "invalid_line",
    UnknownPosition => "unknown_position",
    OutsideMachine => "outside_machine",
    /// The moves leave the room that the test announced
    OutsideTest => "outside_test",
    SpeedAboveLimit => "speed_above_limit",
    AccelAboveLimit => "accel_above_limit",
    ZSpeedAboveLimit => "z_speed_above_limit",
    ZAccelAboveLimit => "z_accel_above_limit",
    /// A line is longer in time than what a stop may wait for
    LineTooLong => "line_too_long",
    EndsElsewhere => "ends_elsewhere",
    DurationDiffers => "duration_differs",
    // Stops: the printer was changed, and is restored
    /// The preparation did not leave the printer in the expected state, or the toolhead where the moves start
    PreparationFailed => "preparation_failed",
    Stopped => "stopped",
    /// The host uses too much processor, or its planner has too few moves ahead
    HostOverloaded => "host_overloaded",
    /// The host answered too late to the preparation or to a piece of moves, or does not answer any more
    LateAnswer => "late_answer",
    /// The planner of the host did not make the commanded moves: the measurement is not valid
    MovesDiffer => "moves_differ",
    /// Another command changed the position, the limits or the G-code state
    ForeignCommand => "foreign_command",
    /// A print started during the test. It is stopped: its first lines may have run on a printer prepared for a test
    PrintStarted => "print_started",
    HostError => "host_error",
    Disconnected => "disconnected",
    /// The accelerometer stopped sending samples
    NoSamples => "no_samples",
    /// The printer could not be restored: the journal is kept
    RestoreFailed => "restore_failed",
    FileError => "file_error",
    OutputError => "output_error",
    /// The recording is written, but the core refused it. The code of the core is in the values
    AnalysisFailed => "analysis_failed",
}

#[derive(Clone, Debug, PartialEq)]
pub struct Failure {
    pub code: Code,
    /// Numbers and identifiers that a sentence can use
    pub values: Value,
}

impl Failure {
    pub fn new(code: Code) -> Self {
        Self { code, values: json!({}) }
    }

    pub fn with(code: Code, values: Value) -> Self {
        Self { code, values }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {}", self.code.id(), self.values)
    }
}

impl From<Code> for Failure {
    fn from(code: Code) -> Self {
        Self::new(code)
    }
}
