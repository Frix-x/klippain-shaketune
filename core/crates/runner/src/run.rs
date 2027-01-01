//! One test on a printer, from start to end. The steps, in their order:
//!
//! 1. read the printer, and refuse when it cannot start a test now;
//! 2. compute the moves and check their lines (`sequence.rs`): nothing was sent yet;
//! 3. probe: an empty script must come back at once, else another command runs;
//! 4. start the streams of the samples and of the moves, and read the settings that only a command gives;
//! 5. open the recording and write the journal: the G-code that puts everything back. Then probe again: nothing
//!    is changed before, and nothing of anybody else waits in the host when the preparation is sent;
//! 6. prepare the printer, in one script, then read back what it changed, and where the toolhead is;
//! 7. for each row of moves: feed its pieces, and for a measurement record the samples, compare the moves that the
//!    planner made with the commanded ones, and send the live spectrum;
//! 8. restore the printer, in every case, with every line of the journal sent at once, and remove the journal;
//! 9. analyze the recording with the core, write the result and the history.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{Map, Value, json};
use shaketune_core::live::Live;
use shaketune_core::recording::{Chunk, Sample};

use crate::error::{Code, Failure};
use crate::events::{Emit, Event, Step as Progress};
use crate::follow::Follower;
use crate::gcode::{Names, PIECE_SECONDS};
use crate::host::Message;
use crate::journal;
use crate::machine::Point;
use crate::moves::{Measurement, Test};
use crate::printer::{self, Mesh, Printer, is_plain};
use crate::recorder::Recorder;
use crate::sequence::{self, Sequence, Step};
use crate::session::{Listener, Nobody, QUERY_TIMEOUT, Session, Stop};

/// Pieces sent and not answered yet: the host then plans them as one list of moves
const IN_FLIGHT: usize = 4;
/// An empty script comes back at once when no other command runs
const PROBE_TIMEOUT: Duration = Duration::from_millis(300);
const PREPARE_TIMEOUT: Duration = Duration::from_secs(10);
/// The host keeps a piece until the toolhead is 1 s behind it, or 2 s with Kalico
const LATE_ANSWER: Duration = Duration::from_secs(5);
/// A host that nobody holds answers to the oldest piece before this time
const HELD_ANSWER: Duration = Duration::from_secs(1);
/// Wait for the end of the moves already sent, above their duration
const WAIT_MARGIN: Duration = Duration::from_secs(10);
/// Rest of the toolhead before a measurement, in milliseconds
const SETTLE: u32 = 500;
/// Time for the last samples and moves of a measurement to arrive
const TAIL_TIMEOUT: Duration = Duration::from_secs(3);
const SAMPLES_TIMEOUT: Duration = Duration::from_secs(3);
/// Share of a processor above which the host can be late, over this time
const MAX_HOST_LOAD: f64 = 0.93;
const LOAD_SECONDS: f64 = 3.0;
/// Moves planned ahead of the toolhead: the guard watches once there are this many seconds, and stops under this few
const LEAD_ARMED: f64 = 0.6;
const LEAD_LOW: f64 = 0.35;
/// Extension of a recording until it is complete
const UNFINISHED: &str = "partial";
/// Recordings that are kept of each test, the newest ones: a recording is some megabytes, on a small disk
const KEPT_RECORDINGS: usize = 3;
const FRAME_INTERVAL: Duration = Duration::from_millis(330);
/// Between a position that the host gives and the one that was commanded
const POSITION_TOLERANCE: f64 = 0.01;
/// Between the G-code position and the toolhead, for what a host adds without a word, as the thermal adjustment of
/// Z. The margin of the machine and the lowest height of a test are above it
const TRANSFORM_TOLERANCE: f64 = 0.5;
/// In mm per minute, for a line that stays in place
const ALIGN_FEEDRATE: u32 = 600;
/// Moves that a host plans ahead of the toolhead at most: they are made after a stop
const BUFFER_SECONDS: f64 = 2.0;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// API socket of the host
    pub socket: PathBuf,
    /// File of the journal. A test is refused while it exists
    pub journal: PathBuf,
    /// Folders of the recordings, and of the results and their history
    pub recordings: PathBuf,
    pub results: PathBuf,
    /// The test, as `propose` gives it. Missing values are the proposed ones
    pub test: Value,
}

/// What a measurement records
struct Recording {
    measurement: usize,
    chip: usize,
    /// Samples from this time of the printer, and up to this one once it is known
    from: f64,
    until: Option<f64>,
    is_started: bool,
    last_time: f64,
    /// Counters of the accelerometer at the first and the last batch
    counters: Option<([u64; 2], [u64; 2])>,
    follower: Follower,
}

/// Follows everything that the host sends by itself during a test
struct Monitor<'a> {
    emit: &'a mut Emit<'a>,
    measurements: &'a [Measurement],
    /// Answers of the console, kept while a setting is read
    console: Option<Vec<String>>,
    /// Last known state of the subscribed objects: a host can leave one out
    status: Value,
    /// What the state must stay, from the end of the preparation to the restoring
    watch: Option<Watch>,
    recorder: Option<Recorder<File>>,
    recording: Option<Recording>,
    /// Samples per second of each accelerometer in the config
    rates: Vec<Option<f64>>,
    live: Live,
    last_frame: Instant,
    last_samples: Instant,
    /// Time and processor time of the host
    load: VecDeque<(f64, f64)>,
    /// First problem found in what the host sent
    trouble: Option<Failure>,
}

struct Watch {
    max_velocity: f64,
    accels: [f64; 2],
    area: [Point; 2],
    stalls: Option<u64>,
    /// The pieces are sent as fast as the host takes them: moves are planned ahead
    is_feeding: bool,
    is_armed: bool,
}

/// What the host sends by itself, for each key of the templates
#[derive(Deserialize)]
struct Console {
    response: String,
}

#[derive(Deserialize)]
struct StatusUpdate {
    eventtime: f64,
    status: Map<String, Value>,
}

/// Moves of the planner: time, duration, start speed, acceleration, start position and direction
#[derive(Deserialize)]
struct PlannedMoves {
    data: Vec<(f64, f64, f64, f64, Point, Point)>,
}

#[derive(Deserialize)]
struct Batch {
    data: Vec<Sample>,
    #[serde(default)]
    errors: u64,
    #[serde(default)]
    overflows: u64,
}

impl Listener for Monitor<'_> {
    fn notice(&mut self, message: Message) {
        let Some(params) = message.params else { return };
        let unreadable = |_| Failure::with(Code::HostError, json!({ "unreadable": message.key }));
        let problem = match message.key.as_deref() {
            Some("output") => serde_json::from_str(params.get()).map_err(unreadable).map(|console: Console| {
                if let Some(lines) = &mut self.console {
                    lines.extend(console.response.lines().map(|line| line.trim_start_matches("// ").to_string()));
                }
            }),
            Some("status") => {
                serde_json::from_str(params.get()).map_err(unreadable).and_then(|update| self.update_status(update))
            }
            Some("moves") => {
                serde_json::from_str(params.get()).map_err(unreadable).and_then(|moves| self.follow_moves(moves))
            }
            Some("samples") => serde_json::from_str(params.get())
                .map_err(unreadable)
                .and_then(|batch| self.record_samples(message.chip, batch)),
            _ => Ok(()),
        };
        if let Err(failure) = problem {
            // A print that starts must be stopped, whatever else went wrong before
            if failure.code == Code::PrintStarted {
                self.trouble = Some(failure);
            } else {
                self.trouble.get_or_insert(failure);
            }
        }
    }
}

fn foreign(what: &str, value: &Value) -> Failure {
    Failure::with(Code::ForeignCommand, json!({ "what": what, "value": value }))
}

impl Monitor<'_> {
    fn update_status(&mut self, update: StatusUpdate) -> Result<(), Failure> {
        // The host counts its processor time once per second, and only sends it then
        let used = update.status.get("system_stats").and_then(|stats| stats["cputime"].as_f64());
        for (name, fields) in update.status {
            match (self.status[&name].as_object_mut(), fields) {
                (Some(known), Value::Object(fields)) => known.extend(fields),
                (_, fields) => self.status[&name] = fields,
            }
        }
        let status = &self.status;
        let Some(watch) = &mut self.watch else { return Ok(()) };
        if status["webhooks"]["state"] != "ready" {
            return Err(Failure::with(Code::HostNotReady, json!({ "state": status["webhooks"]["state"] })));
        }
        let print_state = status["print_stats"]["state"].as_str().unwrap_or_default();
        if ["printing", "paused"].contains(&print_state)
            || status["pause_resume"]["is_paused"] == true
            || status["virtual_sdcard"]["is_active"] == true
        {
            return Err(Code::PrintStarted.into());
        }

        let (gcode, toolhead) = (&status["gcode_move"], &status["toolhead"]);
        let origin: [f64; 3] = printer::numbers(&gcode["homing_origin"]).unwrap_or([f64::NAN; 3]);
        let position: [f64; 3] = printer::numbers(&gcode["gcode_position"]).unwrap_or([f64::NAN; 3]);
        let accel = toolhead["max_accel"].as_f64().unwrap_or(f64::NAN);
        let homed = toolhead["homed_axes"].as_str().unwrap_or_default();
        let checks = [
            ("absolute_coordinates", gcode["absolute_coordinates"] == true, &gcode["absolute_coordinates"]),
            (
                "speed_factor",
                gcode["speed_factor"].as_f64().is_some_and(|factor| (factor - 1.0).abs() < 1e-9),
                &gcode["speed_factor"],
            ),
            ("homing_origin", origin.iter().all(|offset| *offset == 0.0), &gcode["homing_origin"]),
            (
                "gcode_position",
                (0..3).all(|axis| position[axis] >= watch.area[0][axis] && position[axis] <= watch.area[1][axis]),
                &gcode["gcode_position"],
            ),
            ("max_velocity", toolhead["max_velocity"].as_f64() == Some(watch.max_velocity), &toolhead["max_velocity"]),
            ("max_accel", accel >= watch.accels[0] && accel <= watch.accels[1], &toolhead["max_accel"]),
            (
                "minimum_cruise_ratio",
                toolhead["minimum_cruise_ratio"].as_f64() == Some(0.0),
                &toolhead["minimum_cruise_ratio"],
            ),
            ("homed_axes", "xyz".chars().all(|axis| homed.contains(axis)), &toolhead["homed_axes"]),
        ];
        if let Some((what, _, value)) = checks.iter().find(|(_, is_ours, _)| !is_ours) {
            return Err(foreign(what, value));
        }

        // The guard: stop before the host can be late
        let stalls = toolhead["stalls"].as_u64().unwrap_or(0);
        if watch.is_feeding && stalls > watch.stalls.unwrap_or(stalls) {
            return Err(Failure::with(Code::HostOverloaded, json!({ "what": "stall" })));
        }
        watch.stalls = Some(stalls);
        if let (Some(planned), Some(now)) = (toolhead["print_time"].as_f64(), toolhead["estimated_print_time"].as_f64())
        {
            let lead = planned - now;
            watch.is_armed |= watch.is_feeding && lead >= LEAD_ARMED;
            if watch.is_feeding && watch.is_armed && lead < LEAD_LOW {
                return Err(Failure::with(Code::HostOverloaded, json!({ "what": "lead", "seconds": lead })));
            }
        }
        let time = update.eventtime;
        if let Some(used) = used {
            self.load.push_back((time, used));
            while self.load.front().is_some_and(|(first, _)| time - first > 2.0 * LOAD_SECONDS) {
                self.load.pop_front();
            }
            if let Some((first, used_before)) = self.load.front()
                && time - first >= LOAD_SECONDS
                && (used - used_before) / (time - first) > MAX_HOST_LOAD
            {
                return Err(Failure::with(
                    Code::HostOverloaded,
                    json!({ "what": "processor", "share": (used - used_before) / (time - first) }),
                ));
            }
        }
        Ok(())
    }

    fn follow_moves(&mut self, moves: PlannedMoves) -> Result<(), Failure> {
        let Some(recording) = &mut self.recording else { return Ok(()) };
        for (time, seconds, start_speed, accel, _, direction) in moves.data {
            recording.follower.push(time, seconds, start_speed, accel, direction)?;
        }
        Ok(())
    }

    fn record_samples(&mut self, chip: Option<usize>, batch: Batch) -> Result<(), Failure> {
        let (Some(recording), Some(recorder)) = (&mut self.recording, &mut self.recorder) else { return Ok(()) };
        if chip != Some(recording.chip) {
            return Ok(());
        }
        self.last_samples = Instant::now();
        let counters = [batch.errors, batch.overflows];
        recording.counters = Some((recording.counters.map_or(counters, |(first, _)| first), counters));
        let batch = batch.data;
        if let Some(last) = batch.last() {
            recording.last_time = last[0];
        }
        let until = recording.until.unwrap_or(f64::MAX);
        let samples: Vec<Sample> =
            batch.into_iter().filter(|sample| sample[0] >= recording.from && sample[0] <= until).collect();
        let (Some(first), Some(last)) = (samples.first(), samples.last()) else { return Ok(()) };

        let file_error = |_| Failure::with(Code::FileError, json!({ "what": "recording" }));
        let measurement = &self.measurements[recording.measurement];
        if !recording.is_started {
            // The rate of the config, else the one of the first samples
            let measured = (samples.len() - 1) as f64 / (last[0] - first[0]);
            let rate = self.rates[recording.chip].unwrap_or(measured);
            recorder.measurement(&measurement.name, measurement.subject, rate).map_err(file_error)?;
            self.live.feed(Chunk::Measurement {
                name: measurement.name.clone(),
                subject: measurement.subject,
                nominal_rate: rate,
            });
            recording.is_started = true;
        }
        recorder.samples(&samples).map_err(file_error)?;
        if let Some(frame) = self.live.feed(Chunk::Samples(samples))
            && self.last_frame.elapsed() >= FRAME_INTERVAL
        {
            self.last_frame = Instant::now();
            // A frame that nobody reads is not a reason to stop: the next status tells
            let _ = (self.emit)(&Event::Frame { frame: &frame });
        }
        Ok(())
    }
}

/// A setting that only the answer of a command gives: what sets it for the test, and what puts it back
#[derive(Default)]
struct Setting {
    change: Option<String>,
    restore: Option<String>,
}

struct Run<'a> {
    request: &'a Request,
    stop: &'a Stop,
    printer: &'a Printer,
    sequence: &'a Sequence,
    session: Session,
    monitor: Monitor<'a>,
    /// Accelerometers of the test, in the order of their streams
    chips: Vec<String>,
}

/// Run a test. The printer is restored in every case once something was changed
pub fn run(request: &Request, stop: &Stop, emit: &mut Emit) -> Result<(), Failure> {
    let status = |emit: &mut Emit, step| emit(&Event::Status { step }).map_err(|_| Failure::new(Code::OutputError));
    status(emit, Progress::Reading)?;
    if journal::read(&request.journal)?.is_some() {
        return Err(Failure::with(Code::NotRestored, json!({ "journal": request.journal })));
    }
    let mut session = Session::open(&request.socket)?;
    let printer = printer::read(&mut session)?;
    printer.check_startable()?;

    status(emit, Progress::Checking)?;
    let test = complete(&request.test, &printer)?;
    let sequence = sequence::prepare(&test, &printer.machine, printer.position, &printer.names)?;
    let mut chips: Vec<String> = Vec::new();
    for measurement in &sequence.plan.measurements {
        printer.stream(&measurement.accelerometer)?;
        if !chips.contains(&measurement.accelerometer) {
            chips.push(measurement.accelerometer.clone());
        }
    }
    let hello = Event::Hello {
        test: &test,
        host: printer.host,
        measurements: sequence.plan.measurements.len(),
        lines: sequence.lines,
        seconds: sequence.seconds(),
        stop_seconds: IN_FLIGHT as f64 * 2.0 * PIECE_SECONDS + BUFFER_SECONDS,
    };
    emit(&hello).map_err(|_| Failure::new(Code::OutputError))?;

    probe(&mut session, &mut Nobody)?;

    let date = timestamp(SystemTime::now());
    // The tests of two axes are two different tests: their files never take the place of each other
    let axis = json!(test)["axis"].as_str().map(str::to_string);
    let name = axis.as_ref().map_or(test.kind().to_string(), |axis| format!("{}_{axis}", test.kind()));
    let base = format!("{name}_{date}");
    let recording = request.recordings.join(format!("{base}.stdata"));
    let unfinished = recording.with_extension(UNFINISHED);
    let rates = chips.iter().map(|chip| printer.accelerometers.get(chip).and_then(|(rate, _)| *rate)).collect();
    let monitor = Monitor {
        emit,
        measurements: &sequence.plan.measurements,
        console: None,
        status: json!({}),
        watch: None,
        recorder: None,
        recording: None,
        rates,
        live: Live::new(shaketune_core::analyses::input_shaper::Parameters::default().max_freq),
        last_frame: Instant::now(),
        last_samples: Instant::now(),
        load: VecDeque::new(),
        trouble: None,
    };
    let mut run = Run { request, stop, printer: &printer, sequence: &sequence, session, monitor, chips };
    let settings = run.listen()?;

    let state = format!("SHAKETUNE_{}", SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |time| time.as_secs()));
    let (changes, restores) = run.scripts(&state, &settings);
    if let Err(failure) = run.start(&test, &unfinished, &restores) {
        let _ = fs::remove_file(&unfinished);
        return Err(failure);
    }

    // What the host told by itself is the cause of a late answer: a print that starts for example
    let measured = run.measure(&changes, &recording).map_err(|failure| run.monitor.trouble.take().unwrap_or(failure));
    let _ = (run.monitor.emit)(&Event::Status { step: Progress::Restoring });
    let print_started = matches!(&measured, Err(failure) if failure.code == Code::PrintStarted);
    let restored = run.restore(&restores, print_started);
    let Run { monitor: Monitor { emit, .. }, .. } = run;
    if let Err(failure) = measured {
        let _ = fs::remove_file(&unfinished);
        return Err(match restored {
            Ok(()) => failure,
            Err(mut not_restored) => {
                not_restored.values["after"] = json!(failure.code.id());
                not_restored
            }
        });
    }
    let named = fs::rename(&unfinished, &recording).map_err(file_error(&recording));
    restored?;
    named?;
    remove_old_recordings(&request.recordings, &name);

    status(emit, Progress::Analyzing)?;
    let written = |emit: &mut Emit, event: &Event| emit(event).map_err(|_| Failure::new(Code::OutputError));
    written(emit, &Event::Recording { path: &recording })?;
    let history = request.results.join("history.jsonl");
    let mut entry = json!({ "date": date, "test": test.kind(), "axis": axis, "recording": recording });
    append(&history, &entry)?;

    let file = File::open(&recording).map_err(file_error(&recording))?;
    let report = shaketune_core::analyze_json(file, &sequence.plan.analysis.to_string()).map_err(|error| {
        Failure::with(
            Code::AnalysisFailed,
            json!({ "code": error.code(), "values": error.values(), "recording": recording }),
        )
    })?;
    let result = request.results.join(format!("{base}.json"));
    let temporary = result.with_extension("tmp");
    let content = serde_json::to_string(&report).map_err(|_| Failure::new(Code::AnalysisFailed))?;
    fs::write(&temporary, content).and_then(|()| fs::rename(&temporary, &result)).map_err(file_error(&result))?;
    for warning in &report.warnings {
        let code =
            serde_json::to_value(warning).ok().and_then(|code| code.as_str().map(str::to_string)).unwrap_or_default();
        written(emit, &Event::Warning { code: &code })?;
    }
    let (movement, version) = sequence.plan.movement;
    entry["result"] = json!(result);
    entry["summary"] = json!(report.summary);
    entry["core_version"] = json!(report.core_version);
    entry["schema"] = json!(report.schema);
    entry["movement"] = json!({ "name": movement, "version": version });
    append(&history, &entry)?;
    written(emit, &Event::Result { path: &result, summary: json!(report.summary) })?;
    status(emit, Progress::Done)
}

fn file_error(path: &Path) -> impl Fn(std::io::Error) -> Failure + '_ {
    move |error| Failure::with(Code::FileError, json!({ "path": path, "error": error.kind().to_string() }))
}

/// A script waits for the one that runs: a late answer to an empty one means that another command runs
fn probe(session: &mut Session, listener: &mut dyn Listener) -> Result<(), Failure> {
    session.script("", PROBE_TIMEOUT, listener).map_err(|failure| match failure.code {
        Code::LateAnswer => Code::HostBusy.into(),
        _ => failure,
    })
}

fn is_near(left: &Point, right: &Point, tolerance: f64) -> bool {
    (0..3).all(|axis| (left[axis] - right[axis]).abs() <= tolerance)
}

/// Where the host says that the toolhead is, and where G-code reads it. A line only goes where it says when both
/// are the same place, which a `G92` or a transformation of the host would change
fn places(status: &Value) -> [Point; 2] {
    [&status["toolhead"]["position"], &status["gcode_move"]["gcode_position"]]
        .map(|position| printer::numbers(position).unwrap_or([f64::NAN; 3]))
}

/// The line that stays in place and tells G-code where the toolhead is, when it does not know. A module of the host
/// can move the toolhead without a word, as its resonance test does, and the next line would go there from the old
/// place. Nothing is written when a `G92` shifts the G-code: the line would not stay in place
fn align(status: &Value, names: &Names) -> Option<String> {
    let [toolhead, gcode] = places(status);
    let last: Point = printer::numbers(&status["gcode_move"]["position"])?;
    if !is_near(&last, &gcode, 1e-6) {
        return None;
    }
    let words: String = (0..3)
        .filter(|&axis| (toolhead[axis] - gcode[axis]).abs() > TRANSFORM_TOLERANCE)
        .map(|axis| format!(" {}{:.8}", ["X", "Y", "Z"][axis], toolhead[axis]))
        .collect();
    (!words.is_empty()).then(|| format!("{}{words} F{ALIGN_FEEDRATE}", names.of("G1")))
}

/// Remove the recordings of a test but its newest ones. Only the files that `run` named for this test count: a file
/// of another name, as the ones of version 7 have, is never removed
fn remove_old_recordings(folder: &Path, test: &str) {
    let is_of_test = |path: &PathBuf| {
        let name = path.file_name().and_then(|name| name.to_str());
        let date = name.and_then(|name| name.strip_prefix(test)?.strip_prefix('_')?.strip_suffix(".stdata"));
        date.is_some_and(is_date)
    };
    let mut recordings: Vec<PathBuf> =
        fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path()).filter(is_of_test).collect();
    // The date of a recording is in its name
    recordings.sort();
    for old in recordings.iter().rev().skip(KEPT_RECORDINGS) {
        let _ = fs::remove_file(old);
    }
}

/// Whether a text is a date as `timestamp` writes it
fn is_date(text: &str) -> bool {
    let is_expected = |(index, byte): (usize, u8)| if index == 8 { byte == b'_' } else { byte.is_ascii_digit() };
    text.len() == 15 && text.bytes().enumerate().all(is_expected)
}

/// Add a line to the history. A line that was cut by a power loss stays alone on its own line
fn append(history: &Path, entry: &Value) -> Result<(), Failure> {
    let ends_well = fs::read(history).map_or(true, |content| content.last().is_none_or(|last| *last == b'\n'));
    let mut file = OpenOptions::new().create(true).append(true).open(history).map_err(file_error(history))?;
    let line = format!("{}{entry}\n", if ends_well { "" } else { "\n" });
    file.write_all(line.as_bytes()).map_err(file_error(history))
}

/// Date and time of the files, in universal time: 20270101_173000
fn timestamp(time: SystemTime) -> String {
    let seconds = time.duration_since(UNIX_EPOCH).map_or(0, |time| time.as_secs());
    // Days since 1970 to a date of the calendar, by the algorithm of Howard Hinnant
    let days = seconds / 86_400 + 719_468;
    let (era, day_of_era) = (days / 146_097, days % 146_097);
    let year_of_era = (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month + 2) / 5 + 1;
    let (month, year) =
        if month < 10 { (month + 3, year_of_era + era * 400) } else { (month - 9, year_of_era + era * 400 + 1) };
    let (hour, minute, second) = (seconds % 86_400 / 3_600, seconds % 3_600 / 60, seconds % 60);
    format!("{year:04}{month:02}{day:02}_{hour:02}{minute:02}{second:02}")
}

/// The test of a request, with the proposed value of everything that it does not give
pub fn complete(given: &Value, printer: &Printer) -> Result<Test, Failure> {
    let invalid =
        |error: serde_json::Error| Failure::with(Code::InvalidParameter, json!({ "detail": error.to_string() }));
    let mut proposed = Vec::new();
    let mut refusal = None;
    for proposal in Test::proposals(&printer.setup()).into_iter().filter(|proposal| given["kind"] == proposal.kind) {
        match proposal.proposed.and_then(|(test, _)| serde_json::to_value(test).map_err(invalid)) {
            Ok(test) => proposed.push(test),
            Err(failure) => refusal = Some(failure),
        }
    }
    // The proposal of the same axis, when there is one for each axis
    let same_axis = proposed.iter().position(|test| given.get("axis").is_some_and(|axis| *axis == test["axis"]));
    if !proposed.is_empty() {
        let mut merged = proposed.swap_remove(same_axis.unwrap_or(0));
        if let (Some(merged), Some(given)) = (merged.as_object_mut(), given.as_object()) {
            merged.extend(given.clone());
        }
        return serde_json::from_value(merged).map_err(invalid);
    }
    // Nothing can be proposed: the request must give everything
    serde_json::from_value(given.clone()).map_err(|error| refusal.unwrap_or_else(|| invalid(error)))
}

/// The settings of an input shaper in the answer of the host: "shaper_type_x:mzv shaper_freq_x:53.400 ..."
fn read_shaper(console: &[String]) -> Vec<(String, String)> {
    let words = console.iter().flat_map(|line| line.split_whitespace());
    let settings =
        words.filter_map(|word| word.split_once(':')).filter(|(name, value)| is_plain(name) && is_plain(value));
    settings.map(|(name, value)| (name.to_uppercase(), value.to_string())).collect()
}

/// The skew of each plane in the answer of the host: "XY Skew: 0.005700 radians, 0.33 degrees"
fn read_skew(console: &[String]) -> Option<[f64; 3]> {
    let skew = |plane: &str| {
        let value = console.iter().find_map(|line| line.trim().strip_prefix(plane)?.strip_prefix(" Skew:"))?;
        value.split_whitespace().next()?.parse::<f64>().ok().filter(|skew| skew.is_finite())
    };
    Some([skew("XY")?, skew("XZ")?, skew("YZ")?])
}

/// The limits of each axis of the kinematics of Kalico: "x,y,z max_accels: [5000.0, 3000.0, 100.0]"
fn read_axis_limits(console: &[String], name: &str) -> Option<[f64; 2]> {
    let line = console.iter().find_map(|line| line.split_once(name))?.1;
    let mut numbers =
        line.split(|c: char| !c.is_ascii_digit() && c != '.').filter_map(|number| number.parse::<f64>().ok());
    Some([numbers.next()?, numbers.next()?])
        .filter(|limits| limits.iter().all(|limit| limit.is_finite() && *limit > 0.0))
}

impl Run<'_> {
    fn command(&self, name: &'static str) -> &str {
        self.printer.names.of(name)
    }

    fn read_console(&mut self, script: &str) -> Result<Vec<String>, Failure> {
        self.monitor.console = Some(Vec::new());
        let answered = self.session.script(script, PREPARE_TIMEOUT, &mut self.monitor);
        let console = self.monitor.console.take().unwrap_or_default();
        answered.map(|()| console)
    }

    /// Ask the host to send something by itself. The monitor listens meanwhile: a state is only told once
    fn subscribe(&mut self, method: &str, mut params: Value, template: Value) -> Result<Value, Failure> {
        params["response_template"] = template;
        self.session.call(method, params, PREPARE_TIMEOUT, &mut self.monitor)
    }

    /// Step 4: nothing is changed, but the host now sends its console, its state, its moves and the samples
    fn listen(&mut self) -> Result<[Setting; 3], Failure> {
        self.subscribe("gcode/subscribe_output", json!({}), json!({ "key": "output" }))?;

        let objects = json!({
            "webhooks": ["state"], "print_stats": ["state"], "pause_resume": null, "virtual_sdcard": ["is_active"],
            "gcode_move": ["absolute_coordinates", "speed_factor", "homing_origin", "gcode_position"],
            "toolhead": ["max_velocity", "max_accel", "minimum_cruise_ratio", "homed_axes", "stalls", "print_time", "estimated_print_time"],
            "system_stats": ["cputime"],
        });
        let first = self.subscribe("objects/subscribe", json!({ "objects": objects }), json!({ "key": "status" }))?;
        if first["status"].is_object() {
            self.monitor.status = first["status"].clone();
        }
        self.subscribe("motion_report/dump_trapq", json!({ "name": "toolhead" }), json!({ "key": "moves" })).map_err(
            |failure| {
                let detail = json!({ "missing": "motion_report", "detail": failure.values["message"] });
                Failure::with(Code::HostTooOld, detail)
            },
        )?;
        for (index, chip) in self.chips.clone().iter().enumerate() {
            let (method, sensor) = self.printer.stream(chip)?;
            let template = json!({ "key": "samples", "chip": index });
            let header = self.subscribe(&method, json!({ "sensor": sensor }), template).map_err(|failure| {
                Failure::with(
                    Code::AccelerometerWithoutStream,
                    json!({ "accelerometer": chip, "detail": failure.values["message"] }),
                )
            })?;
            if header["header"].as_array().is_none_or(|columns| columns.len() != 4 || columns[0] != "time") {
                return Err(Failure::with(
                    Code::AccelerometerWithoutStream,
                    json!({ "accelerometer": chip, "header": header["header"] }),
                ));
            }
        }

        // The host is free and the streams run: the commands below change nothing, they only answer
        let mut shaper = Setting::default();
        if self.printer.has_input_shaper && self.sequence.plan.disable_input_shaper {
            let command = self.command("SET_INPUT_SHAPER").to_string();
            let settings = read_shaper(&self.read_console(&command)?);
            let frequencies: Vec<&str> = settings
                .iter()
                .map(|(name, _)| name.as_str())
                .filter(|name| name.starts_with("SHAPER_FREQ_"))
                .collect();
            if frequencies.is_empty() {
                return Err(Failure::with(Code::UnreadableSetting, json!({ "setting": "input_shaper" })));
            }
            let off: Vec<String> = frequencies.iter().map(|name| format!("{name}=0")).collect();
            let on: Vec<String> = settings.iter().map(|(name, value)| format!("{name}={value}")).collect();
            shaper = Setting {
                change: Some(format!("{command} {}", off.join(" "))),
                restore: Some(format!("{command} {}", on.join(" "))),
            };
        }

        let mut axis_limits = Setting::default();
        if self.printer.machine.has_axis_limits() {
            let command = self.command("SET_KINEMATICS_LIMIT").to_string();
            let console = self.read_console(&command)?;
            let unreadable = || Failure::with(Code::UnreadableSetting, json!({ "setting": "kinematics_limits" }));
            let [x, y] = read_axis_limits(&console, "max_accels:").ok_or_else(unreadable)?;
            let scale = u8::from(console.iter().any(|line| line.contains("scale with")));
            let mut restore = format!("{command} X_ACCEL={x} Y_ACCEL={y} SCALE={scale}");
            if let Some([x, y]) = read_axis_limits(&console, "max_velocities:") {
                restore.push_str(&format!(" X_VELOCITY={x} Y_VELOCITY={y}"));
            }
            // Twice what the test needs: a diagonal gets 0.7 of the limits of its axes
            let machine = &self.printer.machine;
            let (accel, velocity) =
                (2.0 * self.sequence.plan.max_accel.max(machine.max_accel), 2.0 * machine.max_velocity);
            let change = format!(
                "{command} X_ACCEL={accel} Y_ACCEL={accel} X_VELOCITY={velocity} Y_VELOCITY={velocity} SCALE=0"
            );
            axis_limits = Setting { change: Some(change), restore: Some(restore) };
        }

        let mut skew = Setting::default();
        if self.printer.has_skew_correction {
            let command = self.command("GET_CURRENT_SKEW").to_string();
            let console = self.read_console(&command)?;
            let unreadable = || Failure::with(Code::UnreadableSetting, json!({ "setting": "skew_correction" }));
            let active = read_skew(&console).ok_or_else(unreadable)?;
            // A skew moves the toolhead away from the lines, and only a profile of the config gives it again
            if active != [0.0; 3] {
                let is_active = |saved: &[f64; 3]| (0..3).all(|plane| (saved[plane] - active[plane]).abs() < 1e-6);
                let profile = self.printer.skew_profile.as_ref().filter(|(_, saved)| is_active(saved));
                let (name, _) = profile.ok_or(Code::UnnamedSkew)?;
                skew = Setting {
                    change: Some(format!("{} CLEAR=1", self.command("SET_SKEW"))),
                    restore: Some(format!("{} LOAD={name}", self.command("SKEW_PROFILE"))),
                };
            }
        }

        Ok([shaper, axis_limits, skew])
    }

    /// The script that prepares the printer, and the lines of the journal that put it back
    fn scripts(&self, state: &str, settings: &[Setting; 3]) -> (Vec<String>, Vec<String>) {
        let printer = self.printer;
        let limits = self.command("SET_VELOCITY_LIMIT");
        let mut changes = vec![
            format!("{} NAME={state}", self.command("SAVE_GCODE_STATE")),
            self.command("G90").to_string(),
            format!("{} S100", self.command("M220")),
            format!("{} X=0 Y=0 Z=0 MOVE=0", self.command("SET_GCODE_OFFSET")),
            format!("{limits} MINIMUM_CRUISE_RATIO=0"),
        ];
        let mut restores = vec![
            format!("{} NAME={state}", self.command("RESTORE_GCODE_STATE")),
            format!(
                "{limits} ACCEL={} MINIMUM_CRUISE_RATIO={}",
                printer.machine.max_accel,
                printer.minimum_cruise_ratio.unwrap_or(0.0)
            ),
        ];
        for setting in settings {
            changes.extend(setting.change.clone());
            restores.extend(setting.restore.clone());
        }
        if let Mesh::Profile(profile) = &printer.mesh {
            changes.push(self.command("BED_MESH_CLEAR").to_string());
            restores.push(format!("{} LOAD={profile}", self.command("BED_MESH_PROFILE")));
        }
        (changes, restores)
    }

    /// Stop at a request, or at the first problem in what the host sent
    fn check(&mut self) -> Result<(), Failure> {
        if let Some(trouble) = self.monitor.trouble.take() {
            return Err(trouble);
        }
        if self.stop.is_requested() {
            return Err(Code::Stopped.into());
        }
        Ok(())
    }

    /// Step 5. Nothing was changed when it fails
    fn start(&mut self, test: &Test, recording: &Path, restores: &[String]) -> Result<(), Failure> {
        let (request, printer) = (self.request, self.printer);
        fs::create_dir_all(&request.recordings).map_err(file_error(&request.recordings))?;
        fs::create_dir_all(&request.results).map_err(file_error(&request.results))?;
        let context = json!({ "host": printer.host, "printer": printer.describe(), "test": test });
        let file = File::create(recording).map_err(file_error(recording))?;
        self.monitor.recorder = Some(Recorder::start(file, &context).map_err(file_error(recording))?);

        journal::write(&request.journal, restores)?;
        probe(&mut self.session, &mut self.monitor).inspect_err(|_| {
            let _ = journal::remove(&request.journal);
        })?;
        // The journal is ours: no other test records, and the other unfinished files are the ones of killed tests
        let files = fs::read_dir(&request.recordings).into_iter().flatten().flatten().map(|entry| entry.path());
        for file in files.filter(|file| file.extension().is_some_and(|kind| kind == UNFINISHED) && file != recording) {
            let _ = fs::remove_file(file);
        }
        Ok(())
    }

    /// Steps 6 and 7. The recording is complete when nothing fails
    fn measure(&mut self, changes: &[String], recording: &Path) -> Result<(), Failure> {
        let (printer, sequence) = (self.printer, self.sequence);
        let _ = (self.monitor.emit)(&Event::Status { step: Progress::Preparing });
        let console = self.read_console(&changes.join("\n"))?;
        let objects = json!({
            "gcode_move": ["absolute_coordinates", "speed_factor", "homing_origin", "gcode_position", "position"],
            "toolhead": ["minimum_cruise_ratio", "position"], "bed_mesh": ["profile_name"],
        });
        let mut status = self.session.query(objects.clone(), &mut self.monitor)?;
        if is_near(&places(&status)[0], &printer.position, POSITION_TOLERANCE)
            && status["gcode_move"]["absolute_coordinates"] == true
            && let Some(line) = align(&status, &printer.names)
        {
            self.session.script(&line, PREPARE_TIMEOUT, &mut self.monitor)?;
            status = self.session.query(objects, &mut self.monitor)?;
        }
        let shaper_is_off = read_shaper(&console)
            .iter()
            .all(|(name, value)| !name.starts_with("SHAPER_FREQ_") || value.parse() == Ok(0.0));
        // The lines are written from where the toolhead was read: it must still be there
        let [toolhead, gcode] = places(&status);
        let is_in_place = is_near(&toolhead, &printer.position, POSITION_TOLERANCE)
            && is_near(&gcode, &toolhead, TRANSFORM_TOLERANCE);
        let checks = [
            ("absolute_coordinates", status["gcode_move"]["absolute_coordinates"] == true),
            ("speed_factor", status["gcode_move"]["speed_factor"].as_f64() == Some(1.0)),
            ("homing_origin", printer::numbers(&status["gcode_move"]["homing_origin"]) == Some([0.0; 3])),
            ("minimum_cruise_ratio", status["toolhead"]["minimum_cruise_ratio"].as_f64() == Some(0.0)),
            ("bed_mesh", status["bed_mesh"]["profile_name"].as_str().is_none_or(str::is_empty)),
            ("input_shaper", shaper_is_off),
            ("position", is_in_place),
        ];
        if let Some((what, _)) = checks.iter().find(|(_, is_prepared)| !is_prepared) {
            return Err(Failure::with(Code::PreparationFailed, json!({ "what": what })));
        }

        // The moves stay between the place of the toolhead and the ones of the test
        let reaches = sequence.steps.iter().flat_map(|step| step.path.reach());
        let area = reaches.fold([[f64::MAX; 3], [f64::MIN; 3]], |[low, high], point| {
            [
                [0, 1, 2].map(|axis| low[axis].min(point[axis] - TRANSFORM_TOLERANCE)),
                [0, 1, 2].map(|axis| high[axis].max(point[axis] + TRANSFORM_TOLERANCE)),
            ]
        });
        let accels = sequence.steps.iter().fold([printer.machine.max_accel; 2], |[low, high], step| {
            [low.min(step.accels[0]), high.max(step.accels[1])]
        });
        self.monitor.watch = Some(Watch {
            max_velocity: printer.machine.max_velocity,
            accels: [accels[0] - 0.01, accels[1] + 0.01],
            area,
            stalls: None,
            is_feeding: false,
            is_armed: false,
        });

        let _ = (self.monitor.emit)(&Event::Status { step: Progress::Measuring });
        let wait = self.command("M400").to_string();
        let settle = format!("{} P{SETTLE}\n{wait}", self.command("G4"));
        for step in &sequence.steps {
            self.check()?;
            self.session.script(&wait, WAIT_MARGIN, &mut self.monitor)?;
            if let Some(index) = step.measurement {
                self.session.script(&settle, WAIT_MARGIN, &mut self.monitor)?;
                self.start_recording(index, step)?;
            }
            self.feed(step)?;
            self.session.script(&wait, WAIT_MARGIN + Duration::from_secs_f64(BUFFER_SECONDS), &mut self.monitor)?;
            if let Some(index) = step.measurement {
                self.end_recording(index, step)?;
            }
        }
        self.check()?;
        self.monitor.watch = None;
        let recorder = self.monitor.recorder.take().ok_or_else(|| Failure::new(Code::FileError))?;
        recorder.end().and_then(|file| file.sync_all()).map_err(file_error(recording))
    }

    fn start_recording(&mut self, index: usize, step: &Step) -> Result<(), Failure> {
        let measurement = &self.sequence.plan.measurements[index];
        let status = self.session.query(
            json!({ "toolhead": ["estimated_print_time", "position"], "gcode_move": ["gcode_position"] }),
            &mut self.monitor,
        )?;
        let [toolhead, gcode] = places(&status);
        if !(is_near(&gcode, &step.path.start, POSITION_TOLERANCE) && is_near(&gcode, &toolhead, TRANSFORM_TOLERANCE)) {
            return Err(foreign("gcode_position", &status["gcode_move"]["gcode_position"]));
        }
        let now = status["toolhead"]["estimated_print_time"].as_f64().ok_or_else(|| Failure::new(Code::HostError))?;
        let event = Event::Measurement {
            name: &measurement.name,
            subject: measurement.subject,
            index: index + 1,
            count: self.sequence.plan.measurements.len(),
            seconds: step.seconds,
        };
        (self.monitor.emit)(&event).map_err(|_| Failure::new(Code::OutputError))?;
        self.monitor.last_samples = Instant::now();
        self.monitor.recording = Some(Recording {
            measurement: index,
            chip: self.chips.iter().position(|chip| *chip == measurement.accelerometer).unwrap_or(usize::MAX),
            from: now,
            until: None,
            is_started: false,
            last_time: f64::MIN,
            counters: None,
            follower: Follower::new(&step.moves, step.path.direction, now),
        });
        Ok(())
    }

    /// Send the pieces of a step, with a few of them waiting in the host
    fn feed(&mut self, step: &Step) -> Result<(), Failure> {
        if let Some(watch) = &mut self.monitor.watch {
            watch.is_armed = false;
        }
        let mut in_flight: VecDeque<(u64, Instant)> = VecDeque::new();
        let mut pieces = step.pieces.iter();
        let mut is_sent = false;
        loop {
            if let Err(failure) = self.check() {
                return Err(self.find_cause(failure, in_flight.front().map(|(_, sent)| *sent)));
            }
            while in_flight.len() < IN_FLIGHT && !is_sent {
                match pieces.next() {
                    Some(piece) => in_flight.push_back((
                        self.session.send("gcode/script", json!({ "script": piece.script }))?,
                        Instant::now(),
                    )),
                    None => is_sent = true,
                }
            }
            if let Some(watch) = &mut self.monitor.watch {
                watch.is_feeding = !is_sent;
            }
            let Some((_, oldest)) = in_flight.front() else { return Ok(()) };
            if oldest.elapsed() > LATE_ANSWER {
                return Err(Failure::with(Code::LateAnswer, json!({ "seconds": oldest.elapsed().as_secs_f64() })));
            }
            if self.monitor.recording.is_some() && self.monitor.last_samples.elapsed() > SAMPLES_TIMEOUT {
                return Err(Code::NoSamples.into());
            }
            let deadline = *oldest + LATE_ANSWER;
            match self.session.next(
                deadline.min(Instant::now() + Duration::from_millis(250)),
                Some(self.stop),
                &mut self.monitor,
            )? {
                Some((id, Ok(_))) => in_flight.retain(|(sent, _)| *sent != id),
                Some((_, Err(message))) => return Err(Failure::with(Code::HostError, json!({ "message": message }))),
                None => {}
            }
        }
    }

    /// The toolhead also runs out of moves when the command of somebody else holds the host: the oldest piece, sent
    /// at the given time, then stays without an answer
    fn find_cause(&mut self, failure: Failure, oldest: Option<Instant>) -> Failure {
        let (Some(sent), Code::MovesDiffer | Code::HostOverloaded) = (oldest, failure.code) else { return failure };
        let Ok(None) = self.session.next(Instant::now() + HELD_ANSWER, None, &mut self.monitor) else {
            return failure;
        };
        let print = self.monitor.trouble.take().filter(|trouble| trouble.code == Code::PrintStarted);
        print.unwrap_or_else(|| Failure::with(Code::LateAnswer, json!({ "seconds": sent.elapsed().as_secs_f64() })))
    }

    /// Wait for the last samples and moves of a measurement, then write what is known at its end
    fn end_recording(&mut self, index: usize, step: &Step) -> Result<(), Failure> {
        let status = self.session.query(json!({ "toolhead": ["estimated_print_time"] }), &mut self.monitor)?;
        let now = status["toolhead"]["estimated_print_time"].as_f64().ok_or_else(|| Failure::new(Code::HostError))?;
        let deadline = Instant::now() + TAIL_TIMEOUT;
        loop {
            let recording = self.monitor.recording.as_mut().ok_or_else(|| Failure::new(Code::NoSamples))?;
            recording.until = Some(now);
            if (recording.last_time >= now && recording.follower.is_complete()) || Instant::now() >= deadline {
                break;
            }
            self.session.next(Instant::now() + Duration::from_millis(50), None, &mut self.monitor)?;
            self.check()?;
        }
        let recording = self.monitor.recording.take().ok_or_else(|| Failure::new(Code::NoSamples))?;
        if !recording.is_started || recording.last_time < now {
            return Err(Failure::with(
                Code::NoSamples,
                json!({ "measurement": self.sequence.plan.measurements[index].name }),
            ));
        }
        let first_move = recording.follower.finish()?.ok_or_else(|| Failure::new(Code::MovesDiffer))?;
        // Where the first move is in the segments: after the rest that starts some measurements
        let rest: f64 = step.moves.iter().take_while(|segment| segment.is_rest()).map(|segment| segment.seconds).sum();
        let start = first_move - rest;

        let measurement = &self.sequence.plan.measurements[index];
        let chip = &measurement.accelerometer;
        let (first, last) = recording.counters.unwrap_or_default();
        let mut details = json!({
            "sensor": {
                "name": chip,
                "rate": self.monitor.rates[recording.chip],
                "axes_map": self.printer.accelerometers.get(chip).and_then(|(_, axes_map)| axes_map.clone()),
                "errors": last[0].saturating_sub(first[0]),
                "overflows": last[1].saturating_sub(first[1]),
            },
        });
        if let Some(periods) = &measurement.steady_periods {
            details["steady_periods"] =
                json!(periods.iter().map(|[from, to]| [start + from, start + to]).collect::<Vec<_>>());
        }
        let recorder = self.monitor.recorder.as_mut().ok_or_else(|| Failure::new(Code::FileError))?;
        let written = recorder
            .segments(self.sequence.plan.movement, step.path.direction, start, &step.moves)
            .and_then(|()| recorder.details(details));
        written.map_err(|_| Failure::with(Code::FileError, json!({ "what": "recording" })))
    }

    /// Step 8: after the moves already sent, the journal
    fn restore(&mut self, restores: &[String], print_started: bool) -> Result<(), Failure> {
        self.monitor.watch = None;
        self.monitor.recording = None;
        let mut lines = vec![self.command("M400").to_string()];
        lines.extend_from_slice(restores);
        // The first lines of the print may have run on a printer prepared for a test: it must not go on
        if print_started && self.printer.has_virtual_sdcard {
            lines.push(self.command("SDCARD_RESET_FILE").to_string());
        }
        let played = play(&mut self.session, &lines).or_else(|_| {
            // The moves already sent are made without us: a new connection can still put the settings back
            let mut session = Session::open(&self.request.socket)?;
            play(&mut session, &lines)
        });
        finish_restore(played, &self.request.journal)?;
        let _ = (self.monitor.emit)(&Event::Status { step: Progress::Restored });
        Ok(())
    }
}

/// Send every line at once, each as its own script, then wait for their answers. The host keeps them in their order
/// behind what it runs, and runs them whatever happens to the program: nothing of anybody else comes between them,
/// and one refused line does not keep the others from running. The refused lines are returned. It only fails when
/// the host is gone
fn play(session: &mut Session, lines: &[String]) -> Result<Vec<Value>, Failure> {
    let mut waiting: Vec<(u64, &String)> = session.send_scripts(lines)?.into_iter().zip(lines).collect();
    let (mut refused, mut ping) = (Vec::new(), None);
    while !waiting.is_empty() {
        match session.next(Instant::now() + QUERY_TIMEOUT, None, &mut Nobody)? {
            Some((id, _)) if ping == Some(id) => ping = None,
            Some((id, answer)) => {
                let line = waiting.iter().position(|(sent, _)| *sent == id).map(|index| waiting.remove(index).1);
                if let (Some(line), Err(message)) = (line, answer) {
                    refused.push(json!({ "line": line, "message": message }));
                }
            }
            // Another command can keep the lines waiting for minutes. A host that is alive still answers a query
            None if ping.is_some() => {
                return Err(Failure::with(Code::LateAnswer, json!({ "method": "objects/query" })));
            }
            None => ping = Some(session.send("objects/query", json!({ "objects": { "webhooks": ["state"] } }))?),
        }
    }
    Ok(refused)
}

/// The journal is kept when its lines could not be sent: they can be played later
fn finish_restore(played: Result<Vec<Value>, Failure>, journal: &Path) -> Result<(), Failure> {
    let refused = played.map_err(|failure| {
        Failure::with(Code::RestoreFailed, json!({ "journal": journal, "reason": failure.code.id() }))
    })?;
    journal::remove(journal)?;
    if refused.is_empty() { Ok(()) } else { Err(Failure::with(Code::RestoreFailed, json!({ "refused": refused }))) }
}

/// Play the journal that a test left when the program died
pub fn restore(socket: &Path, journal: &Path, emit: &mut Emit) -> Result<(), Failure> {
    let status = |emit: &mut Emit, step| emit(&Event::Status { step }).map_err(|_| Failure::new(Code::OutputError));
    let Some(lines) = journal::read(journal)? else {
        return status(emit, Progress::NothingToRestore);
    };
    let Some((state, settings)) = lines.split_first() else {
        journal::remove(journal)?;
        return status(emit, Progress::NothingToRestore);
    };
    let mut session = Session::open(socket)?;
    let printer = printer::read(&mut session)?;
    if printer.is_printing {
        return Err(Code::Printing.into());
    }
    // The host only knows the saved state of the first line when it did not restart since the test
    let refused = play(&mut session, &[printer.names.of("M400").to_string(), state.clone()])?;
    if let Some(refusal) = refused.first() {
        if !refusal["message"].as_str().is_some_and(|message| message.to_lowercase().contains("unknown")) {
            return Err(Failure::with(Code::RestoreFailed, json!({ "journal": journal, "refused": refused })));
        }
        journal::remove(journal)?;
        return status(emit, Progress::NothingToRestore);
    }
    finish_restore(play(&mut session, settings), journal)?;
    status(emit, Progress::Restored)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    /// The processor share that the guard sees of a host that uses `load` of a processor for 30 s, as a real host
    /// tells it: its state four times per second, with a processor time that it only counts once per second
    fn guarded(load: f64) -> Option<f64> {
        let mut emit = |_: &Event| Ok(());
        let mut monitor = Monitor {
            emit: &mut emit,
            measurements: &[],
            console: None,
            // What the host answered when the state was asked for, with a processor time counted before
            status: json!({
                "webhooks": { "state": "ready" }, "print_stats": { "state": "standby" },
                "gcode_move": {
                    "absolute_coordinates": true, "speed_factor": 1.0, "homing_origin": [0.0, 0.0, 0.0, 0.0],
                    "gcode_position": [150.0, 150.0, 20.0, 0.0],
                },
                "toolhead": {
                    "max_velocity": 300.0, "max_accel": 5000.0, "minimum_cruise_ratio": 0.0, "homed_axes": "xyz",
                    "stalls": 0,
                },
                "system_stats": { "cputime": 0.0 },
            }),
            watch: Some(Watch {
                max_velocity: 300.0,
                accels: [0.0, 10_000.0],
                area: [[0.0; 3], [300.0; 3]],
                stalls: None,
                is_feeding: true,
                is_armed: false,
            }),
            recorder: None,
            recording: None,
            rates: Vec::new(),
            live: Live::new(200.0),
            last_frame: Instant::now(),
            last_samples: Instant::now(),
            load: VecDeque::new(),
            trouble: None,
        };
        for tick in 0..120 {
            // The state is sent 50 ms before the host counts its processor time again
            let time = 0.95 + 0.25 * f64::from(tick);
            let mut status = json!({ "toolhead": { "print_time": time + 1.0, "estimated_print_time": time } });
            if tick % 4 == 1 {
                status["system_stats"] = json!({ "cputime": load * time.floor() });
            }
            let update = StatusUpdate { eventtime: time, status: status.as_object().unwrap().clone() };
            if let Err(failure) = monitor.update_status(update) {
                assert_eq!((failure.code, &failure.values["what"]), (Code::HostOverloaded, &json!("processor")));
                return failure.values["share"].as_f64();
            }
        }
        None
    }

    #[test]
    fn the_guard_of_the_load_measures_between_two_counts_of_the_host() {
        assert_eq!(guarded(0.8), None);
        assert_eq!(guarded(0.92), None);
        assert!(guarded(0.95).is_some_and(|share| (share - 0.95).abs() < 0.01));
    }
}
