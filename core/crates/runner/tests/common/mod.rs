//! A fake host for the tests of the runner: the API socket of Klipper, a planner that makes the moves of the G-code
//! it receives, and an accelerometer on a simulated machine with known resonances. Its clock counts its own ticks,
//! faster than a real one, so that a sweep of two minutes takes a few seconds: a processor that is busy slows the
//! printer down with the program, and takes no printer time from it.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::{BTreeMap, VecDeque};
use std::f64::consts::PI;
use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};
use shaketune_runner::planner::{self, Line};

/// Seconds of the printer for each real second, when the processor is free
pub const CLOCK_SPEED: f64 = 16.0;
/// Seconds of the printer between two ticks of its clock
const TICK: f64 = 0.1;
const SAMPLE_RATE: f64 = 3200.0;
const GRAVITY: f64 = 9806.65;
/// Resonance of the toolhead along X, Y and Z, in Hz, with its damping ratio
pub const RESONANCES: [(f64, f64); 3] = [(52.0, 0.06), (38.0, 0.05), (120.0, 0.1)];
/// Distance of a motor between two of its vibrations, in mm: the noise of a motor is at its speed divided by this
const MOTOR_PERIOD: f64 = 1.0;

type Client = Arc<Mutex<UnixStream>>;

/// A move of the planner at a constant acceleration, as the host gives them
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Phase {
    pub time: f64,
    pub seconds: f64,
    pub start_speed: f64,
    pub accel: f64,
    pub start: [f64; 3],
    pub direction: [f64; 3],
}

/// What a test can make go wrong
#[derive(Clone, Debug, Default)]
pub struct Faults {
    /// Real seconds that the host waits before it runs the script with this number of moves already received
    pub late_script: Option<(usize, f64)>,
    /// The script with this number of moves already received is refused
    pub refused_script: Option<usize>,
    /// The connection that sends the moves is closed after this number of moves
    pub closed_after: Option<usize>,
    /// Real seconds before each answer
    pub slow_answers: f64,
    /// The accelerometer stops after this number of batches
    pub samples_stop_after: Option<usize>,
    /// The script with this text waits, and every later one behind it, until a test removes this: another client
    /// holds the host with a long command that arrived just before
    pub held_script: Option<&'static str>,
}

pub struct State {
    pub faults: Faults,
    /// The test is over: the threads of the host end, so that they take no processor from the next test
    is_stopped: bool,
    ticks: u64,
    pub host_state: &'static str,
    pub app: Option<&'static str>,
    pub kinematics: &'static str,
    pub axis_minimum: [f64; 3],
    pub axis_maximum: [f64; 3],
    pub max_z: [f64; 2],
    pub homed_axes: &'static str,
    pub print_state: &'static str,
    pub has_cruise_ratio: bool,
    /// Sections of the config, besides the ones of the printer
    pub settings: BTreeMap<String, Value>,
    /// Share of a processor that the host uses, and the processor time that it counted at the last whole second
    pub load: f64,
    cputime: (f64, f64),
    /// Lines of the print that the host runs when no other command waits
    pub print: VecDeque<String>,
    /// Scripts received and not finished yet, in their order
    pub waiting: Vec<String>,
    // The toolhead, in the coordinates of the machine
    pub position: [f64; 3],
    pub is_absolute: bool,
    pub speed_factor: f64,
    pub offsets: [f64; 3],
    /// What is added to a G-code position: the offsets, and what `G92` left
    pub base: [f64; 3],
    /// Where G-code still reads the toolhead after a module moved it without a word, as the resonance test of the
    /// hosts does, until the next move
    pub stale: Option<[f64; 3]>,
    /// Name of the loaded skew profile, and the skew of the XY plane
    pub skew: (String, f64),
    pub max_velocity: f64,
    pub max_accel: f64,
    pub minimum_cruise_ratio: f64,
    pub axis_limits: ([f64; 2], [f64; 2], bool),
    pub shaper: [(String, f64, f64); 2],
    pub mesh: Option<String>,
    pub saved_states: BTreeMap<String, ([f64; 3], [f64; 3], bool, f64)>,
    pub stalls: u64,
    /// End of the moves that were planned because no line came: a line that comes before it is a stall
    starved_until: Option<f64>,
    /// Lines that the planner can still change
    queue: Vec<Line>,
    /// Speed of the toolhead before the first waiting line, and when the first one arrived
    entry_speed: f64,
    queued_at: f64,
    print_time: f64,
    /// Every move that the planner made
    pub phases: Vec<Phase>,
    /// Every line of G-code received, in its order
    pub lines: Vec<String>,
    pub moves_received: usize,
    // Who listens
    /// With the state that each one already has: only what changed is sent
    status_clients: Vec<(Client, Value, Value, Value)>,
    output_clients: Vec<(Client, Value)>,
    moves_clients: Vec<(Client, Value, usize)>,
    samples_clients: Vec<(Client, Value, usize)>,
    // The simulated machine: position and speed of each resonance, and the time of the next sample
    oscillators: [[f64; 2]; 3],
    sample_time: f64,
    phase_index: usize,
    noise: u64,
}

impl State {
    pub fn now(&self) -> f64 {
        100.0 + self.ticks as f64 * TICK
    }

    /// Where the G-code is, before the skew correction: the toolhead is at `skewed` of it
    fn unskewed(&self) -> [f64; 3] {
        [self.position[0] + self.position[1] * self.skew.1, self.position[1], self.position[2]]
    }

    /// Where G-code reads the toolhead, before its base
    fn last_position(&self) -> [f64; 3] {
        self.stale.unwrap_or_else(|| self.unskewed())
    }

    fn skewed(&self, position: [f64; 3]) -> [f64; 3] {
        [position[0] - position[1] * self.skew.1, position[1], position[2]]
    }

    fn status(&self, objects: &Value) -> Value {
        let mut status = json!({});
        let with_extruder = |point: [f64; 3]| [point[0], point[1], point[2], 0.0];
        for (name, fields) in objects.as_object().into_iter().flatten() {
            let last = self.last_position();
            let mut toolhead = json!({
                "homed_axes": self.homed_axes, "axis_minimum": with_extruder(self.axis_minimum),
                "axis_maximum": with_extruder(self.axis_maximum),
                "position": with_extruder(self.position), "max_velocity": self.max_velocity, "max_accel": self.max_accel, "square_corner_velocity": 5.0,
                "stalls": self.stalls, "print_time": self.print_time, "estimated_print_time": self.now(),
            });
            if self.has_cruise_ratio {
                toolhead["minimum_cruise_ratio"] = json!(self.minimum_cruise_ratio);
            }
            let mut settings = self.settings.clone();
            settings.insert(
                "printer".to_string(),
                json!({ "kinematics": self.kinematics, "max_z_velocity": self.max_z[0], "max_z_accel": self.max_z[1] }),
            );
            let profiles: BTreeMap<&str, Value> = [("default", json!({ "points": [[0.1, 0.2], [0.0, 0.1]] }))].into();
            let mut object = match name.as_str() {
                "toolhead" => toolhead,
                "gcode_move" => json!({
                    "absolute_coordinates": self.is_absolute, "speed_factor": self.speed_factor,
                    "homing_origin": with_extruder(self.offsets), "position": with_extruder(last),
                    "gcode_position": with_extruder([0, 1, 2].map(|axis| last[axis] - self.base[axis])),
                }),
                "print_stats" => json!({ "state": self.print_state }),
                "pause_resume" => json!({ "is_paused": self.print_state == "paused" }),
                "virtual_sdcard" => json!({ "is_active": self.print_state == "printing" }),
                "webhooks" => json!({ "state": self.host_state }),
                "system_stats" => json!({ "cputime": self.cputime.1 }),
                "skew_correction" if self.settings.contains_key("skew_correction") => {
                    json!({ "current_profile_name": self.skew.0 })
                }
                "bed_mesh" => json!({
                    "profile_name": self.mesh.clone().unwrap_or_default(),
                    "probed_matrix": if self.mesh.is_some() { json!([[0.1, 0.2], [0.0, 0.1]]) } else { json!([[]]) },
                    "profiles": profiles,
                }),
                "configfile" => json!({ "settings": settings }),
                _ => json!({}),
            };
            // Only the fields that were asked for, as a real host
            if let (Some(fields), Some(object)) = (fields.as_array(), object.as_object_mut()) {
                object.retain(|field, _| fields.iter().any(|asked| asked == field));
            }
            status[name] = object;
        }
        status
    }

    /// Plan the waiting lines. The last ones are kept while a line that follows could still change them
    fn flush(&mut self, keep_open_end: bool) {
        let planned = planner::plan(&self.queue, self.entry_speed, 5.0);
        let mut count = planned.len();
        if keep_open_end {
            // A move is final once a later one starts at the highest speed that its junction allows
            let mut highest_start_v2 = self.entry_speed * self.entry_speed;
            count = 0;
            for index in 1..planned.len() {
                let (before, after) = (&planned[index - 1], &planned[index]);
                let same_way: f64 = (0..3).map(|axis| before.direction[axis] * after.direction[axis]).sum();
                let reachable = highest_start_v2 + 2.0 * before.distance * before.accel;
                let (speed, speed_before) = (self.queue[index].speed, self.queue[index - 1].speed);
                highest_start_v2 = if same_way > 0.999_999 {
                    (speed * speed).min(speed_before * speed_before).min(reachable)
                } else {
                    0.0
                };
                if after.start_speed * after.start_speed >= highest_start_v2 - 1e-9 {
                    count = index;
                }
            }
        }
        if count == 0 {
            return;
        }
        // The toolhead starts a quarter of a second after the first move when it was at rest
        if self.print_time < self.now() {
            self.print_time = self.now() + 0.25;
        }
        for planned in &planned[..count] {
            let phases = [
                (planned.accel_seconds, planned.start_speed, planned.accel),
                (planned.cruise_seconds, planned.cruise_speed, 0.0),
                (planned.decel_seconds, planned.cruise_speed, -planned.accel),
            ];
            let mut distance = 0.0;
            for (seconds, start_speed, accel) in phases {
                if seconds > 0.0 {
                    let start = [0, 1, 2].map(|axis| planned.start[axis] + distance * planned.direction[axis]);
                    self.phases.push(Phase {
                        time: self.print_time,
                        seconds,
                        start_speed,
                        accel,
                        start,
                        direction: planned.direction,
                    });
                    self.print_time += seconds;
                    distance += (start_speed + accel * seconds / 2.0) * seconds;
                }
            }
        }
        // A kept line starts at the speed that the planner gave to it
        self.entry_speed = planned.get(count).map_or(0.0, |kept| kept.start_speed);
        self.queue.drain(..count);
    }

    /// Acceleration of the toolhead at a time, and its speed along each axis
    fn motion_at(&mut self, time: f64) -> ([f64; 3], [f64; 3]) {
        while self.phases.get(self.phase_index).is_some_and(|phase| phase.time + phase.seconds <= time) {
            self.phase_index += 1;
        }
        match self.phases.get(self.phase_index) {
            Some(phase) if phase.time <= time => {
                let speed = phase.start_speed + phase.accel * (time - phase.time);
                (phase.direction.map(|part| part * phase.accel), phase.direction.map(|part| part * speed))
            }
            _ => ([0.0; 3], [0.0; 3]),
        }
    }

    /// The samples of the accelerometer up to now: the acceleration of the toolhead, what its resonances add, the
    /// vibration of the motors, the gravity and some noise
    fn samples(&mut self) -> Vec<[f64; 4]> {
        const SUBSTEPS: usize = 8;
        let step = 1.0 / (SAMPLE_RATE * SUBSTEPS as f64);
        let now = self.now();
        let mut samples = Vec::new();
        while self.sample_time < now {
            let mut sample = [self.sample_time, 0.0, 0.0, GRAVITY];
            for _ in 0..SUBSTEPS {
                let (accel, speed) = self.motion_at(self.sample_time);
                for axis in 0..3 {
                    let (frequency, damping) = RESONANCES[axis];
                    let omega = 2.0 * PI * frequency;
                    let motor = 40.0
                        * speed[axis].abs().min(1.0)
                        * (2.0 * PI * speed[axis].abs() / MOTOR_PERIOD * self.sample_time).sin();
                    let [position, velocity] = &mut self.oscillators[axis];
                    let relative =
                        -(accel[axis] + motor) - 2.0 * damping * omega * *velocity - omega * omega * *position;
                    *velocity += relative * step;
                    *position += *velocity * step;
                    sample[axis + 1] = accel[axis] + relative + if axis == 2 { GRAVITY } else { 0.0 };
                }
                self.sample_time += step;
            }
            for value in &mut sample[1..] {
                self.noise = self.noise.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                *value += ((self.noise >> 33) as f64 / (1_u64 << 31) as f64 - 0.5) * 20.0;
            }
            samples.push(sample);
        }
        samples
    }
}

fn send(client: &Client, message: &Value) {
    let mut bytes = message.to_string().into_bytes();
    bytes.push(0x03);
    // A client that left does not get its message
    let _ = client.lock().unwrap().write_all(&bytes);
}

fn pushed(template: &Value, params: Value) -> Value {
    let mut message = template.clone();
    message["params"] = params;
    message
}

/// One fake host at a time: its clock is a real one, and a busy processor would make its moves late
static TURN: Mutex<()> = Mutex::new(());

pub struct FakeHost {
    pub socket: PathBuf,
    pub folder: PathBuf,
    state: Arc<Mutex<State>>,
    _turn: MutexGuard<'static, ()>,
}

impl FakeHost {
    /// A CoreXY printer of 300 mm, homed and idle, with an accelerometer, an input shaper and a loaded bed mesh
    pub fn start(name: &str) -> Self {
        let turn = TURN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let folder = std::env::temp_dir().join(format!("shaketune-fake-host-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let socket = folder.join("klippy.sock");
        let settings = [
            ("adxl345", json!({ "rate": 3200, "axes_map": ["x", "y", "z"] })),
            (
                "resonance_tester",
                json!({ "accel_chip": "adxl345", "probe_points": [[150.0, 150.0, 20.0]], "min_freq": 5.0, "max_freq": 135.0, "accel_per_hz": 60.0, "hz_per_sec": 1.0, "sweeping_accel": 400.0, "sweeping_period": 1.2 }),
            ),
            ("input_shaper", json!({ "shaper_type": "mzv" })),
            ("virtual_sdcard", json!({ "path": "~/printer_data/gcodes" })),
            (
                "gcode_macro m204",
                json!({ "rename_existing": "M204.1", "gcode": "SET_VELOCITY_LIMIT ACCEL={params.S}" }),
            ),
        ];
        let state = Arc::new(Mutex::new(State {
            faults: Faults::default(),
            is_stopped: false,
            ticks: 0,
            host_state: "ready",
            app: None,
            kinematics: "corexy",
            // The Z axis goes under the bed, as the one of a printer that probes it
            axis_minimum: [0.0, 0.0, -5.0],
            axis_maximum: [300.0, 300.0, 250.0],
            max_z: [15.0, 350.0],
            homed_axes: "xyz",
            print_state: "standby",
            has_cruise_ratio: true,
            settings: settings.into_iter().map(|(name, options)| (name.to_string(), options)).collect(),
            load: 0.4,
            cputime: (100.0, 0.0),
            print: VecDeque::new(),
            waiting: Vec::new(),
            position: [20.0, 280.0, 80.0],
            is_absolute: false,
            speed_factor: 1.2,
            offsets: [0.0, 0.0, 0.35],
            base: [0.0, 0.0, 0.35],
            stale: None,
            skew: (String::new(), 0.0),
            max_velocity: 300.0,
            max_accel: 7000.0,
            minimum_cruise_ratio: 0.5,
            axis_limits: ([5000.0, 3000.0], [300.0, 200.0], true),
            shaper: [("mzv".to_string(), 53.4, 0.073), ("ei".to_string(), 37.4, 0.071)],
            mesh: Some("default".to_string()),
            saved_states: BTreeMap::new(),
            stalls: 0,
            starved_until: None,
            queue: Vec::new(),
            entry_speed: 0.0,
            queued_at: 0.0,
            print_time: 100.0,
            phases: Vec::new(),
            lines: Vec::new(),
            moves_received: 0,
            status_clients: Vec::new(),
            output_clients: Vec::new(),
            moves_clients: Vec::new(),
            samples_clients: Vec::new(),
            oscillators: [[0.0; 2]; 3],
            sample_time: 100.0,
            phase_index: 0,
            noise: 1,
        }));

        let listener = UnixListener::bind(&socket).unwrap();
        let (scripts, received) = mpsc::channel();
        let for_scripts = Arc::clone(&state);
        thread::spawn(move || run_scripts(&for_scripts, &received));
        let (for_clock, from_print) = (Arc::clone(&state), scripts.clone());
        thread::spawn(move || run_clock(&for_clock, &from_print));
        let for_clients = Arc::clone(&state);
        thread::spawn(move || {
            for stream in listener.incoming().map_while(Result::ok) {
                if for_clients.lock().unwrap().is_stopped {
                    break;
                }
                let (state, scripts) = (Arc::clone(&for_clients), scripts.clone());
                thread::spawn(move || serve(&state, stream, &scripts));
            }
        });
        Self { socket, folder, state, _turn: turn }
    }

    pub fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }

    /// Start a print of these lines, as `SDCARD_PRINT_FILE` does
    pub fn start_print(&self, lines: &[&str]) {
        let mut state = self.state();
        state.print = lines.iter().map(|line| line.to_string()).collect();
        state.print_state = "printing";
    }

    /// Send a script as another client does, and wait for its answer
    pub fn send_script(&self, script: &str) {
        let mut stream = UnixStream::connect(&self.socket).unwrap();
        let mut request =
            json!({ "id": 1, "method": "gcode/script", "params": { "script": script } }).to_string().into_bytes();
        request.push(0x03);
        stream.write_all(&request).unwrap();
        let mut byte = [0];
        while stream.read(&mut byte).unwrap_or(0) == 1 && byte[0] != 0x03 {}
    }
}

impl Drop for FakeHost {
    fn drop(&mut self) {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).is_stopped = true;
        // The thread that waits for clients sees it at the next one
        let _ = UnixStream::connect(&self.socket);
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

/// A script and who waits for its answer: nobody for a line of a print
type Script = (Option<Client>, u64, String);

/// Read the requests of a client. The scripts wait for each other in one queue, as behind the mutex of the host
fn serve(state: &Arc<Mutex<State>>, mut stream: UnixStream, scripts: &Sender<Script>) {
    let client: Client = Arc::new(Mutex::new(stream.try_clone().unwrap()));
    let mut buffer = Vec::new();
    let mut bytes = [0; 65536];
    while let Ok(count) = stream.read(&mut bytes) {
        if count == 0 {
            break;
        }
        buffer.extend_from_slice(&bytes[..count]);
        while let Some(end) = buffer.iter().position(|byte| *byte == 0x03) {
            let request: Value = serde_json::from_slice(&buffer[..end]).unwrap();
            buffer.drain(..=end);
            let (id, method, params) =
                (request["id"].as_u64().unwrap(), request["method"].as_str().unwrap(), &request["params"]);
            let template = params["response_template"].clone();
            let mut state = state.lock().unwrap();
            let delay = Duration::from_secs_f64(state.faults.slow_answers);
            let result = match method {
                "info" => {
                    let mut info = json!({ "state": state.host_state, "software_version": "v0.14.0-fake" });
                    // Klipper does not say what it is
                    if let Some(app) = state.app {
                        info["app"] = json!(app);
                    }
                    Ok(info)
                }
                "objects/query" => Ok(json!({ "eventtime": state.now(), "status": state.status(&params["objects"]) })),
                "objects/subscribe" => {
                    let status = state.status(&params["objects"]);
                    state.status_clients.push((
                        Arc::clone(&client),
                        template,
                        params["objects"].clone(),
                        status.clone(),
                    ));
                    Ok(json!({ "eventtime": state.now(), "status": status }))
                }
                "gcode/subscribe_output" => {
                    state.output_clients.push((Arc::clone(&client), template));
                    Ok(json!({}))
                }
                "motion_report/dump_trapq" => {
                    let sent = state.phases.len();
                    state.moves_clients.push((Arc::clone(&client), template, sent));
                    Ok(
                        json!({ "header": ["time", "duration", "start_velocity", "acceleration", "start_position", "direction"] }),
                    )
                }
                "adxl345/dump_adxl345" if state.settings.contains_key("adxl345") && params["sensor"] == "adxl345" => {
                    state.samples_clients.push((Arc::clone(&client), template, 0));
                    Ok(json!({ "header": ["time", "x_acceleration", "y_acceleration", "z_acceleration"] }))
                }
                "gcode/script" => {
                    let script = params["script"].as_str().unwrap().to_string();
                    state.waiting.push(script.clone());
                    // Nothing runs the scripts of a host whose test is over
                    let _ = scripts.send((Some(Arc::clone(&client)), id, script));
                    continue;
                }
                _ => Err(format!("webhooks: No registered callback for path '{method}'")),
            };
            drop(state);
            thread::sleep(delay);
            match result {
                Ok(result) => send(&client, &json!({ "id": id, "result": result })),
                Err(message) => {
                    send(&client, &json!({ "id": id, "error": { "error": "WebRequestError", "message": message } }))
                }
            }
        }
    }
}

/// At every tick of the clock: the samples, the new moves, the state, the planner when nothing comes, and the next
/// line of a print
fn run_clock(state: &Arc<Mutex<State>>, scripts: &Sender<Script>) {
    loop {
        thread::sleep(Duration::from_secs_f64(TICK / CLOCK_SPEED));
        let Ok(mut state) = state.lock() else { return };
        if state.is_stopped {
            return;
        }
        state.ticks += 1;
        // The toolhead reaches the end of what is planned, or waited long enough for more lines: the waiting ones
        // are planned with a stop at their end
        let (now, lead) = (state.now(), state.print_time - state.now());
        let is_moving = lead > 0.0;
        if !state.queue.is_empty() && lead < 0.15 && (is_moving || now - state.queued_at > 0.1) {
            state.flush(false);
            state.starved_until = is_moving.then_some(state.print_time);
        }
        // The host counts its processor time once per second
        if now - state.cputime.0 >= 1.0 {
            state.cputime = (state.cputime.0 + 1.0, state.cputime.1 + state.load);
        }
        // A print gives way to the commands of everybody else
        if state.print_state == "printing"
            && state.waiting.is_empty()
            && let Some(line) = state.print.pop_front()
        {
            state.waiting.push(line.clone());
            let _ = scripts.send((None, 0, line));
        }
        let samples = state.samples();
        let now = state.now();
        let limit = state.faults.samples_stop_after;
        for (client, template, batches) in &mut state.samples_clients {
            if limit.is_none_or(|limit| *batches < limit) {
                *batches += 1;
                send(client, &pushed(template, json!({ "data": samples, "errors": 0, "overflows": 0 })));
            }
        }
        let count = state.phases.len();
        let State { moves_clients, phases, .. } = &mut *state;
        for (client, template, sent) in moves_clients {
            if *sent < count {
                let moves: Vec<Value> = phases[*sent..]
                    .iter()
                    .map(|phase| {
                        json!([phase.time, phase.seconds, phase.start_speed, phase.accel, phase.start, phase.direction])
                    })
                    .collect();
                *sent = count;
                send(client, &pushed(template, json!({ "data": moves })));
            }
        }
        if state.ticks.is_multiple_of(2) {
            let mut clients = std::mem::take(&mut state.status_clients);
            for (client, template, objects, known) in &mut clients {
                // Only the fields that changed, as a real host
                let mut status = state.status(objects);
                let latest = status.clone();
                for (name, fields) in status.as_object_mut().unwrap() {
                    fields
                        .as_object_mut()
                        .unwrap()
                        .retain(|field, value| known[name.as_str()][field.as_str()] != *value);
                }
                status
                    .as_object_mut()
                    .unwrap()
                    .retain(|_, fields| fields.as_object().is_some_and(|fields| !fields.is_empty()));
                *known = latest;
                if status.as_object().is_some_and(|objects| !objects.is_empty()) {
                    send(client, &pushed(template, json!({ "eventtime": now, "status": status })));
                }
            }
            state.status_clients = clients;
        }
    }
}

fn run_scripts(state: &Arc<Mutex<State>>, received: &Receiver<Script>) {
    loop {
        let (client, id, script) = match received.recv_timeout(Duration::from_millis(100)) {
            Ok(script) => script,
            Err(RecvTimeoutError::Timeout) if !state.lock().unwrap().is_stopped => continue,
            Err(_) => return,
        };
        let (late, refused, closed, slow) = {
            let state = state.lock().unwrap();
            let is_reached = |fault: Option<usize>| {
                fault.is_some_and(|moves| state.moves_received >= moves) && script.contains("G1 ")
            };
            let late =
                state.faults.late_script.filter(|(moves, _)| is_reached(Some(*moves))).map(|(_, seconds)| seconds);
            (
                late,
                is_reached(state.faults.refused_script),
                is_reached(state.faults.closed_after),
                state.faults.slow_answers,
            )
        };
        if let Some(seconds) = late {
            state.lock().unwrap().faults.late_script = None;
            thread::sleep(Duration::from_secs_f64(seconds));
        }
        while state.lock().unwrap().faults.held_script.is_some_and(|text| script.contains(text)) {
            thread::sleep(Duration::from_millis(1));
        }
        let finish = |state: &Arc<Mutex<State>>| {
            let mut state = state.lock().unwrap();
            let index = state.waiting.iter().position(|waiting| *waiting == script);
            index.map(|index| state.waiting.remove(index));
        };
        if closed {
            state.lock().unwrap().faults.closed_after = None;
            if let Some(client) = &client {
                let _ = client.lock().unwrap().shutdown(std::net::Shutdown::Both);
            }
            finish(state);
            continue;
        }
        let mut result =
            if refused { Err("Move out of range: 999.000 0.000 0.000 [0.000]".to_string()) } else { Ok(()) };
        if refused {
            state.lock().unwrap().faults.refused_script = None;
        }
        // A script runs without anything between its lines, but the wait for the end of the moves
        let mut guard = state.lock().unwrap();
        for line in script.lines().filter(|line| !line.trim().is_empty()) {
            match result.and_then(|()| run_line(&mut guard, line.trim())) {
                Ok(must_wait) => {
                    result = Ok(());
                    while must_wait && guard.now() < guard.print_time {
                        drop(guard);
                        thread::sleep(Duration::from_millis(1));
                        guard = state.lock().unwrap();
                    }
                }
                Err(message) => result = Err(message),
            }
        }
        drop(guard);
        // The host keeps a script while the toolhead is more than a second behind its moves
        while {
            let state = state.lock().unwrap();
            state.print_time - state.now() > 1.0
        } {
            thread::sleep(Duration::from_millis(1));
        }
        thread::sleep(Duration::from_secs_f64(slow));
        finish(state);
        match (client, result) {
            (Some(client), Ok(())) => send(&client, &json!({ "id": id, "result": {} })),
            (Some(client), Err(message)) => {
                send(&client, &json!({ "id": id, "error": { "error": "WebRequestError", "message": message } }))
            }
            (None, _) => {}
        }
    }
}

/// Run a line of G-code. True is returned when the script must wait for the end of the moves
fn run_line(state: &mut State, line: &str) -> Result<bool, String> {
    state.lines.push(line.to_string());
    let mut words = line.split_whitespace();
    let command = words.next().unwrap_or_default();
    // A parameter is a letter and a number, or a name and a value
    let parameters: BTreeMap<String, String> = words
        .map(|word| match word.split_once('=') {
            Some((name, value)) => (name.to_string(), value.to_string()),
            None => (word[..1].to_string(), word[1..].to_string()),
        })
        .collect();
    let number = |name: &str| parameters.get(name).and_then(|value| value.parse::<f64>().ok());
    let respond = |state: &State, text: String| {
        for (client, template) in &state.output_clients {
            send(client, &pushed(template, json!({ "response": format!("// {text}") })));
        }
    };
    match command {
        "G90" => state.is_absolute = true,
        "G91" => state.is_absolute = false,
        "M220" => state.speed_factor = number("S").ok_or("M220 without S")? / 100.0,
        // The config has a macro in the place of this command, and the original is M204.1
        "M204" => return Err("the macro M204 must not be used".to_string()),
        "M204.1" => state.max_accel = number("S").ok_or("M204 without S")?,
        "G92" => {
            let last = state.last_position();
            for (axis, letter) in ["X", "Y", "Z"].into_iter().enumerate() {
                state.base[axis] = number(letter).map_or(state.base[axis], |value| last[axis] - value);
            }
        }
        "G1" => {
            let mut end = state.last_position();
            for (axis, letter) in ["X", "Y", "Z"].into_iter().enumerate() {
                if let Some(value) = number(letter) {
                    end[axis] = if state.is_absolute { value + state.base[axis] } else { end[axis] + value };
                }
            }
            let end = state.skewed(end);
            if (0..3).any(|axis| end[axis] < state.axis_minimum[axis] || end[axis] > state.axis_maximum[axis]) {
                return Err(format!("Move out of range: {end:?}"));
            }
            let delta = [0, 1, 2].map(|axis| end[axis] - state.position[axis]);
            let distance = delta.iter().map(|part| part * part).sum::<f64>().sqrt();
            state.stale = None;
            if distance == 0.0 {
                return Ok(false);
            }
            let mut speed = (number("F").ok_or("G1 without F")? / 60.0 * state.speed_factor).min(state.max_velocity);
            let mut accel = state.max_accel;
            // The kinematics slow down what goes along Z, and Kalico what is above the limits of its axes
            if delta[2] != 0.0 {
                speed = speed.min(state.max_z[0] * distance / delta[2].abs());
                accel = accel.min(state.max_z[1] * distance / delta[2].abs());
            }
            if state.kinematics.starts_with("limited_") && distance > 0.0 {
                let (accels, velocities, _) = state.axis_limits;
                for axis in 0..2 {
                    let share = (delta[axis].abs() / distance).max(f64::EPSILON);
                    speed = speed.min(velocities[axis] / share);
                    accel = accel.min(accels[axis] / share);
                }
            }
            let start = state.position;
            if state.queue.is_empty() {
                state.queued_at = state.now();
            }
            // A line that comes while the moves planned without it are still made
            if state.starved_until.take().is_some_and(|end| state.now() < end) {
                state.stalls += 1;
            }
            state.queue.push(Line { start, end, speed, accel });
            state.position = end;
            state.moves_received += 1;
            state.flush(true);
        }
        "G4" | "M400" => {
            state.flush(false);
            let end = state.print_time.max(state.now()) + number("P").unwrap_or(0.0) / 1000.0;
            if command == "G4" {
                state.print_time = end;
            }
            return Ok(command == "M400");
        }
        "SAVE_GCODE_STATE" => {
            let saved = (state.offsets, state.base, state.is_absolute, state.speed_factor);
            state.saved_states.insert(parameters["NAME"].clone(), saved);
        }
        "RESTORE_GCODE_STATE" => {
            let name = &parameters["NAME"];
            let (offsets, base, is_absolute, speed_factor) =
                *state.saved_states.get(name).ok_or(format!("Unknown g-code state: {name}"))?;
            (state.offsets, state.base, state.is_absolute, state.speed_factor) =
                (offsets, base, is_absolute, speed_factor);
        }
        "SET_GCODE_OFFSET" => {
            for (axis, letter) in ["X", "Y", "Z"].into_iter().enumerate() {
                let offset = number(letter).unwrap_or(state.offsets[axis]);
                state.base[axis] += offset - state.offsets[axis];
                state.offsets[axis] = offset;
            }
        }
        "SET_VELOCITY_LIMIT" => {
            state.max_velocity = number("VELOCITY").unwrap_or(state.max_velocity);
            state.max_accel = number("ACCEL").unwrap_or(state.max_accel);
            state.minimum_cruise_ratio = number("MINIMUM_CRUISE_RATIO").unwrap_or(state.minimum_cruise_ratio);
        }
        "SET_INPUT_SHAPER" => {
            for (index, axis) in ["X", "Y"].into_iter().enumerate() {
                let shaper = &mut state.shaper[index];
                shaper.0 = parameters.get(&format!("SHAPER_TYPE_{axis}")).cloned().unwrap_or(shaper.0.clone());
                shaper.1 = number(&format!("SHAPER_FREQ_{axis}")).unwrap_or(shaper.1);
                shaper.2 = number(&format!("DAMPING_RATIO_{axis}")).unwrap_or(shaper.2);
            }
            for (index, axis) in ["x", "y"].into_iter().enumerate() {
                let (kind, frequency, damping) = &state.shaper[index];
                respond(
                    state,
                    format!(
                        "shaper_type_{axis}:{kind} shaper_freq_{axis}:{frequency:.3} damping_ratio_{axis}:{damping:.6}"
                    ),
                );
            }
        }
        "SET_KINEMATICS_LIMIT" if state.kinematics.starts_with("limited_") => {
            let (mut accels, mut velocities, mut scale) = state.axis_limits;
            for (index, axis) in ["X", "Y"].into_iter().enumerate() {
                accels[index] = number(&format!("{axis}_ACCEL")).unwrap_or(accels[index]);
                velocities[index] = number(&format!("{axis}_VELOCITY")).unwrap_or(velocities[index]);
            }
            scale = number("SCALE").map_or(scale, |scale| scale == 1.0);
            state.axis_limits = (accels, velocities, scale);
            if parameters.is_empty() {
                let scaling = if scale { "scale with" } else { "are independent of" };
                let text = format!(
                    "x,y,z max_velocities: [{:?}, {:?}, 15.0]\n// x,y,z max_accels: [{:?}, {:?}, 350.0]\n// Per axis accelerations limits {scaling} current acceleration.",
                    velocities[0], velocities[1], accels[0], accels[1]
                );
                respond(state, text);
            }
        }
        "GET_CURRENT_SKEW" if state.settings.contains_key("skew_correction") => {
            let skew = state.skew.1;
            let text = format!(
                "Current Printer Skew:\n// XY Skew: {skew:.6} radians, {:.2} degrees\n// XZ Skew: 0.000000 radians, 0.00 degrees\n// YZ Skew: 0.000000 radians, 0.00 degrees",
                skew.to_degrees()
            );
            respond(state, text);
        }
        "SET_SKEW" if state.settings.contains_key("skew_correction") => {
            if number("CLEAR") == Some(1.0) {
                state.skew.1 = 0.0;
            } else {
                // The lengths of two diagonals and of a side of a printed square
                let lengths: Vec<f64> = parameters["XY"].split(',').map(|length| length.parse().unwrap()).collect();
                let (ac, bd, ad) = (lengths[0], lengths[1], lengths[2]);
                let side = (2.0 * ac * ac + 2.0 * bd * bd - 4.0 * ad * ad).sqrt() / 2.0;
                state.skew.1 = (PI / 2.0 - ((ac * ac - side * side - ad * ad) / (2.0 * side * ad)).acos()).tan();
            }
        }
        "SKEW_PROFILE" if state.settings.contains_key("skew_correction") => {
            let name = &parameters["LOAD"];
            state.skew.0 = name.clone();
            // An unknown profile is only told in the console
            if let Some(skew) = state.settings.get(&format!("skew_correction {name}")) {
                state.skew.1 = skew["xy_skew"].as_f64().unwrap();
            }
        }
        "SDCARD_RESET_FILE" if state.settings.contains_key("virtual_sdcard") => {
            state.print.clear();
            state.print_state = "standby";
        }
        "BED_MESH_CLEAR" => state.mesh = None,
        "BED_MESH_PROFILE" => {
            let name = &parameters["LOAD"];
            if name != "default" {
                return Err(format!("bed_mesh: Unknown profile [{name}]"));
            }
            state.mesh = Some(name.clone());
        }
        // A command of another client that moves nothing
        "SET_PIN" => {}
        _ => return Err(format!("Unknown command:\"{command}\"")),
    }
    Ok(false)
}

/// Events of the program, kept for the assertions
#[derive(Clone, Default)]
pub struct Events(pub Arc<Mutex<VecDeque<Value>>>);

impl Events {
    pub fn all(&self) -> Vec<Value> {
        self.0.lock().unwrap().iter().cloned().collect()
    }

    pub fn named(&self, name: &str) -> Vec<Value> {
        self.all().into_iter().filter(|event| event["event"] == name).collect()
    }

    pub fn steps(&self) -> Vec<String> {
        self.named("status").iter().map(|event| event["step"].as_str().unwrap().to_string()).collect()
    }
}
