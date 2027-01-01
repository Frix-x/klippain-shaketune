//! What a test needs to know of the printer, read from the state and the config that the host gives. Nothing here
//! sends G-code.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::error::{Code, Failure};
use crate::gcode::Names;
use crate::machine::{Machine, Point};
use crate::moves::sweep::Sweep;
use crate::moves::{Choice, Setup, Z_HEIGHT};
use crate::session::{Nobody, Session};

const INFO_TIMEOUT: Duration = Duration::from_secs(5);
/// The sweep of the hosts, when the config gives none
const DEFAULT_SWEEP: Sweep = Sweep {
    min_freq: 5.0,
    max_freq: 135.0,
    accel_per_hz: 60.0,
    hz_per_sec: 1.0,
    sweeping_accel: 400.0,
    sweeping_period: 1.2,
};
/// The accelerometers of the hosts, with the module that streams their samples
const ACCELEROMETERS: [(&str, &str); 6] = [
    ("adxl345", "adxl345"),
    ("lis2dw", "lis2dw"),
    ("lis3dh", "lis2dw"),
    ("mpu9250", "mpu9250"),
    ("icm20948", "icm20948"),
    ("bmi160", "bmi160"),
];

#[derive(Clone, Debug, PartialEq)]
pub enum Mesh {
    None,
    /// A profile that can be loaded again
    Profile(String),
    Unnamed,
}

#[derive(Clone, Debug)]
pub struct Printer {
    /// "klipper" or "kalico"
    pub host: &'static str,
    pub host_version: String,
    pub machine: Machine,
    /// Position of the toolhead, in the coordinates of the machine
    pub position: Point,
    pub is_homed: bool,
    pub is_printing: bool,
    pub minimum_cruise_ratio: Option<f64>,
    pub mesh: Mesh,
    pub has_input_shaper: bool,
    /// The host can print a file, and stop it
    pub has_virtual_sdcard: bool,
    pub has_skew_correction: bool,
    /// Name of the skew profile that was loaded last, with its skew in each plane, when the config still has it
    pub skew_profile: Option<(String, [f64; 3])>,
    pub names: Names,
    /// Sections of the accelerometers, with their `rate` and `axes_map`
    pub accelerometers: BTreeMap<String, (Option<f64>, Option<String>)>,
    resonance_tester: Value,
}

pub fn numbers<const N: usize>(value: &Value) -> Option<[f64; N]> {
    let numbers: Vec<f64> = value.as_array()?.iter().take(N).filter_map(Value::as_f64).collect();
    numbers.try_into().ok()
}

fn unreadable(setting: &str) -> Failure {
    Failure::with(Code::UnreadableSetting, json!({ "setting": setting }))
}

/// The name that reaches a command of the host, after every macro that replaced it
fn original(names: &BTreeMap<String, String>, command: &str) -> String {
    let mut name = command;
    for _ in 0..names.len() {
        match names.get(name) {
            Some(kept) => name = kept,
            None => break,
        }
    }
    name.to_string()
}

/// A name that can be written in a script as it is
pub fn is_plain(text: &str) -> bool {
    !text.is_empty() && text.len() <= 64 && text.chars().all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c))
}

/// Read the printer. It fails when the host is not ready, or is not a printer that the tests know
pub fn read(session: &mut Session) -> Result<Printer, Failure> {
    let info = session.call("info", json!({ "client_info": { "program": "shaketune" } }), INFO_TIMEOUT, &mut Nobody)?;
    if info["state"] != "ready" {
        return Err(Failure::with(Code::HostNotReady, json!({ "state": info["state"] })));
    }
    let is_kalico = info["app"].as_str().is_some_and(|app| app.to_lowercase().contains("kalico"));

    let objects = json!({
        "toolhead": null, "gcode_move": null, "print_stats": ["state"], "pause_resume": null, "virtual_sdcard": ["is_active"],
        "bed_mesh": ["profile_name", "probed_matrix", "profiles"], "skew_correction": null, "configfile": ["settings"],
    });
    let status = session.query(objects, &mut Nobody)?;
    let settings = status["configfile"]["settings"].as_object().ok_or_else(|| unreadable("configfile"))?;
    let toolhead = &status["toolhead"];
    let limit = |name: &str| toolhead[name].as_f64().ok_or_else(|| unreadable(name));
    let (max_velocity, max_accel) = (limit("max_velocity")?, limit("max_accel")?);
    let kinematics = &settings.get("printer").ok_or_else(|| unreadable("printer"))?;
    let machine = Machine {
        kinematics: kinematics["kinematics"].as_str().unwrap_or_default().to_string(),
        axis_minimum: numbers(&toolhead["axis_minimum"]).ok_or_else(|| unreadable("axis_minimum"))?,
        axis_maximum: numbers(&toolhead["axis_maximum"]).ok_or_else(|| unreadable("axis_maximum"))?,
        max_velocity,
        max_accel,
        max_z_velocity: kinematics["max_z_velocity"].as_f64().unwrap_or(max_velocity),
        max_z_accel: kinematics["max_z_accel"].as_f64().unwrap_or(max_accel),
        square_corner_velocity: limit("square_corner_velocity")?,
    };
    machine.validate()?;

    let mesh = &status["bed_mesh"];
    let has_mesh = mesh["probed_matrix"]
        .as_array()
        .is_some_and(|rows| rows.iter().any(|row| row.as_array().is_some_and(|row| !row.is_empty())));
    let mesh = match mesh["profile_name"].as_str() {
        _ if !has_mesh => Mesh::None,
        Some(name) if is_plain(name) && mesh["profiles"].get(name).is_some() => Mesh::Profile(name.to_string()),
        _ => Mesh::Unnamed,
    };

    // The host gives the names of the sections in lower case
    let skew_profile = status["skew_correction"]["current_profile_name"].as_str().filter(|name| is_plain(name));
    let skew_profile = skew_profile.and_then(|name| {
        let saved = settings.get(&format!("skew_correction {}", name.to_lowercase()))?;
        let skew = [saved["xy_skew"].as_f64()?, saved["xz_skew"].as_f64()?, saved["yz_skew"].as_f64()?];
        Some((name.to_string(), skew))
    });

    let print_state = status["print_stats"]["state"].as_str().unwrap_or_default();
    let is_printing = ["printing", "paused"].contains(&print_state)
        || status["pause_resume"]["is_paused"] == true
        || status["virtual_sdcard"]["is_active"] == true;
    let homed_axes = toolhead["homed_axes"].as_str().unwrap_or_default();

    let mut names = BTreeMap::new();
    let mut accelerometers = BTreeMap::new();
    for (section, options) in settings {
        let mut words = section.split_whitespace();
        match (words.next(), words.next()) {
            (Some("gcode_macro"), Some(command)) => {
                // The original command is kept under the name that the macro chose
                if let Some(original) = options["rename_existing"].as_str().filter(|name| is_plain(name)) {
                    names.insert(command.to_uppercase(), original.to_uppercase());
                }
            }
            (Some(chip), _) if ACCELEROMETERS.iter().any(|(known, _)| *known == chip) => {
                let axes_map = options["axes_map"]
                    .as_array()
                    .map(|axes| axes.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(","));
                accelerometers.insert(section.clone(), (options["rate"].as_f64(), axes_map));
            }
            _ => {}
        }
    }
    Ok(Printer {
        host: if is_kalico { "kalico" } else { "klipper" },
        host_version: info["software_version"].as_str().unwrap_or_default().to_string(),
        position: numbers(&toolhead["position"]).ok_or_else(|| unreadable("position"))?,
        is_homed: "xyz".chars().all(|axis| homed_axes.contains(axis)),
        is_printing,
        minimum_cruise_ratio: toolhead["minimum_cruise_ratio"].as_f64(),
        mesh,
        has_input_shaper: settings.contains_key("input_shaper"),
        has_virtual_sdcard: settings.contains_key("virtual_sdcard"),
        has_skew_correction: settings.contains_key("skew_correction"),
        skew_profile,
        names: Names(names.keys().map(|command| (command.clone(), original(&names, command))).collect()),
        accelerometers,
        resonance_tester: settings.get("resonance_tester").cloned().unwrap_or(Value::Null),
        machine,
    })
}

impl Printer {
    /// Refuse a printer that cannot start a test now. Nothing is left waiting, and nothing homes by itself
    pub fn check_startable(&self) -> Result<(), Failure> {
        if self.is_printing {
            Err(Code::Printing.into())
        } else if !self.is_homed {
            Err(Code::NotHomed.into())
        } else if self.minimum_cruise_ratio.is_none() {
            Err(Failure::with(Code::HostTooOld, json!({ "missing": "minimum_cruise_ratio" })))
        } else if self.mesh == Mesh::Unnamed {
            Err(Code::UnnamedBedMesh.into())
        } else {
            Ok(())
        }
    }

    /// What the config says for the tests, with the reason of each choice
    pub fn setup(&self) -> Setup {
        let tester = &self.resonance_tester;
        let chip = |axis: &str| -> Choice<String> {
            let named = tester[format!("accel_chip_{axis}")].as_str().or(tester["accel_chip"].as_str());
            match (named, self.accelerometers.len()) {
                (Some(name), _) => Ok((name.trim().to_string(), "resonance_tester")),
                (None, 1) => Ok((self.accelerometers.keys().next().cloned().unwrap_or_default(), "only_accelerometer")),
                (None, 0) => Err(Code::NoAccelerometer.into()),
                (None, _) => Err(Code::AccelerometerAmbiguous.into()),
            }
        };
        let [x, y] = self.machine.center();
        let [low, high] = self.machine.room();
        let center = ([x, y, Z_HEIGHT.clamp(low[2], high[2])], "bed_center");
        // Klippain writes a place of -1 to ask for the center of the bed
        let place = match tester["probe_points"].get(0).and_then(numbers::<3>) {
            Some([x, y, z]) if x >= 0.0 && y >= 0.0 && z >= 0.0 => ([x, y, z.max(low[2])], "resonance_tester"),
            _ => center,
        };
        let mut sweep = (DEFAULT_SWEEP, "default");
        if tester.is_object() {
            let option = |name: &str, default: f64| tester[name].as_f64().unwrap_or(default);
            let period = option("sweeping_period", DEFAULT_SWEEP.sweeping_period);
            sweep = (
                Sweep {
                    min_freq: option("min_freq", DEFAULT_SWEEP.min_freq),
                    max_freq: option("max_freq", DEFAULT_SWEEP.max_freq),
                    accel_per_hz: option("accel_per_hz", DEFAULT_SWEEP.accel_per_hz),
                    hz_per_sec: option("hz_per_sec", DEFAULT_SWEEP.hz_per_sec),
                    // A period of zero asks the host for vibrations without the slow movement
                    sweeping_accel: if period > 0.0 {
                        option("sweeping_accel", DEFAULT_SWEEP.sweeping_accel)
                    } else {
                        0.0
                    },
                    sweeping_period: if period > 0.0 { period } else { DEFAULT_SWEEP.sweeping_period },
                },
                "resonance_tester",
            );
        }
        let axes_maps =
            self.accelerometers.iter().filter_map(|(name, (_, axes_map))| Some((name.clone(), axes_map.clone()?)));
        Setup {
            machine: self.machine.clone(),
            accelerometers: [chip("x"), chip("y")],
            axes_maps: axes_maps.collect(),
            place,
            sweep,
        }
    }

    /// The request that starts the stream of an accelerometer: its method and the name of its sensor
    pub fn stream(&self, accelerometer: &str) -> Result<(String, String), Failure> {
        let mut words = accelerometer.split_whitespace();
        let (chip, name) = (words.next().unwrap_or_default(), words.next());
        // An accelerometer of another module has no stream that we know
        let Some((_, module)) = ACCELEROMETERS.iter().find(|(known, _)| *known == chip) else {
            return Err(Failure::with(Code::AccelerometerWithoutStream, json!({ "accelerometer": accelerometer })));
        };
        if !self.accelerometers.contains_key(accelerometer) {
            return Err(Failure::with(Code::AccelerometerUnknown, json!({ "accelerometer": accelerometer })));
        }
        Ok((format!("{module}/dump_{module}"), name.unwrap_or(chip).to_string()))
    }

    /// The printer as the recording describes it
    pub fn describe(&self) -> Map<String, Value> {
        let description = json!({
            "host": self.host,
            "host_version": self.host_version,
            "kinematics": self.machine.kinematics,
            "position": self.position,
            "limits": {
                "max_velocity": self.machine.max_velocity,
                "max_accel": self.machine.max_accel,
                "minimum_cruise_ratio": self.minimum_cruise_ratio,
                "square_corner_velocity": self.machine.square_corner_velocity,
            },
        });
        description.as_object().cloned().unwrap_or_default()
    }
}
