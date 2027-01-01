//! JavaScript interface of the core: every function that the page calls, and nothing else. `types.d.ts` describes what
//! they take and return.
//!
//! - `analyze` and `version` take and return the same JSON texts as the program of the printer.
//! - The other functions take and return plain objects, which are parts of the results under the same names. A whole
//!   curve is one call: its values go in and come out as typed arrays.
//! - A thrown error has the identifier of the error as its name, and its details in `values`.
//!
//! The page must run this module in a worker. Any other exception, such as a lack of memory, stops the module for
//! good: the worker must then be created again.

mod convert;

use convert::{Thrown, read, write};
use js_sys::Error;
use shaketune_core::analyses::vibrations_profile::{MotorEnergies, energies_map as project_energies};
use shaketune_core::{decisions, limits as core_limits};
use wasm_bindgen::JsValue;
use wasm_bindgen::prelude::wasm_bindgen;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = include_str!("types.d.ts");

/// Analyze the content of a recording, and return its result
#[wasm_bindgen]
pub fn analyze(recording: &[u8], parameters: &str) -> Result<String, Error> {
    let report = shaketune_core::analyze_json(recording, parameters).thrown()?;
    serde_json::to_string(&report).map_err(convert::output_error)
}

/// What this module reads and writes, as the `version` command of the program
#[wasm_bindgen]
pub fn version() -> String {
    serde_json::json!(shaketune_core::version()).to_string()
}

/// Every number that decides something, for the help of the page
#[wasm_bindgen(unchecked_return_type = "Limit[]")]
pub fn limits() -> Result<JsValue, Error> {
    write(&core_limits::export())
}

/// The pulses of a shaper as the host applies them, its smoothing and its highest acceleration
#[wasm_bindgen(unchecked_return_type = "ShaperEffect")]
pub fn shaper(
    #[wasm_bindgen(unchecked_param_type = "Axis")] axis: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Filter")] filter: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Walls")] walls: JsValue,
) -> Result<JsValue, Error> {
    write(&decisions::describe_shaper(&read("axis", axis)?, &read("filter", filter)?, &read("walls", walls)?).thrown()?)
}

/// Part of the vibrations that a shaper leaves at each frequency, from 0 to 1
#[wasm_bindgen]
pub fn shaper_response(
    #[wasm_bindgen(unchecked_param_type = "Axis")] axis: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Filter")] filter: JsValue,
    freqs: &[f64],
) -> Result<Vec<f64>, Error> {
    decisions::shaper_response(&read("axis", axis)?, &read("filter", filter)?, freqs).thrown()
}

/// Part of the measured vibrations that a shaper leaves, from 0 to 1
#[wasm_bindgen]
pub fn vibrations_left(
    #[wasm_bindgen(unchecked_param_type = "AxisResult")] result: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Filter")] filter: JsValue,
) -> Result<f64, Error> {
    decisions::vibrations_left(&read("result", result)?, &read("filter", filter)?).thrown()
}

/// The ringing of an axis, as a worst case. `peak`: the position of one peak, to have it alone
#[wasm_bindgen(unchecked_return_type = "Ringing")]
pub fn ringing(
    #[wasm_bindgen(unchecked_param_type = "Axis")] axis: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Filter")] filter: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Walls")] walls: JsValue,
    peak: Option<usize>,
) -> Result<JsValue, Error> {
    write(&decisions::ringing(&read("axis", axis)?, &read("filter", filter)?, &read("walls", walls)?, peak).thrown()?)
}

/// The curve of a ruler: the ringing in µm for each value of one setting
#[wasm_bindgen]
pub fn ringing_curve(
    #[wasm_bindgen(unchecked_param_type = "Axis")] axis: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Filter")] filter: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Walls")] walls: JsValue,
    peak: Option<usize>,
    #[wasm_bindgen(unchecked_param_type = "Varied")] varied: JsValue,
    values: &[f64],
) -> Result<Vec<f64>, Error> {
    let (axis, filter, walls) = (read("axis", axis)?, read("filter", filter)?, read("walls", walls)?);
    decisions::ringing_curve(&axis, &filter, &walls, peak, read("varied", varied)?, values).thrown()
}

/// The wall behind a corner: its distance to the ideal line in µm, at each distance in mm. `walls.speed` and `shift`
/// are the ones of the condition to draw, such as the worst case of `ringing`
#[wasm_bindgen]
pub fn wall(
    #[wasm_bindgen(unchecked_param_type = "Axis")] axis: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Filter")] filter: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Walls")] walls: JsValue,
    peak: Option<usize>,
    shift: f64,
    distances: &[f64],
) -> Result<Vec<f64>, Error> {
    let (axis, filter, walls) = (read("axis", axis)?, read("filter", filter)?, read("walls", walls)?);
    decisions::wall(&axis, &filter, &walls, peak, shift, distances).thrown()
}

/// True when the method cannot tell two ringings in µm apart
#[wasm_bindgen]
pub fn alike(first: f64, second: f64, same_shaper: bool) -> bool {
    decisions::alike(first, second, same_shaper)
}

/// Every shaper of an axis with the ringing that it leaves, and the ones that cannot be ranked
#[wasm_bindgen(unchecked_return_type = "Filters")]
pub fn filters(
    #[wasm_bindgen(unchecked_param_type = "AxisResult")] result: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Filter")] current: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Walls")] walls: JsValue,
    peak: Option<usize>,
) -> Result<JsValue, Error> {
    let (result, current, walls) = (read("result", result)?, read("current", current)?, read("walls", walls)?);
    write(&decisions::list_filters(&result, &current, &walls, peak).thrown()?)
}

/// The shaper to use on an axis, which is the one of the printer when it still fits
#[wasm_bindgen(unchecked_return_type = "FilterAdvice")]
pub fn advised_filter(
    #[wasm_bindgen(unchecked_param_type = "AxisResult")] result: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Filter")] current: JsValue,
) -> Result<JsValue, Error> {
    write(&decisions::advise_filter(&read("result", result)?, &read("current", current)?).thrown()?)
}

/// What the motors do at a wall speed, and the closest quiet speed
#[wasm_bindgen(unchecked_return_type = "SpeedAdvice")]
pub fn advised_speed(
    #[wasm_bindgen(unchecked_param_type = "Motors")] motors: JsValue,
    speed: f64,
) -> Result<JsValue, Error> {
    write(&decisions::advise_speed(&read("motors", motors)?, speed))
}

/// Noise of the motors at a speed, in percent of the noisiest one. Nothing outside of the measured speeds
#[wasm_bindgen]
pub fn noise_at(
    #[wasm_bindgen(unchecked_param_type = "Motors")] motors: JsValue,
    speed: f64,
) -> Result<Option<f64>, Error> {
    Ok(decisions::noise_at(&read("motors", motors)?, speed))
}

/// The acceleration to print with. Going down needs two corner errors from the simulation: the answer asks for them
#[wasm_bindgen(unchecked_return_type = "AccelAdvice")]
pub fn advised_accel(
    #[wasm_bindgen(unchecked_param_type = "AccelQuestion")] question: JsValue,
) -> Result<JsValue, Error> {
    write(&decisions::advise_accel(&read("question", question)?).thrown()?)
}

/// Two settings compared, from what the page measured with each of them
#[wasm_bindgen(unchecked_return_type = "SettingsAnswer")]
pub fn compare_settings(
    #[wasm_bindgen(unchecked_param_type = "SettingsQuestion")] question: JsValue,
) -> Result<JsValue, Error> {
    write(&decisions::compare_settings(&read("question", question)?))
}

/// A value at two dates, against its variation in the tests repeated without a change of the machine
#[wasm_bindgen(unchecked_return_type = "Change")]
pub fn compare_values(
    #[wasm_bindgen(unchecked_param_type = "Quantity")] quantity: JsValue,
    before: f64,
    after: f64,
    repeats: &[f64],
) -> Result<JsValue, Error> {
    write(&decisions::compare_values(read("quantity", quantity)?, before, after, repeats))
}

/// An axis at two dates
#[wasm_bindgen(unchecked_return_type = "AxisChange")]
pub fn compare_axes(
    #[wasm_bindgen(unchecked_param_type = "AxisState")] before: JsValue,
    #[wasm_bindgen(unchecked_param_type = "AxisState")] after: JsValue,
) -> Result<JsValue, Error> {
    write(&decisions::compare_axes(read("before", before)?, read("after", after)?))
}

/// The energies of the result of the motors, which does not store them: one row for each angle, with one value for
/// each speed
#[wasm_bindgen]
pub fn energies_map(
    #[wasm_bindgen(unchecked_param_type = "[MotorEnergies, MotorEnergies]")] motor_energies: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Grid")] speeds: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Grid")] angles: JsValue,
) -> Result<Vec<f32>, Error> {
    let motors: [MotorEnergies; 2] = read("motor_energies", motor_energies)?;
    let rows = project_energies(&motors, &read("speeds", speeds)?, &read("angles", angles)?).thrown()?;
    Ok(rows.into_iter().flatten().map(|energy| energy as f32).collect())
}
