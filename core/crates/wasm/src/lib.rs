//! JavaScript interface of the core. The parameters and the result are the same JSON texts as the ones of the program
//! of the printer. A thrown error has the identifier of the error as its name, and its details in `values`.
//!
//! The page must run this module in a worker. Any other exception, such as a lack of memory, stops the module for
//! good: the worker must then be created again.

use js_sys::{Error, JSON, Reflect};
use wasm_bindgen::JsValue;
use wasm_bindgen::prelude::wasm_bindgen;

/// Analyze the content of a recording, and return its result
#[wasm_bindgen]
pub fn analyze(recording: &[u8], parameters: &str) -> Result<String, Error> {
    let report = shaketune_core::analyze_json(recording, parameters)
        .map_err(|error| new_error(error.code(), &error.to_string(), &error.values().to_string()))?;
    serde_json::to_string(&report).map_err(|error| new_error("output_error", &error.to_string(), "{}"))
}

/// What this module reads and writes, as the `version` command of the program
#[wasm_bindgen]
pub fn version() -> String {
    serde_json::json!(shaketune_core::version()).to_string()
}

/// The values are a JSON object
fn new_error(code: &str, message: &str, values: &str) -> Error {
    let error = Error::new(message);
    error.set_name(code);
    if let Ok(values) = JSON::parse(values) {
        // Setting a property of a new error cannot fail
        let _ = Reflect::set(&error, &JsValue::from_str("values"), &values);
    }
    error
}
