//! Between JavaScript values and the types of the core

use js_sys::{Error, JSON, Reflect};
use serde::Serialize;
use serde::de::DeserializeOwned;
use wasm_bindgen::JsValue;

/// Read a plain object given by the page. The name is the one of the parameter, for the error
pub(crate) fn read<T: DeserializeOwned>(name: &str, value: JsValue) -> Result<T, Error> {
    let invalid = |reason: String| throw(&shaketune_core::Error::InvalidParameter(format!("{name}: {reason}")));
    let text = JSON::stringify(&value).ok().and_then(|text| text.as_string());
    let text = text.ok_or_else(|| invalid("not a plain value".to_string()))?;
    serde_json::from_str(&text).map_err(|error| invalid(error.to_string()))
}

pub(crate) fn write<T: Serialize>(value: &T) -> Result<JsValue, Error> {
    let text = serde_json::to_string(value).map_err(output_error)?;
    JSON::parse(&text).map_err(|_| new_error("output_error", "the answer cannot be read", "{}"))
}

pub(crate) fn output_error(error: serde_json::Error) -> Error {
    new_error("output_error", &error.to_string(), "{}")
}

pub(crate) trait Thrown<T> {
    fn thrown(self) -> Result<T, Error>;
}

impl<T> Thrown<T> for Result<T, shaketune_core::Error> {
    fn thrown(self) -> Result<T, Error> {
        self.map_err(|error| throw(&error))
    }
}

fn throw(error: &shaketune_core::Error) -> Error {
    new_error(error.code(), &error.to_string(), &error.values().to_string())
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
