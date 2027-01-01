//! The result of an analysis, as stored next to the recording and sent to the page. It has numbers and identifiers
//! only, and no sentence.

use std::collections::BTreeMap;
use std::io::Read;

use serde::Serialize;
use serde_json::Value;

use crate::Error;
use crate::analyses::{self, Data, Parameters, SCHEMAS};
use crate::findings::{self, Finding};
use crate::recording::{Context, FORMAT, Quality, Recording, Warning};

/// What this version reads and writes, for a page that was not released with it
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Version {
    pub core_version: &'static str,
    /// Schema of the results of each test
    pub schemas: BTreeMap<&'static str, u32>,
    /// Newest format of the recordings that can be read
    pub recording_format: u32,
}

pub fn version() -> Version {
    Version { core_version: env!("CARGO_PKG_VERSION"), schemas: SCHEMAS.into(), recording_format: FORMAT }
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    /// Schema of the results of this test
    pub schema: u32,
    pub core_version: &'static str,
    pub context: Context,
    /// The end of the recording is missing
    pub truncated: bool,
    pub quality: Quality,
    pub warnings: Vec<Warning>,
    pub parameters: Parameters,
    /// Names of the given parameters that this version does not know. They had no effect
    pub unknown_parameters: Vec<String>,
    /// Main values, to follow them in the history. A name never changes its meaning
    pub summary: BTreeMap<&'static str, f64>,
    pub findings: Vec<Finding>,
    /// Identifiers of all the detectors that could check this result, so that "nothing found" has a meaning
    pub checks_run: Vec<&'static str>,
    pub data: Data,
}

/// Read a recording, run the computation chosen by the parameters, then the detectors
pub fn analyze(content: impl Read, parameters: Parameters) -> Result<Report, Error> {
    let mut recording = Recording::open(content)?;
    let data = analyses::compute(&mut recording, &parameters)?;
    let (findings, checks_run) = findings::run(&findings::Input { context: &recording.context, data: &data });
    Ok(Report {
        schema: SCHEMAS.iter().find(|(kind, _)| *kind == data.kind()).map_or(0, |(_, schema)| *schema),
        core_version: env!("CARGO_PKG_VERSION"),
        truncated: recording.is_truncated(),
        quality: recording.quality,
        warnings: recording.warnings(),
        context: recording.context,
        parameters,
        unknown_parameters: Vec::new(),
        summary: data.summary(),
        findings,
        checks_run,
        data,
    })
}

/// Same as [`analyze`], with the parameters as they are given to the program and to the page. A parameter that this
/// version does not know is ignored and named in the result, so that a newer page still gets its result
pub fn analyze_json(content: impl Read, parameters: &str) -> Result<Report, Error> {
    let invalid = |error: serde_json::Error| Error::InvalidParameter(error.to_string());
    let given: Value = serde_json::from_str(parameters).map_err(invalid)?;
    let parameters: Parameters = serde_json::from_value(given.clone()).map_err(invalid)?;
    let known = serde_json::to_value(&parameters).map_err(invalid)?;
    let names = given.as_object().into_iter().flat_map(|given| given.keys());
    let unknown_parameters = names.filter(|name| known.get(name.as_str()).is_none()).cloned().collect();
    Ok(Report { unknown_parameters, ..analyze(content, parameters)? })
}
