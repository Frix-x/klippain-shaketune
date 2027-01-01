//! Everything that a test needs, chosen from the config of the printer, with no question: the page shows one
//! "Start". Each proposal went through the check of the lines, so a test that is proposed can start.

use std::path::Path;

use crate::error::{Code, Failure};
use crate::events::{Emit, Event};
use crate::moves::Test;
use crate::printer;
use crate::sequence;
use crate::session::Session;

pub fn propose(socket: &Path, emit: &mut Emit) -> Result<(), Failure> {
    let mut session = Session::open(socket)?;
    let printer = printer::read(&mut session)?;
    for proposal in Test::proposals(&printer.setup()) {
        let checked = proposal.proposed.and_then(|(test, reasons)| {
            test.plan(&printer.machine)?
                .measurements
                .iter()
                .try_for_each(|measurement| printer.stream(&measurement.accelerometer).map(|_| ()))?;
            let sequence = sequence::prepare(&test, &printer.machine, printer.position, &printer.names)?;
            Ok((test, reasons, sequence.seconds()))
        });
        let mut event = Event::Proposal {
            kind: proposal.kind,
            test: None,
            reasons: None,
            seconds: None,
            unavailable: None,
            values: None,
        };
        match &checked {
            Ok((proposed, why, duration)) => {
                if let Event::Proposal { test, reasons, seconds, .. } = &mut event {
                    (*test, *reasons, *seconds) = (Some(proposed), Some(why), Some(*duration));
                }
            }
            Err(failure) => {
                if let Event::Proposal { unavailable, values, .. } = &mut event {
                    (*unavailable, *values) = (Some(failure.code.id()), Some(failure.values.clone()));
                }
            }
        }
        emit(&event).map_err(|_| Failure::new(Code::OutputError))?;
    }
    Ok(())
}
