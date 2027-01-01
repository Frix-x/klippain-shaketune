//! Runs a test of Shake&Tune on a real printer, from outside the host, with plain G-code.
//!
//! From what knows nothing of a printer to what talks to one:
//!
//! 1. [`machine`]: what the moves need to know of a printer; [`error`]: the codes of the refusals
//! 2. [`moves`]: the movement of each test, as segments
//! 3. [`gcode`]: segments to lines and pieces; [`planner`]: what a host makes of lines
//! 4. [`envelope`]: the check of the lines as text, which knows nothing of the three above but the planner
//! 5. [`sequence`]: a whole test as checked pieces
//! 6. [`host`]: the API socket of the host; [`session`]: requests and what the host sends by itself
//! 7. [`printer`]: the state and the config of a printer; [`journal`], [`recorder`], [`follow`]: the way back, the
//!    recording, and the comparison of the moves that the host made
//! 8. [`run`]: a test from start to end; [`propose`]: every test with its values; [`events`]: what the program says

pub mod envelope;
pub mod error;
pub mod events;
pub mod follow;
pub mod gcode;
pub mod host;
pub mod journal;
pub mod machine;
pub mod moves;
pub mod planner;
pub mod printer;
pub mod propose;
pub mod recorder;
pub mod run;
pub mod sequence;
pub mod session;

pub use error::{Code, Failure};
