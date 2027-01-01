//! Two settings compared, from what the page measured with each of them

use serde::{Deserialize, Serialize};

use super::Word;
use super::ringing::alike;
use crate::limits::{RINGING_FLOOR, VISIBLE_CORNER_ERROR, VISIBLE_NOISE, VISIBLE_TIME};

/// A value with the first settings, then with the second ones
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Pair {
    pub before: f64,
    pub after: f64,
}

/// The ringing of an axis, in µm
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct RingingPair {
    #[serde(flatten)]
    pub um: Pair,
    /// Both settings have the same shaper on this axis, whatever its frequency
    pub same_shaper: bool,
}

/// What is not known is left out
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct SettingsQuestion {
    pub ringing_x: Option<RingingPair>,
    pub ringing_y: Option<RingingPair>,
    /// In µm, from the simulation
    pub corner_error: Option<Pair>,
    /// Noise of the motors at the speed of the walls, in percent of the noisiest speed
    pub noise: Option<Pair>,
    /// In seconds, from the simulation
    pub print_time: Option<Pair>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SettingsAnswer {
    pub ringing_x: Option<Word>,
    pub ringing_y: Option<Word>,
    pub corner_error: Option<Word>,
    pub noise: Option<Word>,
    pub print_time: Option<Word>,
}

/// A lower value is better. `is_close` tells when the difference cannot be seen
fn compare(pair: Pair, is_close: bool) -> Word {
    if pair.before.round() == pair.after.round() {
        Word::Same
    } else if is_close {
        Word::TooClose
    } else if pair.after < pair.before {
        Word::Better
    } else {
        Word::Worse
    }
}

pub fn compare_settings(question: &SettingsQuestion) -> SettingsAnswer {
    let within = |limit: f64| move |pair: Pair| compare(pair, (pair.after - pair.before).abs() < limit);
    let ringing = |ringing: RingingPair| {
        let Pair { before, after } = ringing.um;
        if before < RINGING_FLOOR && after < RINGING_FLOOR {
            return Word::Same;
        }
        compare(ringing.um, alike(before, after, ringing.same_shaper))
    };
    let print_time = |pair: Pair| compare(pair, (pair.after - pair.before).abs() < VISIBLE_TIME * pair.before);
    SettingsAnswer {
        ringing_x: question.ringing_x.map(ringing),
        ringing_y: question.ringing_y.map(ringing),
        corner_error: question.corner_error.map(within(VISIBLE_CORNER_ERROR)),
        noise: question.noise.map(within(VISIBLE_NOISE)),
        print_time: question.print_time.map(print_time),
    }
}
