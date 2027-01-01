//! Two dates compared. A value changes a little between two tests without any change of the machine: a real change
//! is larger than this variation

use serde::{Deserialize, Serialize};

use super::Word;
use super::ringing::alike;
use crate::limits::{REAL_CHANGE, REPEATED_TESTS, VARIATION_BELTS_SCORE, VARIATION_FREQ, VARIATION_MOTORS};

/// A value of the summary of a result
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quantity {
    BeltsScore,
    MotorsSymmetry,
    /// Frequency of the main peak of an axis. It is neither better nor worse when it moves
    PeakFreq,
}

impl Quantity {
    fn smallest_variation(self) -> f64 {
        match self {
            Quantity::BeltsScore => VARIATION_BELTS_SCORE,
            Quantity::MotorsSymmetry => VARIATION_MOTORS,
            Quantity::PeakFreq => VARIATION_FREQ,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Change {
    /// Missing when the value moved for real, and that is neither good nor bad
    pub word: Option<Word>,
    /// The variation that the change was compared with
    pub variation: f64,
}

/// `repeats`: the same value in the last tests that had no change of the machine between them, in any order. With too
/// few of them, the variation is the smallest one that is accepted
pub fn compare_values(quantity: Quantity, before: f64, after: f64, repeats: &[f64]) -> Change {
    let count = REPEATED_TESTS as usize;
    let mut variation = quantity.smallest_variation();
    if let Some(last) = repeats.len().checked_sub(count).map(|first| &repeats[first..]) {
        let mean = last.iter().sum::<f64>() / count as f64;
        variation = last.iter().map(|value| (value - mean).abs()).fold(variation, f64::max);
    }
    let word = if (after - before).abs() <= REAL_CHANGE * variation {
        Some(Word::Same)
    } else {
        match quantity {
            Quantity::PeakFreq => None,
            Quantity::BeltsScore | Quantity::MotorsSymmetry if after > before => Some(Word::Better),
            Quantity::BeltsScore | Quantity::MotorsSymmetry => Some(Word::Worse),
        }
    };
    Change { word, variation }
}

/// An axis at a date: the number of its peaks, and its ringing in µm with the shaper that the printer had
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct AxisState {
    pub peaks: usize,
    pub ringing: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct AxisChange {
    pub word: Word,
    pub reason: AxisReason,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisReason {
    /// Something came loose
    NewPeak,
    FewerPeaks,
    /// The shaper of the printer fits less well
    MoreRinging,
    LessRinging,
    /// The ringings are too close to tell
    TooClose,
}

/// A peak that only moves is not a change: what counts is what the shaper of the printer leaves
pub fn compare_axes(before: AxisState, after: AxisState) -> AxisChange {
    let (word, reason) = if after.peaks > before.peaks {
        (Word::Worse, AxisReason::NewPeak)
    } else if after.peaks < before.peaks {
        (Word::Better, AxisReason::FewerPeaks)
    } else if alike(before.ringing, after.ringing, false) {
        (Word::TooClose, AxisReason::TooClose)
    } else if after.ringing < before.ringing {
        (Word::Better, AxisReason::LessRinging)
    } else {
        (Word::Worse, AxisReason::MoreRinging)
    };
    AxisChange { word, reason }
}
