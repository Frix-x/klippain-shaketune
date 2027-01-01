//! Every number that can change a word, a sign, an advice or a stored value. The page gets this list, so that its help
//! shows the same numbers. The line above a limit is its reason. `guess` marks a value that no host gives and that was
//! not measured on several printers: prints or users must confirm it.

use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limit {
    /// Name of the constant
    pub name: &'static str,
    pub value: f64,
    pub unit: Unit,
    pub guess: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    Hz,
    Mm,
    MmPerS,
    MmPerS2,
    Um,
    UmPerMm,
    Percent,
    /// Part of another value, from 0 to 1
    Part,
    /// How many times another value
    Times,
    Count,
}

/// A limit as the page gets it
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Exported {
    pub id: String,
    pub value: f64,
    pub unit: Unit,
    pub guess: bool,
}

pub fn export() -> Vec<Exported> {
    let export = |limit: &Limit| Exported {
        id: limit.name.to_lowercase(),
        value: limit.value,
        unit: limit.unit,
        guess: limit.guess,
    };
    LIMITS.iter().map(export).collect()
}

macro_rules! limits {
    ($($reason:literal $name:ident = $value:literal $unit:ident $origin:ident;)*) => {
        $(#[doc = $reason] pub const $name: f64 = $value;)*

        pub static LIMITS: &[Limit] = &[
            $(Limit { name: stringify!($name), value: $value, unit: Unit::$unit, guess: limits!(@guess $origin) },)*
        ];
    };
    (@guess guess) => { true };
    (@guess known) => { false };
}

limits! {
    // Peaks of an axis
    "Lower, the frame and the bed can move together, and a part does not show it as ripples"
    PEAK_MIN_FREQ = 20.0 Hz guess;
    "A peak under this part of the highest one has no visible effect"
    PEAK_MIN_HEIGHT = 0.12 Part guess;
    "Two tops are two peaks when the curve falls under this part of the lowest one between them"
    PEAK_VALLEY = 0.8 Part guess;
    "A second peak felt this much on another axis of the sensor than the tested one is a carriage that rocks"
    ROCKING_PART = 0.25 Part guess;

    // Axes map
    "The head moves as one block in this band, so the sensor axis that feels it is the one of the movement"
    AXES_MAP_BAND_START = 10.0 Hz guess;
    "End of the band where the head moves as one block"
    AXES_MAP_BAND_END = 18.0 Hz guess;
    "Part of the energy that another sensor axis feels, in the band and at the main peak, when the map is wrong"
    AXES_MAP_WRONG_PART = 0.5 Part guess;

    // Fan
    "A constant tone this much above its neighbour frequencies can be a fan: twice the highest ratio seen without one"
    FAN_MIN_RATIO = 8.0 Times guess;
    "From this ratio, the tone is clear. No recording of a real fan exists yet, so it is never sure"
    FAN_CLEAR_RATIO = 16.0 Times guess;
    "A fan closer than this to the main peak changes its height"
    FAN_NEAR_PEAK = 10.0 Hz guess;

    // Choice of a filter, as the hosts
    "A filter takes the lead when its score is this much lower"
    FILTER_MUCH_BETTER = 1.2 Times known;
    "A filter takes the lead when its score is this much lower, with less smoothing"
    FILTER_BETTER = 1.05 Times known;
    "Smoothing that must be this much lower with a score a bit lower, and vibrations this much lower to replace ZV"
    FILTER_CLEARLY_LESS = 1.1 Times known;
    "Smoothing of the path that the hosts accept, which gives the highest acceleration of a filter"
    TARGET_SMOOTHING = 0.12 Mm known;
    "A filter fits a measurement when it leaves less than this part of the vibrations"
    MAX_VIBRATIONS = 0.05 Part known;

    // Belts
    "Score above which the belts are excellent"
    BELTS_EXCELLENT = 90.0 Percent guess;
    "Score above which the belts are good"
    BELTS_GOOD = 80.0 Percent guess;
    "Score above which the belts are acceptable: under it, they are to look at"
    BELTS_ACCEPTABLE = 65.0 Percent guess;
    "Score above which a problem is only possible"
    BELTS_POSSIBLE_PROBLEM = 45.0 Percent guess;
    "Score above which a problem is only likely"
    BELTS_LIKELY_PROBLEM = 25.0 Percent guess;
    "Amplitude ratio under which no belt is stronger than the other"
    BELTS_SAME_STRENGTH = 1.1 Times guess;
    "Two belts under this part of the highest value at a frequency are too weak there to be compared"
    BELTS_TOO_WEAK = 0.005 Part guess;

    // Motors
    "Similarity under which the two motors are not alike"
    MOTORS_ALIKE = 85.0 Percent guess;
    "Speeds removed on each side of a speed that vibrates: a wall printed there is noisy"
    NOISY_SPEED_DISTANCE = 3.0 MmPerS guess;
    "A quiet zone narrower than this is too hard to aim at"
    QUIET_ZONE_MIN_WIDTH = 8.0 MmPerS guess;
    "Advised speeds are multiples of this"
    SPEED_STEP = 10.0 MmPerS known;

    // Ringing
    "A resonance moves with the place on the bed and with time: the ringing is the worst of this part lower and higher"
    RESONANCE_SHIFT = 0.05 Part guess;
    "A smaller ringing depends on the model more than on the printer: it has no value"
    RINGING_FLOOR = 10.0 Um guess;
    "Height for each mm between two waves under which ripples are hard to see in normal light"
    VISIBLE_SLOPE = 2.0 UmPerMm guess;
    "Two filters whose ringing is closer than this factor cannot be ranked"
    ALIKE_FACTOR = 2.0 Times guess;

    // Advice
    "A filter of the printer is kept when its frequency is this close to the one measured"
    SAME_FILTER_FREQ = 1.0 Hz guess;
    "The advised filter replaces the one of the printer when it leaves this part less of the vibrations"
    FILTER_GAIN = 0.01 Part guess;
    "Advised accelerations are multiples of this"
    ACCEL_STEP = 100.0 MmPerS2 known;
    "No acceleration is advised under this one"
    MIN_ADVISED_ACCEL = 1000.0 MmPerS2 guess;
    "An advised acceleration closer than this part to the one of the printer is not a change"
    ACCEL_CHANGE = 0.1 Part guess;

    // Two settings compared
    "A difference of corner error under this cannot be seen"
    VISIBLE_CORNER_ERROR = 20.0 Um guess;
    "A difference of the noise of the motors under this cannot be seen, in points of the highest noise"
    VISIBLE_NOISE = 5.0 Percent guess;
    "A difference of print time under this part does not count"
    VISIBLE_TIME = 0.01 Part guess;

    // Two dates compared
    "A change is real when it is this many times the variation between tests without a change"
    REAL_CHANGE = 2.0 Times guess;
    "Tests without a change needed to measure their variation"
    REPEATED_TESTS = 3.0 Count guess;
    "Smallest variation of a belts score"
    VARIATION_BELTS_SCORE = 1.0 Percent guess;
    "Smallest variation of the similarity of the motors"
    VARIATION_MOTORS = 2.0 Percent guess;
    "Smallest variation of the frequency of a peak"
    VARIATION_FREQ = 0.15 Hz guess;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_limit_has_one_name() {
        let mut ids: Vec<String> = export().into_iter().map(|limit| limit.id).collect();
        assert!(ids.iter().all(|id| *id == id.to_lowercase() && !id.is_empty()));
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), LIMITS.len());
    }
}
