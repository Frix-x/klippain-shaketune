//! Compact storage of the large parts of the results: curves in single precision, maps in 256 levels

use serde::{Serialize, Serializer};

/// Values below this part of the highest one are not visible on a map
const MAP_FLOOR: f64 = 1e-6;
const HIGHEST_LEVEL: f64 = 255.0;

pub fn curve<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(values.iter().map(|&value| value as f32))
}

/// Table of positive values, such as a spectrogram, stored as levels on a logarithmic scale
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Map {
    pub rows: usize,
    pub columns: usize,
    /// Decimal logarithm of the value of the level 0. It is also used for all the lower values
    pub log_min: f64,
    /// Decimal logarithm of the value of the level 255
    pub log_max: f64,
    /// One byte per value, row after row
    #[serde(serialize_with = "base64")]
    pub levels: Vec<u8>,
}

impl Map {
    pub fn from_rows(rows: &[Vec<f64>]) -> Self {
        let highest = rows.iter().flatten().copied().fold(f64::MIN_POSITIVE, f64::max);
        let (log_min, log_max) = ((highest * MAP_FLOOR).log10(), highest.log10());
        // The conversion gives 0 for the negative values, which have no logarithm
        let level = |value: &f64| (HIGHEST_LEVEL * (value.log10() - log_min) / (log_max - log_min)).round() as u8;
        Self {
            rows: rows.len(),
            columns: rows.first().map_or(0, Vec::len),
            log_min,
            log_max,
            levels: rows.iter().flatten().map(level).collect(),
        }
    }
}

fn base64<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let byte = |index: usize| u32::from(group.get(index).copied().unwrap_or(0));
        let bits = (byte(0) << 16) | (byte(1) << 8) | byte(2);
        for position in 0..4 {
            let symbol = ALPHABET[(bits >> (18 - 6 * position)) as usize & 63];
            text.push(if position <= group.len() { char::from(symbol) } else { '=' });
        }
    }
    serializer.serialize_str(&text)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn values_are_found_again_from_their_levels() {
        let rows = vec![vec![1000.0, 10.0, 1.0], vec![0.5, 1e-9, -3.0]];
        let map = Map::from_rows(&rows);
        assert_eq!((map.rows, map.columns), (2, 3));
        for (value, &level) in rows.iter().flatten().zip(&map.levels) {
            let restored = 10f64.powf(map.log_min + f64::from(level) / 255.0 * (map.log_max - map.log_min));
            let expected = value.max(1000.0 * MAP_FLOOR);
            assert!((restored / expected - 1.0).abs() < 0.03, "{restored} instead of {value}");
        }
    }

    #[test]
    fn levels_are_written_in_base64() {
        let text = |bytes: &[u8]| base64(bytes, serde_json::value::Serializer).unwrap();
        for (bytes, expected) in [("", ""), ("M", "TQ=="), ("Ma", "TWE="), ("Man", "TWFu"), ("Many", "TWFueQ==")] {
            assert_eq!(text(bytes.as_bytes()), expected);
        }
    }
}
