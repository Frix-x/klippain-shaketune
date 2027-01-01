//! Which axis of the sensor feels the test of an axis. The energy of a resonance can go to another direction, when a
//! carriage rocks for example. At low frequency the head moves as one block: the axis that feels it is the one of the
//! movement. The sign of an axis cannot be seen in the energy.

use crate::analyses::input_shaper::Data;
use crate::limits::{AXES_MAP_BAND_END, AXES_MAP_BAND_START, AXES_MAP_WRONG_PART};
use crate::recording::{Axis, Subject};

pub(super) const NAMES: [&str; 3] = ["x", "y", "z"];
pub(super) const VERTICAL: usize = 2;

/// Part of the energy on each axis of the sensor, at the positions of the spectrum that are given
pub(super) fn parts(data: &Data, positions: impl Iterator<Item = usize> + Clone) -> [f64; 3] {
    let energy = |psd: &Vec<f64>| positions.clone().filter_map(|position| psd.get(position)).sum::<f64>();
    let energies = [&data.psd_x, &data.psd_y, &data.psd_z].map(energy);
    energies.map(|axis| axis / energies.iter().sum::<f64>())
}

/// Position of the tested axis, when the test is the one of X or Y
pub(super) fn tested_axis(data: &Data) -> Option<usize> {
    match data.subject {
        Subject::Axis(Axis::X) => Some(0),
        Subject::Axis(Axis::Y) => Some(1),
        _ => None,
    }
}

/// Position of the highest peak in the spectrum
pub(super) fn main_position(data: &Data) -> Option<usize> {
    data.main_peak.and_then(|peak| data.effect_peaks.get(peak)).map(|peak| peak.index)
}

/// The sensor axis that feels the test in place of the tested one, with the parts of the energy that it has in the low
/// band and at the main peak
pub(super) fn wrong_axis(data: &Data, tested: usize) -> Option<(usize, [f64; 2])> {
    let band = (0..data.freqs.len)
        .filter(|&position| (AXES_MAP_BAND_START..=AXES_MAP_BAND_END).contains(&data.freqs.value(position)));
    let (low, main) = (parts(data, band), parts(data, main_position(data).into_iter()));
    (0..NAMES.len())
        .filter(|&axis| axis != tested)
        .find(|&axis| low[axis] > AXES_MAP_WRONG_PART && main[axis] > AXES_MAP_WRONG_PART)
        .map(|axis| (axis, [low[axis], main[axis]]))
}
