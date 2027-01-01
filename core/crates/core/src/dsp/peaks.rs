//! Detection of the interesting parts of a curve

use std::ops::RangeInclusive;

use serde::Serialize;

use super::numeric::{argmax, max, mean, min, moving_average_valid, variance};

/// Highest peak of a spectrum
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Resonance {
    pub freq: f64,
    /// Missing when the width of the peak cannot be measured
    pub damping_ratio: Option<f64>,
    pub index: usize,
}

/// Find the main resonance between two frequencies, with its damping ratio given by the half power bandwidth method. The
/// width of the resonance is measured on the whole spectrum
pub fn find_resonance(psd: &[f64], freqs: &[f64], range: RangeInclusive<f64>) -> Option<Resonance> {
    let first = freqs.partition_point(|freq| freq < range.start());
    let end = freqs.partition_point(|freq| freq <= range.end());
    if first >= end {
        return None;
    }
    let index = first + argmax(&psd[first..end]);
    // The top of a resonance above the range is not known, so its width cannot be measured
    let is_cut = psd.get(end).is_some_and(|&next| next > psd[index]);
    let damping_ratio = if is_cut { None } else { damping_ratio(psd, freqs, index) };
    Some(Resonance { freq: freqs[index], damping_ratio, index })
}

fn damping_ratio(psd: &[f64], freqs: &[f64], peak: usize) -> Option<f64> {
    // Half power is max / 2 on a PSD, but its window widens narrow peaks, which overestimates low damping ratios
    let half_power = psd[peak] / 2f64.sqrt();
    let below = psd[..peak].iter().rposition(|&power| power <= half_power)?;
    let above = peak + psd[peak..].iter().position(|&power| power <= half_power)?;
    if above == 0 {
        return None;
    }

    let crossing = |i: usize| freqs[i] + (half_power - psd[i]) * (freqs[i + 1] - freqs[i]) / (psd[i + 1] - psd[i]);
    let bandwidth = crossing(above - 1) - crossing(below);
    let bw1 = (bandwidth / freqs[peak]).powi(2);
    let bw2 = (bandwidth / freqs[peak]).powi(4);
    let zeta = (0.5 - (1.0 / (4.0 + 4.0 * bw1 - bw2)).sqrt()).sqrt();
    zeta.is_finite().then_some(zeta)
}

/// How to separate the peaks of a curve from its noise
pub struct PeakDetection {
    pub threshold: f64,
    /// Minimum height of a peak above its surroundings, relative to its value
    pub relative_height: Option<f64>,
    /// Number of points of the moving average
    pub window_size: usize,
    /// Number of points searched on each side of a peak
    pub vicinity: usize,
}

/// Find the positions of the peaks of a curve
pub fn detect_peaks(data: &[f64], detection: &PeakDetection) -> Vec<usize> {
    let PeakDetection { threshold, relative_height, window_size, vicinity } = *detection;
    if data.len() < window_size {
        return Vec::new();
    }
    // Smooth the curve to avoid catching peaks everywhere in noisy signals
    let mut smoothed = vec![mean(&data[..window_size]); window_size / 2];
    smoothed.extend(moving_average_valid(data, window_size));

    let around = |peak: usize, length: usize| peak.saturating_sub(vicinity)..(peak + vicinity + 1).min(length);
    let mut peaks = Vec::new();
    for peak in 1..smoothed.len().saturating_sub(1) {
        let value = smoothed[peak];
        if !(smoothed[peak - 1] < value && value > smoothed[peak + 1] && value > threshold) {
            continue;
        }
        let height = value - min(&smoothed[around(peak, smoothed.len())]);
        if relative_height.is_some_and(|relative_height| height <= relative_height * value) {
            continue;
        }
        // Refine the position of the peak on the original curve
        let area = around(peak, data.len());
        peaks.push(area.start + argmax(&data[area]));
    }
    peaks
}

/// Find the tops of a curve from a position, on the curve as it is: a smoothing would merge two close peaks. Two tops
/// are two peaks when the curve falls under `valley` times the lowest one between them; else the highest one is kept
pub fn separate_tops(curve: &[f64], first: usize, threshold: f64, valley: f64) -> Vec<usize> {
    let mut tops: Vec<usize> = Vec::new();
    for index in first.max(1)..curve.len().saturating_sub(1) {
        let value = curve[index];
        if !(value > curve[index - 1] && value >= curve[index + 1] && value > threshold) {
            continue;
        }
        match tops.last_mut() {
            Some(previous) if min(&curve[*previous..index]) >= valley * value.min(curve[*previous]) => {
                if value > curve[*previous] {
                    *previous = index;
                }
            }
            _ => tops.push(index),
        }
    }
    tops
}

/// Exact position of a top between two points, from a parabola on the logarithm of the curve
pub fn refine_top(curve: &[f64], top: usize) -> f64 {
    let (Some(before), Some(after)) = (top.checked_sub(1).and_then(|index| curve.get(index)), curve.get(top + 1))
    else {
        return top as f64;
    };
    let (before, at, after) = (before.ln(), curve[top].ln(), after.ln());
    let curvature = before - 2.0 * at + after;
    let offset = (before - after) / (2.0 * curvature);
    if curvature < 0.0 && offset.is_finite() { top as f64 + offset.clamp(-0.5, 0.5) } else { top as f64 }
}

/// Part of a curve, given by the positions of its first and last points, both included
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Zone {
    pub start: usize,
    pub end: usize,
    /// Mean energy, in percent of the maximum of the curve
    pub energy: f64,
}

/// Find the flat low energy zones outside of the peaks, sorted from the lowest to the highest energy
pub fn identify_low_energy_zones(power: &[f64], detection_threshold: f64) -> Vec<Zone> {
    let highest = max(power);
    let base = mean(power) + (highest - min(power)) / 4.0;
    let threshold = base - detection_threshold * variance(power).sqrt();

    let mut valleys: Vec<RangeInclusive<usize>> = Vec::new();
    let mut valley_start = None;
    for (index, &value) in power.iter().enumerate() {
        match valley_start {
            None if value < threshold => valley_start = Some(index),
            Some(start) if value >= threshold => {
                valleys.push(start..=index - 1);
                valley_start = None;
            }
            _ => {}
        }
    }
    if let Some(start) = valley_start {
        valleys.push(start..=power.len() - 1);
    }

    let mut zones: Vec<Zone> = valleys
        .into_iter()
        .map(|valley| Zone {
            start: *valley.start(),
            end: *valley.end(),
            energy: mean(&power[valley]) / highest * 100.0,
        })
        .collect();
    zones.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    zones
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bell(center: f64, width: f64, height: f64) -> impl Fn(usize) -> f64 {
        move |index| height / (1.0 + ((index as f64 - center) / width).powi(2))
    }

    #[test]
    fn close_tops_are_two_peaks_only_with_a_valley() {
        let (first, second) = (bell(100.0, 4.0, 1.0), bell(118.0, 4.0, 0.9));
        let curve: Vec<f64> = (0..300).map(|index| first(index) + second(index)).collect();
        assert_eq!(separate_tops(&curve, 1, 0.12, 0.8), [100, 118]);
        // The same peaks closer to each other have a shallow valley: only the highest one is kept
        let second = bell(106.0, 4.0, 0.9);
        let mut curve: Vec<f64> = (0..300).map(|index| first(index) + second(index)).collect();
        curve[103] *= 0.97;
        assert_eq!(separate_tops(&curve, 1, 0.12, 0.8).len(), 1);
        assert_eq!(separate_tops(&curve, 150, 0.12, 0.8), [0usize; 0]);
    }

    #[test]
    fn the_exact_top_is_between_two_points() {
        let peak = bell(100.3, 6.0, 1.0);
        let curve: Vec<f64> = (0..200).map(peak).collect();
        assert!((refine_top(&curve, 100) - 100.3).abs() < 0.02);
        assert_eq!(refine_top(&curve, 0), 0.0);
        assert_eq!(refine_top(&[3.0, 2.0, 3.0], 1), 1.0);
    }
}
