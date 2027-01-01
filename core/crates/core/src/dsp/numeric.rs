//! Equivalents of the NumPy functions used by the Python code, with the same conventions

pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

pub fn variance(values: &[f64]) -> f64 {
    let mean = mean(values);
    values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / values.len() as f64
}

pub fn max(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

pub fn min(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

/// Index of the first highest value
pub fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = index;
        }
    }
    best
}

pub fn median(values: &[f64]) -> f64 {
    percentile(values, 50.0)
}

/// Percentile with a linear interpolation between the two closest values
pub fn percentile(values: &[f64], percent: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    let position = percent / 100.0 * (values.len() - 1) as f64;
    let (_, &mut lower, above) = sorted.select_nth_unstable_by(position as usize, f64::total_cmp);
    if position.fract() == 0.0 {
        return lower;
    }
    lower + (min(above) - lower) * position.fract()
}

/// Linear interpolation at `x` of a curve. The ends of the curve are extended with constant values
pub fn interp(x: f64, curve_x: &[f64], curve_y: &[f64]) -> f64 {
    let next = curve_x.partition_point(|&point| point <= x);
    if next == 0 {
        return curve_y[0];
    }
    if next == curve_x.len() {
        return curve_y[next - 1];
    }
    let (x0, y0) = (curve_x[next - 1], curve_y[next - 1]);
    (curve_y[next] - y0) / (curve_x[next] - x0) * (x - x0) + y0
}

pub fn interp_all(x: &[f64], curve_x: &[f64], curve_y: &[f64]) -> Vec<f64> {
    x.iter().map(|&x| interp(x, curve_x, curve_y)).collect()
}

/// Moving average only where the window is complete, so with `window - 1` fewer values
pub fn moving_average_valid(values: &[f64], window: usize) -> Vec<f64> {
    values.windows(window).map(mean).collect()
}

/// Moving average with as many values as the input. The values missing at both ends count as zero
pub fn moving_average_same(values: &[f64], window: usize) -> Vec<f64> {
    let after = (window - 1) / 2;
    let before = window - 1 - after;
    (0..values.len())
        .map(|i| {
            let end = (i + after + 1).min(values.len());
            values[i.saturating_sub(before)..end].iter().sum::<f64>() / window as f64
        })
        .collect()
}

/// Pearson correlation coefficient. It is not a number when one of the curves is constant
pub fn correlation(a: &[f64], b: &[f64]) -> f64 {
    (covariance(a, b) / (variance(a).sqrt() * variance(b).sqrt())).clamp(-1.0, 1.0)
}

pub fn covariance(a: &[f64], b: &[f64]) -> f64 {
    let (mean_a, mean_b) = (mean(a), mean(b));
    a.iter().zip(b).map(|(a, b)| (a - mean_a) * (b - mean_b)).sum::<f64>() / a.len() as f64
}

/// Area under a curve
pub fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    y.windows(2).zip(x.windows(2)).map(|(y, x)| (x[1] - x[0]) * (y[1] + y[0]) / 2.0).sum()
}
