# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: lost_samples.py
# Description: Repairs the measurements that have missing accelerometer samples. The computations expect a constant
#              sample rate, so they would find frequencies lower than the real ones.

from typing import List, Tuple

import numpy as np

from .console_output import ConsoleOutput
from .stdata import Measurement

MAX_CONSTANT_TIME = 1.0  # seconds


# Fill the holes left by the lost samples with a linear interpolation. Return the samples and how many were added
def fill_lost_samples(samples: np.ndarray) -> Tuple[np.ndarray, int]:
    if len(samples) < 2:
        return samples, 0
    times = samples[:, 0]
    intervals = np.diff(times)
    lost_counts = np.maximum(np.rint(intervals / np.median(intervals)).astype(int) - 1, 0)
    holes = np.flatnonzero(lost_counts)
    if len(holes) == 0:
        return samples, 0
    if lost_counts.sum() > len(samples):
        raise ValueError('More than half of the accelerometer samples were lost! Please check its connection')

    new_times = np.concatenate([np.linspace(times[i], times[i + 1], lost_counts[i] + 2)[1:-1] for i in holes])
    new_samples = np.column_stack([new_times] + [np.interp(new_times, times, axis) for axis in samples[:, 1:].T])
    positions = np.repeat(holes + 1, lost_counts[holes])
    return np.insert(samples, positions, new_samples, axis=0), len(new_times)


# A working accelerometer always has some noise, so its values never stay exactly the same for long
def is_stuck(samples: np.ndarray) -> bool:
    changes = np.flatnonzero(np.any(np.diff(samples[:, 1:], axis=0) != 0.0, axis=1))
    limits = np.concatenate([[0], changes + 1, [len(samples) - 1]])
    return bool(np.max(np.diff(samples[limits, 0]), initial=0.0) > MAX_CONSTANT_TIME)


# Repair all the measurements, and warn when their quality is affected
def repair_measurements(measurements: List[Measurement]) -> List[Measurement]:
    repaired_measurements = []
    lost_count = total_count = 0
    for measurement in measurements:
        samples = np.asarray(measurement['samples'])
        if len(samples) == 0:
            raise ValueError(f'The measurement {measurement["name"]} does not have any accelerometer sample!')
        if is_stuck(samples):
            raise ValueError(
                f'The accelerometer stopped measuring during {measurement["name"]}! Please check its connection'
            )
        samples, count = fill_lost_samples(samples)
        repaired_measurements.append({**measurement, 'samples': samples})
        lost_count += count
        total_count += len(samples)

    if lost_count > 0.001 * total_count:
        ConsoleOutput.print(
            f'Warning: {100 * lost_count / total_count:.1f}% of the accelerometer samples were lost and had to be '
            'estimated. The connection of the accelerometer is probably too slow or overloaded: use a CAN bus speed '
            'of 1M, or decrease the rate of the accelerometer'
        )
    overflows = sum(measurement.get('sensor', {}).get('overflows', 0) for measurement in measurements)
    if overflows > 0:
        ConsoleOutput.print(
            f'Warning: the accelerometer was not read fast enough {overflows} times, so some samples may be missing '
            'and the frequencies may be slightly wrong. Decrease the rate of the accelerometer if this happens again'
        )
    return repaired_measurements
