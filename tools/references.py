"""Creates the references of the core: the results of the Python code of Shake&Tune 7.1 with a host.

    python3 tools/references.py <klipper|kalico> <folder of the source code of the host>

The recordings are synthetic: cases.json only has their description, and the tests of the core create them again from
it. sources.json names the commits of Shake&Tune and of the hosts that made the committed references. This program
needs the Python packages of version 7.1, see v7.py.
"""

import argparse
import json
import math
import subprocess
import sys
import zlib
from array import array
from pathlib import Path

import numpy as np
import v7

v7.load()

from shaketune.graph_creators import get_shaper_calibrate_module  # noqa: E402
from shaketune.graph_creators.computations import (  # noqa: E402
    AxesMapComputation,
    BeltsComputation,
    ShaperComputation,
    StaticFrequencyComputation,
    VibrationsComputation,
)
from shaketune.helpers.common_func import trapezoid  # noqa: E402
from shaketune.helpers.console_output import ConsoleOutput  # noqa: E402
from shaketune.helpers.lost_samples import repair_measurements  # noqa: E402
from shaketune.helpers.resonance_test import (  # noqa: E402
    BaseVibrationGenerator,
    StaticFrequencyVibrationGenerator,
    SweepingVibrationGenerator,
)
from shaketune.helpers.stdata import StdataWriter  # noqa: E402

REFERENCES = v7.REPOSITORY / 'core/crates/core/tests/references'
BLOCK_SIZE = 32  # samples lost together when a message is lost
CURVE_POINTS = 40  # longer curves are saved with fewer points
DAMPING_RATIOS = (0.0, 0.03, 0.1, 0.25)

# Start of the sentences of the Python code, and the identifiers used by the Rust core
WARNINGS = {
    'accelerometer samples were lost': 'lost_samples',
    'the accelerometer was not read fast enough': 'sensor_overflows',
    'Only the first one will be used': 'extra_measurements',
}
SCORE_LEVELS = {
    'Excellent': 'excellent',
    'Good': 'good',
    'Acceptable': 'acceptable',
    'Possible tension or mechanical problem': 'possible_problem',
    'Likely a tension or mechanical problem': 'likely_problem',
    'Tension or mechanical problem detected': 'problem_detected',
}
PURPOSES = {'Best shaper': 'best', 'For low vibrations': 'low_vibrations', 'For performance': 'performance'}
AXES_MAP_WARNINGS = {
    'Same accelerometer axis': 'duplicate_axis',
    'Impossible (mirrored) orientation': 'mirrored_orientation',
    'Low detection confidence': 'low_confidence',
    'High angle error': 'high_angle_error',
    'Unusual gravity': 'unusual_gravity',
    'High noise': 'high_noise',
}


# Random numbers between 0 and 1 that are easy to generate again in another language
def random_numbers(seed):
    while True:
        seed = (seed * 1664525 + 1013904223) % 2**32
        yield seed / 2**32


# Mass on a spring, moved with a constant acceleration during each sample
class Resonance:
    def __init__(self, freq, damping_ratio, weight, dt):
        omega = 2 * math.pi * freq
        omega_d = omega * math.sqrt(1 - damping_ratio**2)
        decay = math.exp(-damping_ratio * omega * dt)
        self.cos = decay * math.cos(omega_d * dt)
        self.sin = decay * math.sin(omega_d * dt) / omega_d
        self.stiffness = omega**2
        self.damping = damping_ratio * omega
        self.weight = weight
        self.offset = 0.0
        self.velocity = 0.0

    def step(self, accel):
        rest = -accel / self.stiffness
        delta = self.offset - rest
        drift = self.velocity + self.damping * delta
        self.offset = rest + delta * self.cos + drift * self.sin
        self.velocity = self.velocity * self.cos - (self.damping * self.velocity + self.stiffness * delta) * self.sin
        return self.weight * (-2 * self.damping * self.velocity - self.stiffness * self.offset)


def get_segments(recording):
    if 'segments' in recording:
        return recording['segments']
    test = recording['test']
    if test['mode'] == 'STATIC':
        generator = StaticFrequencyVibrationGenerator(test['min_freq'], test['accel_per_hz'], test['duration'])
    else:
        args = [test[name] for name in ('min_freq', 'max_freq', 'accel_per_hz', 'hz_per_sec')]
        if test['mode'] == 'SWEEPING':
            generator = SweepingVibrationGenerator(*args, test['sweeping_accel'], test['sweeping_period'])
        else:
            generator = BaseVibrationGenerator(*args)
    return [(end_time, accel) for end_time, accel, _ in generator.gen_test()]


def create_measurement(recording):
    rate = recording['rate']
    segments = get_segments(recording)
    resonances = [Resonance(*resonance, 1 / rate) for resonance in recording['resonances']]
    tone_freq, tone_amplitude = recording['tone']
    noise = random_numbers(recording['seed'])
    count = int(segments[-1][0] * rate)
    samples = np.empty((count, 4))
    segment = 0
    for index in range(count):
        time = index / rate
        while time >= segments[segment][0]:
            segment += 1
        accel = segments[segment][1] + tone_amplitude * math.sin(2 * math.pi * tone_freq * time)
        if resonances:
            accel = sum(resonance.step(accel) for resonance in resonances)
        samples[index, 0] = START_TIME + time
        for axis, (direction, gravity) in enumerate(zip(recording['direction'], recording['gravity']), start=1):
            samples[index, axis] = accel * direction + gravity + recording['noise'] * (next(noise) - 0.5)

    losses = random_numbers(recording['seed'] + 1)
    last_block = (count - 1) // BLOCK_SIZE
    lost_blocks = [next(losses) < recording['lost'] and 0 < block < last_block for block in range(last_block + 1)]
    measurement = {
        'name': recording['name'],
        'samples': samples[~np.array(lost_blocks)[np.arange(count) // BLOCK_SIZE]],
        'sensor': {'overflows': recording['overflows']},
    }
    if 'steady_periods' in recording:
        measurement['steady_periods'] = recording['steady_periods']
    return measurement


START_TIME = 1234.5
PULSES = {'mode': 'PULSE-ONLY', 'min_freq': 5.0, 'max_freq': 133.0, 'accel_per_hz': 75.0, 'hz_per_sec': 2.0}
SWEEPING = {**PULSES, 'mode': 'SWEEPING', 'sweeping_accel': 400.0, 'sweeping_period': 1.2}
STATIC = {'mode': 'STATIC', 'min_freq': 48.0, 'accel_per_hz': 60.0, 'duration': 10.0}


def describe_recording(name, subject, resonances, **options):
    return {
        'name': f'{name}_20261228_120000',
        'subject': subject,
        'rate': 3200.0,
        'resonances': resonances,  # frequency, damping ratio and weight
        'direction': [1.0, 0.0, 0.0],
        'gravity': [0.0, 0.0, 9806.65],
        'tone': [0.0, 0.0],  # frequency and amplitude
        'noise': 200.0,
        'seed': 1,
        'lost': 0.0,
        'overflows': 0,
        **options,
    }


def axis_subject(axis):
    return {'type': 'axis', 'value': axis.lower()}


def create_case(kind, name, recordings, **parameters):
    return {'name': f'{kind}: {name}', 'parameters': {'kind': kind, **parameters}, 'recordings': recordings}


def shaper_cases():
    def case(name, resonances, test=PULSES, parameters=None, **options):
        recording = describe_recording('axis_X', axis_subject('X'), resonances, **{'test': test, **options})
        return create_case('input_shaper', name, [recording], **(parameters or {}))

    two_resonances = [[47.0, 0.06, 0.7], [92.0, 0.04, 0.5]]
    tilted = [0.95, 0.3, 0.08]
    return [
        case('one resonance without noise', [[58.0, 0.05, 1.0]], noise=0.0),
        case('two resonances', two_resonances, direction=tilted),
        case('standard speed', two_resonances, {**SWEEPING, 'hz_per_sec': 1.0}, rate=3206.4),
        case('limited smoothing', [[41.0, 0.08, 1.0]], SWEEPING, {'max_smoothing': 0.12}, direction=tilted),
        case(
            'lost samples',
            two_resonances,
            parameters={'square_corner_velocity': 8.0, 'max_freq': 120.0},
            lost=0.05,
            overflows=3,
        ),
        case('low resonance', [[21.0, 0.12, 1.0]], SWEEPING, noise=1000.0),
        case('resonance at the end of the test', [[129.0, 0.03, 1.0]], parameters={'max_freq': 180.0}),
        case('resonance above the graph', [[40.0, 0.05, 0.4], [110.0, 0.05, 1.0]], parameters={'max_freq': 80.0}),
        case('no peak on the graph', [[110.0, 0.05, 1.0]], parameters={'max_freq': 80.0}),
        case('no resonance', [], noise=2000.0),
        case('two unequal resonances', [[52.0, 0.05, 0.8], [95.0, 0.03, 0.5]], SWEEPING, lost=0.1, rate=1604.3),
    ]


def belts_cases():
    def case(name, first, second, kinematics='corexy', names=('A', 'B'), parameters=None, **options):
        options = {'test': PULSES, **options}
        directions = ([0.7, -0.7, 0.1], [0.7, 0.7, 0.05])
        recordings = [
            describe_recording(
                f'belt_{belt}',
                {'type': 'belt', 'value': belt.lower()},
                resonances,
                direction=direction,
                seed=seed,
                **options,
            )
            for belt, resonances, direction, seed in zip(names, (first, second), directions, (1, 2))
        ]
        return create_case('belts', name, recordings, kinematics=kinematics, **(parameters or {}))

    return [
        case('healthy belts', [[61.0, 0.05, 1.0]], [[61.4, 0.05, 1.02]]),
        case('different tensions', [[61.0, 0.05, 1.0]], [[74.0, 0.05, 1.0]], test=SWEEPING),
        case('weak belt', [[61.0, 0.05, 1.0]], [[61.0, 0.05, 0.6]]),
        case('two peaks shifted', [[37.0, 0.05, 0.7], [53.0, 0.05, 1.0]], [[44.0, 0.05, 0.7], [63.0, 0.05, 1.0]]),
        case('missing peak', [[37.0, 0.05, 0.8], [53.0, 0.04, 1.0]], [[53.0, 0.04, 1.0]]),
        case(
            'same three peaks',
            [[35.0, 0.03, 1.0], [62.0, 0.03, 1.0], [105.0, 0.03, 0.8]],
            [[35.5, 0.03, 1.0], [62.0, 0.03, 0.95], [106.0, 0.03, 0.8]],
        ),
        case('only noise', [], [], noise=3000.0, parameters={'max_freq': 400.0}),
        case('loose part', [[52.0, 0.05, 1.0], [95.0, 0.03, 0.4]], [[68.0, 0.04, 0.6]], test=SWEEPING),
        case(
            'corexz with lost samples',
            [[52.0, 0.05, 0.8], [95.0, 0.03, 0.5], [33.0, 0.05, 0.3]],
            [[54.0, 0.05, 1.3], [98.0, 0.04, 0.6], [35.0, 0.05, 0.4]],
            kinematics='corexz',
            names=('X', 'Z'),
            lost=0.1,
            overflows=1,
        ),
        case('kinematics without comparison', [[52.0, 0.05, 1.0]], [[90.0, 0.05, 1.0]], 'cartesian', rate=1604.3),
        case(
            'more than two peaks per belt',
            [[25.0, 0.06, 2.0], [50.0, 0.04, 1.0], [78.0, 0.03, 0.6], [110.0, 0.03, 0.4]],
            [[25.0, 0.06, 2.0], [51.0, 0.04, 1.0], [79.0, 0.03, 0.6]],
        ),
        case('limited corexy', [[61.0, 0.05, 1.0]], [[66.0, 0.05, 0.9]], 'limited_corexy'),
    ]


def static_cases():
    options = {'test': STATIC, 'noise': 100.0, 'lost': 0.02}
    recordings = [
        describe_recording(f'staticfreq_{axis}', axis_subject(axis), [[52.0, 0.05, 1.0]], **options) for axis in 'XY'
    ]
    return [create_case('static_frequency', 'two measurements', recordings)]


# Back and forth movements, with the vibrations of the motors going through the resonance of the printer
def describe_speed(angle, speed, strength, is_steady, accel, resonance, lost):
    cruise_time, pause = 0.7, 0.05
    ramp_time = speed / accel
    segments, steady_periods, time = [], [], 0.0
    for direction in (1.0, -1.0):
        steady_time = START_TIME + time + ramp_time
        steady_periods.append([steady_time + 0.05, steady_time + cruise_time - 0.01])
        for duration, factor in ((ramp_time, 1.0), (cruise_time, 0.0), (ramp_time, -1.0), (pause, 0.0)):
            time += duration
            segments.append([time, direction * factor * accel])
    return describe_recording(
        f'vib_an{angle:.2f}sp{speed:.2f}'.replace('.', '_'),
        {'type': 'speed', 'value': {'angle': angle, 'speed': speed}},
        [resonance],
        segments=segments,
        direction=[math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0.05],
        tone=[speed / 0.8, strength],
        noise=100.0,
        seed=int(angle + speed),
        lost=lost,
        **({'steady_periods': steady_periods} if is_steady else {}),
    )


def vibrations_cases():
    def case(name, kinematics, strengths, is_steady=True, missing=None, accel=3000.0, resonance=(75.0, 0.08), lost=0.0):
        angles = (45.0, 135.0) if kinematics == 'corexy' else (0.0, 90.0)
        recordings = [
            describe_speed(angle, speed, strength, is_steady, accel, [*resonance, 1.0], lost)
            for angle, strength in zip(angles, strengths)
            for speed in np.arange(20.0, 125.0, 8.5).tolist()
            if (angle, speed) != missing
        ]
        return create_case('vibrations_profile', name, recordings, kinematics=kinematics)

    return [
        case('healthy motors', 'corexy', (100.0, 105.0)),
        case('different motors with a missing speed', 'corexz', (150.0, 40.0), missing=(90.0, 62.5)),
        case('recording of an old version', 'cartesian', (150.0, 60.0), is_steady=False, accel=6000.0),
        case(
            'low frequency vibrations and a few lost samples',
            'corexy',
            (30.0, 30.0),
            resonance=(18.0, 0.03),
            lost=0.005,
        ),
    ]


def axes_map_cases():
    accel, speed = 1500.0, 80.0
    segments = [[0.5, 0.0], [0.5 + speed / accel, accel], [0.875, 0.0], [0.875 + speed / accel, -accel], [1.5, 0.0]]

    def case(name, directions, gravity, axes_map=None, strengths=(1.0, 1.0, 1.0), noise=150.0):
        recordings = [
            describe_recording(
                f'axesmap_{axis}',
                axis_subject(axis),
                [[60.0, 0.05, 1.0]],
                segments=segments,
                direction=[strength * value for value in direction],
                gravity=gravity,
                noise=noise,
                seed=seed,
            )
            for seed, (axis, direction, strength) in enumerate(zip('XYZ', directions, strengths))
        ]
        return create_case('axes_map', name, recordings, accel=accel, current_axes_map=axes_map)

    x, y, z = [0.99, 0.12, 0.05], [-0.12, 0.99, -0.04], [-0.05, 0.03, 0.99]
    turned = [[0.05, -0.99, 0.02], [0.03, 0.04, 0.99], [-0.99, -0.05, 0.02]]
    misaligned = [[0.92, 0.3, 0.25], [-0.33, 0.9, -0.2], [-0.25, 0.3, 0.92]]
    return [
        case('tilted accelerometer', (x, y, z), [-490.0, 300.0, 9750.0]),
        case('turned accelerometer with an axes map', turned, [-9800.0, 100.0, 50.0], '-y, x, z'),
        case('moving bed', (x, y, z), [0.0, 0.0, 9806.65], strengths=(1.0, 1.0, 0.0)),
        case('moving gantry', (x, y, z), [0.0, 0.0, 9806.65], strengths=(1.0, 0.0, 1.0)),
        case('reversed axis', ([-value for value in x], y, z), [0.0, 0.0, 9806.65]),
        case('same axis twice', (x, x, z), [0.0, 0.0, 6000.0]),
        case('noisy and badly aligned accelerometer', misaligned, [0.0, 0.0, 9806.65], noise=1400.0),
    ]


def create_cases():
    return shaper_cases() + belts_cases() + static_cases() + vibrations_cases() + axes_map_cases()


def summarize_table(table):
    return {'by_row': table.mean(axis=1), 'by_column': table.mean(axis=0), 'max': table.max()}


# The computations give the name "t" to the frequencies and "bins" to the times
def describe_spectrogram(result, max_freq):
    visible = result.t <= max_freq
    return {'times': result.bins, 'powers': summarize_table(result.pdata[visible].T)}


# Klipper gives the frequencies of its curves. Kalico uses the ones of the spectrum
def describe_shaper(shaper, spectrum_freqs, max_freq, psd, resampled_response):
    freqs = getattr(shaper, 'freq_bins', spectrum_freqs[: len(shaper.vals)])
    return {
        'name': shaper.name,
        'freq': shaper.freq,
        'vibrations': shaper.vibrs,
        'smoothing': shaper.smoothing,
        'max_accel': shaper.max_accel,
        'freqs': freqs[freqs <= max_freq],
        'response': shaper.vals[freqs <= max_freq],
        'filtered_psd': psd * resampled_response,
    }


def compute_shaper(measurements, max_freq=200.0, square_corner_velocity=5.0, max_smoothing=None):
    result = ShaperComputation(measurements, max_smoothing, square_corner_velocity, max_freq, None, None, '').compute()
    data = result.calibration_data
    freqs = {shaper.name.upper(): shaper.freq for shaper in result.shapers}
    recommendations = []
    for text in result.shaper_table_data['recommendations']:
        label, shaper = text.strip(' ->').split(' @ ')[0].split(': ')
        recommendations.append({'purpose': PURPOSES[label], 'shaper': shaper.lower(), 'freq': freqs[shaper]})
    return {
        'freqs': data.freqs,
        **{name: getattr(data, name) for name in ('psd_sum', 'psd_x', 'psd_y', 'psd_z')},
        'peaks': result.peaks,
        'detection_threshold': result.peaks_threshold[0],
        'effect_threshold': result.peaks_threshold[1],
        'main_resonance': result.fr,
        'damping_ratio': result.zeta,
        'shapers': [
            describe_shaper(shaper, data.freq_bins, max_freq, data.psd_sum, summary['vals'])
            for shaper, summary in zip(result.shapers, result.shaper_table_data['shapers'])
        ],
        'recommendations': recommendations,
        'spectrogram': describe_spectrogram(result, max_freq),
    }


# The result only has sentences with rounded values, so the exact ones are kept when these sentences are created
class ExactBeltsComputation(BeltsComputation):
    def _compute_score(self, signal1, signal2, mismatch):
        score = super()._compute_score(signal1, signal2, mismatch)
        self.exact = {
            'score': score,
            'overlap': self._compute_overlap(signal1.psd, signal2.psd),
            'mismatch': mismatch,
        }
        return score

    def _describe_score(self, score):
        text = super()._describe_score(score)
        self.exact['score_level'] = SCORE_LEVELS[text.split(' -- ')[1]]
        return text

    def _describe_strength(self, belts, energies):
        text = super()._describe_strength(belts, energies)
        self.exact['strength_ratio'] = math.sqrt(max(energies) / min(energies))
        self.exact['stronger_belt'] = None if text is None else text.split()[1]
        return text


def compute_belts(measurements, kinematics, max_freq=200.0):
    computation = ExactBeltsComputation(measurements, kinematics, max_freq, None, None, '')
    result = computation.compute()
    signals = (result.signal1, result.signal2)
    highest = max(signal.psd.max() for signal in signals)
    return {
        'freqs': signals[0].freqs,
        'belts': [
            {
                'name': label.split()[0],
                'psd': signal.psd,
                'peaks': signal.peaks,
                'unpaired_peaks': signal.unpaired_peaks,
            }
            for label, signal in zip((result.signal1_belt, result.signal2_belt), signals)
        ],
        'paired_peaks': [
            {
                'positions': [peak1, peak2],
                'freq_delta': abs(freq2 - freq1),
                'amplitude_delta': abs(power2 - power1) / highest * 100,  # computed by the plotter
            }
            for (peak1, freq1, power1), (peak2, freq2, power2) in signals[0].paired_peaks
        ],
        'comparison': None
        if result.score_text is None
        # The good zone is drawn by the plotter
        else {**computation.exact, 'good_zone': {'height': 0.35 * highest, 'decay': 0.6 * highest}},
    }


def compute_static_frequency(measurements, max_freq=200.0):
    result = StaticFrequencyComputation(measurements, None, None, max_freq, None, '').compute()
    return {
        'freqs': result.t[result.t <= max_freq],
        'spectrogram': describe_spectrogram(result, max_freq),
        'energy': trapezoid(result.pdata, result.t, axis=0),  # computed by the plotter
    }


def compute_vibrations(measurements, kinematics, max_freq=1000.0):
    result = VibrationsComputation(measurements, kinematics, None, max_freq, None, '').compute()
    good_speeds, good_angles = [
        [{'start': start, 'end': end, 'energy': energy} for start, end, energy in ranges]
        for ranges in (result.good_speeds, result.good_angles)
    ]
    return {
        'speeds': result.all_speeds,
        'angles': result.all_angles,
        'energies': summarize_table(result.spectrogram_data),
        'angle_profiles': [
            {'angle': angle, 'energies': result.spectrogram_data[np.searchsorted(result.all_angles, angle)]}
            for angle in (0.0, 45.0, 90.0, 135.0)
        ],
        'angles_energy': result.all_angles_energy,
        'speeds_energy': {
            'min': result.sp_min_energy,
            'max': result.sp_max_energy,
            'variance': result.sp_variance_energy,
            'vibration_metric': result.vibration_metric,
        },
        'speed_peaks': result.vibration_peaks,
        'good_speeds': good_speeds,
        'good_angles': good_angles,
        'symmetry': result.symmetry_factor,
        'freqs': result.target_freqs,
        'motor_profiles': [{'angle': float(angle), 'psd': psd} for angle, psd in result.motor_profiles.items()],
        'global_motor_profile': result.global_motor_profile,
        'motor_resonance': {
            'freq': result.motor_fr,
            'damping_ratio': result.motor_zeta,
            'index': result.motor_res_idx,
        },
    }


def compute_axes_map(measurements, accel, current_axes_map):
    result = AxesMapComputation(measurements, accel, '', current_axes_map).compute()
    has_unique_axes = 'unable' not in result.formatted_direction_vector
    movements = []
    for index, (times, accelerations) in enumerate(result.acceleration_data):
        velocities = result.velocity_data[index][1]
        peak_velocities = list(result.peak_velocities_data[index].values())
        movements.append(
            {
                'detected_direction': result.direction_vectors[index],
                'measured_direction': result.actual_directions[index],
                'angle_error': result.angle_errors[index],
                'confidence': result.confidences[index],
                'peak_velocities': peak_velocities,
                # Found by the plotter
                'peak_times': [
                    times[np.argmax(curve) if peak > 0 else np.argmin(curve)]
                    for curve, peak in zip(velocities, peak_velocities)
                ],
                # The Rust core only keeps a part of the curves, as it is enough to draw them
                'times': times[::8],
                'accelerations': [curve[::8] for curve in accelerations],
                'velocities': [curve[::8] for curve in velocities],
            }
        )
    return {
        'axes_map': result.formatted_direction_vector if has_unique_axes else None,
        'movements': movements,
        'extrapolated_axis': result.extrapolated_axis,
        'rotation_matrix': result.rotation_matrix,
        'euler_angles': result.euler_angles,
        'gravity': result.gravity,
        'noise_level': result.noise_level,
        # Written by the plotter
        'noise': 'normal' if result.noise_level <= 350 else 'high' if result.noise_level <= 700 else 'too_high',
        'warnings': [
            identifier
            for message in result.quality_status['messages']
            for start, identifier in AXES_MAP_WARNINGS.items()
            if message.startswith(start)
        ],
    }


COMPUTATIONS = {
    'input_shaper': compute_shaper,
    'belts': compute_belts,
    'static_frequency': compute_static_frequency,
    'vibrations_profile': compute_vibrations,
    'axes_map': compute_axes_map,
}


# Keep fewer digits, and fewer points in the long curves, to have small files
def simplify(value):
    if isinstance(value, dict):
        return {key: simplify(item) for key, item in value.items()}
    if isinstance(value, float):
        return float(f'{value:.13g}')
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) > CURVE_POINTS:
            step = math.ceil(len(value) / CURVE_POINTS)
            total = simplify(float(np.sum(value)))
            return {'length': len(value), 'step': step, 'sum': total, 'points': simplify(value[::step])}
        return [simplify(item) for item in value]
    return value


# Identifiers of the warnings printed by the Python code
def find_warnings(messages):
    return [identifier for text, identifier in WARNINGS.items() if any(text in message for message in messages)]


# Run the Python code. A part of the result of the vibrations profile is only in the messages it has printed
def compute(kind, measurements, parameters, messages):
    data = COMPUTATIONS[kind](measurements, **parameters)
    if kind == 'vibrations_profile':
        data['only_steady_speeds'] = not any('older version' in message for message in messages)
        data['has_low_frequency_vibrations'] = any('low frequency vibrations' in message for message in messages)
    return data


def create_result(case):
    messages = []
    ConsoleOutput.register_output_callback(messages.append)
    measurements = [create_measurement(recording) for recording in case['recordings']]
    recorded = sum(len(measurement['samples']) for measurement in measurements)
    checksums = [measurement['samples'].sum() for measurement in measurements]
    measurements = repair_measurements(measurements)
    total = sum(len(measurement['samples']) for measurement in measurements)
    parameters = {name: value for name, value in case['parameters'].items() if name != 'kind'}
    data = compute(case['parameters']['kind'], measurements, parameters, messages)
    return simplify(
        {
            'name': case['name'],
            'checksums': checksums,  # to know if the Rust tests create the same recordings
            'total': total,
            'lost': total - recorded,
            'warnings': find_warnings(messages),
            'data': data,
        }
    )


def create_shaper_definitions():
    _, shaper_defs = get_shaper_calibrate_module()
    definitions = []
    for config in shaper_defs.INPUT_SHAPERS:
        for damping_ratio in DAMPING_RATIOS:
            amplitudes, times = config.init_func(57.3, damping_ratio)
            definitions.append(
                {
                    'name': config.name,
                    'min_freq': config.min_freq,
                    'freq': 57.3,
                    'damping_ratio': damping_ratio,
                    'amplitudes': amplitudes,
                    'times': times,
                }
            )
    return definitions


# Small files of the formats of versions 5 to 7, to check that both can be read
def create_stdata_files():
    samples = array('d', [100.0, 1.5, -2.25, 9806.65, 100.0003125, 0.1, 1e-3, -4.0])
    details = {
        'shaketune_version': 'v7.1.0',
        'printer': {'host': 'Kalico', 'kinematics': 'corexy', 'limits': {'max_velocity': 300.0}, 'input_shaper': None},
        'test': {'mode': 'SWEEPING', 'min_freq': 5.0, 'direction': [1.0, 0.0, 0.0]},
        'steady_periods': [[100.0, 100.1], [100.2, 100.3]],
        'sensor': {'name': 'adxl345 "hotend"', 'rate': 3200, 'errors': 0, 'overflows': 2},
    }
    for version, version_details in (('v7.1', details), ('v6', {})):
        with StdataWriter(REFERENCES / f'{version}.stdata') as writer:
            for name in ('belt_A_20261228_120000', 'belt_B_20261228_120100'):
                writer.start_measurement(name)
                writer.add_samples(samples)
                writer.add_details(version_details)
            writer.commit()


def write_chunk(file, header, data=b''):
    if data:
        header = {**header, 'size': len(data)}
    file.write(json.dumps(header).encode() + b'\n' + data)


# A small file of the format of version 8, which core/FORMAT.md describes
def create_stream_file():
    samples = [
        array('d', [100.0, 1.5, -2.25, 9806.65, 100.0003125, 0.1, 1e-3, -4.0, 100.000625, 0.1, 1e-3, -4.0]),
        array('d', [100.0009375, -1e-9, 2.5e6, 0.0]),
    ]
    details = {'sensor': {'name': 'adxl345', 'rate': 3200, 'overflows': 1}, 'test': {'mode': 'STATIC', 'min_freq': 5.0}}
    with open(REFERENCES / 'v8.stdata', 'wb') as file:
        write_chunk(file, {'chunk': 'start', 'format': 2, 'context': {'shaketune_version': 'v8.0.0', 'host': 'kalico'}})
        for axis in 'xy':
            subject = {'type': 'axis', 'value': axis}
            name = f'axis_{axis.upper()}_20261228_120000'
            write_chunk(file, {'chunk': 'measurement', 'name': name, 'subject': subject, 'nominal_rate': 3200})
            # The compressed data of a measurement is one stream, completed after each batch to be read at once
            compressor = zlib.compressobj()
            for batch in samples:
                times = batch[0::4].tobytes()
                columns = [times[byte::8] for byte in range(8)] + [batch[column::4].tobytes() for column in (1, 2, 3)]
                data = compressor.compress(b''.join(columns)) + compressor.flush(zlib.Z_SYNC_FLUSH)
                write_chunk(file, {'chunk': 'samples', 'count': len(batch) // 4}, data)
                write_chunk(file, {'chunk': 'note', 'text': 'a chunk that no version knows'}, b'ignored\n')
            write_chunk(file, {'chunk': 'details', **details})
        write_chunk(file, {'chunk': 'end'})


# Let the Python code import the shapers of the host
def use_host(folder):
    sys.path.append(str(folder.expanduser().resolve() / 'klippy'))


def write_lines(filename, items):
    lines = ',\n'.join(json.dumps(item) for item in items)
    (REFERENCES / filename).write_text(f'[\n{lines}\n]\n')


# Remember which code made the references
def write_sources(host, folder):
    path = REFERENCES / 'sources.json'
    sources = json.loads(path.read_text()) if path.exists() else {}
    commit = subprocess.run(['git', '-C', folder, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    sources.update({'shaketune': v7.COMMIT, host: commit.stdout.strip()})
    path.write_text(json.dumps(sources, indent=2, sort_keys=True) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Create the reference results of a host')
    parser.add_argument('host', choices=['klipper', 'kalico'])
    parser.add_argument('folder', type=Path, help='Folder of the source code of the host')
    args = parser.parse_args()
    use_host(args.folder)

    cases = create_cases()
    write_lines('cases.json', cases)
    write_lines(f'shapers_{args.host}.json', [simplify(definition) for definition in create_shaper_definitions()])
    write_lines(f'results_{args.host}.json', [create_result(case) for case in cases])
    create_stdata_files()
    create_stream_file()
    write_sources(args.host, args.folder)


if __name__ == '__main__':
    main()
