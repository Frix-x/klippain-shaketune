# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2026 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: compare.py
# Description: Analyzes the same recordings with the Python code and with the Rust program, and shows both results. The
#              program must be built first with "cargo build --release -p shaketune-cli".

import argparse
import json
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

import numpy as np

CORE = Path(__file__).resolve().parent
sys.path.insert(0, str(CORE / 'crates/core/tests/references'))

import generate  # noqa: E402

from shaketune.helpers.console_output import ConsoleOutput  # noqa: E402
from shaketune.helpers.lost_samples import repair_measurements  # noqa: E402
from shaketune.helpers.stdata import StdataWriter, load_measurements  # noqa: E402

TOLERANCE = 1e-6  # relative, as the curves of the Rust results are in single precision
KINDS = {
    'axis': 'input_shaper',
    'belt': 'belts',
    'staticfreq': 'static_frequency',
    'vib': 'vibrations_profile',
    'axesmap': 'axes_map',
}


class Refused(Exception):
    """The recording cannot be analyzed"""


# The Python code gives all the values of an axis, and the Rust program only gives how to compute them
def expand(values):
    if isinstance(values, dict):
        return values['start'] + values['step'] * np.arange(values['len'])
    return np.asarray(values)


def at(values, positions):
    return expand(values)[np.asarray(positions, dtype=int)].tolist()


# Zones can have the same energy, and their order is then random
def describe_zones(values, zones):
    return sorted(f'{at(values, zone["start"]):.1f}-{at(values, zone["end"]):.1f}' for zone in zones)


def describe_input_shaper(data):
    values = {
        'Main resonance (Hz)': data['main_resonance'],
        'Damping ratio': data['damping_ratio'],
        'Peaks (Hz)': at(data['freqs'], data['peaks']),
        'Spectrum (highest value)': np.asarray(data['psd_sum']),
    }
    for shaper in data['shapers']:
        name = shaper['name'].upper()
        values[f'{name}: frequency (Hz)'] = shaper['freq']
        values[f'{name}: vibrations (%)'] = shaper['vibrations'] * 100
        values[f'{name}: smoothing'] = shaper['smoothing']
        values[f'{name}: max acceleration'] = shaper['max_accel']
    for recommendation in data['recommendations']:
        purpose = recommendation['purpose'].replace('_', ' ')
        values[f'Recommended ({purpose})'] = f'{recommendation["shaper"].upper()} at {recommendation["freq"]:.1f} Hz'
    return values


def describe_belts(data):
    values = {}
    for belt in data['belts']:
        name = belt.get('name', belt.get('belt')).upper()
        values[f'Belt {name}: peaks (Hz)'] = at(data['freqs'], belt['peaks'])
        values[f'Belt {name}: spectrum (highest value)'] = np.asarray(belt['psd'])
    values['Paired peaks: distances (Hz)'] = [pair['freq_delta'] for pair in data['paired_peaks']]
    comparison = data['comparison']
    if comparison is not None:
        values['Overlap (%)'] = comparison['overlap']
        values['Mismatch of the peaks'] = comparison['mismatch']
        values['Strength ratio'] = comparison['strength_ratio']
        values['Stronger belt'] = comparison['stronger_belt'].upper() if comparison['stronger_belt'] else 'none'
        values['Belts score (%)'] = comparison['score']
        values['Belts score'] = comparison['score_level'].replace('_', ' ')
    return values


def describe_static_frequency(data):
    energy = np.asarray(data['energy'])
    times = data['times'] if 'times' in data else data['spectrogram']['times']
    return {
        'Energy (highest value)': energy,
        'Mean energy': float(energy.mean()),
        'Time of the highest energy (s)': at(times, int(np.argmax(energy))),
    }


def describe_vibrations_profile(data):
    resonance = data['motor_resonance']
    return {
        'Speeds to avoid (mm/s)': at(data['speeds'], data['speed_peaks']),
        'Quiet speeds (mm/s)': describe_zones(data['speeds'], data['good_speeds']),
        'Quiet angles (degrees)': describe_zones(data['angles'], data['good_angles']),
        'Motors symmetry (%)': data['symmetry'],
        'Motors resonance (Hz)': resonance and resonance['freq'],
        'Motors damping ratio': resonance and resonance['damping_ratio'],
        'Vibrations by speed (highest value)': np.asarray(data['speeds_energy']['vibration_metric']),
        'Vibrations by angle (highest value)': np.asarray(data['angles_energy']),
        'Motors spectrum (highest value)': np.asarray(data['global_motor_profile']),
        'Only constant speeds': data['only_steady_speeds'],
        'Low frequency vibrations': data['has_low_frequency_vibrations'],
    }


def describe_axes_map(data):
    axis = data['extrapolated_axis']
    values = {
        'Axes map': data['axes_map'] or 'not found',
        'Axis without movement': 'none' if axis is None else 'XYZ'[axis],
        'Angle errors (degrees)': [movement['angle_error'] for movement in data['movements']],
        'Confidences (%)': [movement['confidence'] * 100 for movement in data['movements']],
        'Gravity (mm/s²)': data['gravity'],
        'Noise (mm/s²)': data['noise_level'],
        'Problems found': [warning.replace('_', ' ') for warning in data['warnings']],
    }
    if data['axes_map'] and data['euler_angles'] is not None:
        values['Orientation (degrees)'] = list(data['euler_angles'])
    return values


DESCRIPTIONS = {
    'input_shaper': describe_input_shaper,
    'belts': describe_belts,
    'static_frequency': describe_static_frequency,
    'vibrations_profile': describe_vibrations_profile,
    'axes_map': describe_axes_map,
}


def describe(kind, data, total, lost, warnings):
    common = {'Samples': total, 'Lost samples': lost, 'Warnings': [name.replace('_', ' ') for name in warnings]}
    return {**common, **DESCRIPTIONS[kind](data)}


def run_python(recording, kind, parameters):
    messages = []
    ConsoleOutput.register_output_callback(messages.append)
    try:
        measurements = load_measurements([recording])
        recorded = sum(len(measurement['samples']) for measurement in measurements)
        measurements = repair_measurements(measurements)
        data = generate.compute(kind, measurements, parameters, messages)
    except Exception as error:
        raise Refused(f'{type(error).__name__}: {error}') from error
    total = sum(len(measurement['samples']) for measurement in measurements)
    return describe(kind, data, total, total - recorded, generate.find_warnings(messages))


def run_rust(program, recording, kind, parameters):
    with tempfile.TemporaryDirectory() as folder:
        result = Path(folder) / 'result.json'
        command = [program, 'analyze', json.dumps({'kind': kind, **parameters}), recording, result]
        output = subprocess.run(command, stdout=subprocess.PIPE, text=True).stdout
        if not result.exists():
            events = output.splitlines()
            raise Refused(json.loads(events[-1])['message'] if events else 'the program stopped without any result')
        report = json.loads(result.read_text())
    quality = report['quality']
    return describe(kind, report['data'], quality['total'], quality['lost'], report['warnings'])


# Largest relative difference between two values of the same type, or None when they cannot be subtracted
def find_difference(python, rust):
    if isinstance(python, bool) or isinstance(python, str) or python is None or rust is None:
        return 0.0 if python == rust else None
    if isinstance(python, list) and any(isinstance(value, str) for value in python + rust):
        return 0.0 if python == rust else None
    python, rust = np.atleast_1d(python).astype(float), np.atleast_1d(rust).astype(float)
    if python.shape != rust.shape:
        return None
    if python.size == 0:
        return 0.0
    # The rounding errors of the values that should be zero are not differences
    scale = max(np.abs(python).max(), np.abs(rust).max(), 1e-6)
    return float(np.abs(python - rust).max() / scale)


def format_value(value):
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, np.ndarray):
        return f'{value.max():.5g}'
    if isinstance(value, list):
        return ', '.join(format_value(item) for item in value) or 'none'
    if isinstance(value, float):
        return f'{value:.0f}' if 1e4 <= abs(value) < 1e6 else f'{value:.4g}'
    return '-' if value is None else str(value)


# Print the table of a recording, and return True when both results are the same
def show_comparison(title, python, rust):
    rows = []
    for name in {**python, **rust}:
        if name not in python or name not in rust:
            difference = None
        else:
            difference = find_difference(python[name], rust[name])
        is_same = difference is not None and difference <= TOLERANCE
        text = 'none' if is_same else 'not equal' if difference is None else f'{difference * 100:.3g} %'
        cells = [format_value(result[name]) if name in result else 'missing' for result in (python, rust)]
        rows.append([name, *cells, text, 'OK' if is_same else 'DIFFERENT'])

    header = ['Value', 'Python', 'Rust', 'Difference', 'Result']
    widths = [max(len(row[column]) for row in [header, *rows]) for column in range(len(header))]
    print(f'\n{title}')
    for row in [header, ['-' * width for width in widths], *rows]:
        print('  ' + '  '.join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    return all(row[-1] == 'OK' for row in rows)


def compare(title, program, recording, kind, parameters, host):
    try:
        python = run_python(recording, kind, parameters)
    except Refused as error:
        python = {'Refused': str(error)}
    try:
        rust = run_rust(
            program, recording, kind, {**parameters, 'host': host} if kind == 'input_shaper' else parameters
        )
    except Refused as error:
        rust = {'Refused': str(error)}
    if 'Refused' in python and 'Refused' in rust:
        print(f'\n{title}\n  Refused by both\n  Python: {python["Refused"]}\n  Rust:   {rust["Refused"]}')
        return True
    return show_comparison(title, python, rust)


# Find the type of the test and its settings in a recording
def read_settings(recording):
    try:
        first = load_measurements([recording])[0]
    except Exception as error:
        raise SystemExit(f'{recording} cannot be read: {error}') from error
    kind = KINDS.get(first['name'].split('_')[0])
    if kind is None:
        raise SystemExit(f'{recording} has an unknown type of measurement: {first["name"]}')
    settings = {}
    if kind in {'belts', 'vibrations_profile'}:
        settings['kinematics'] = first.get('printer', {}).get('kinematics')
    if kind == 'axes_map':
        axes_map = first.get('sensor', {}).get('axes_map')
        settings['accel'] = first.get('test', {}).get('accel')
        settings['current_axes_map'] = ','.join(axes_map) if isinstance(axes_map, list) else axes_map
    return kind, settings


def write_recording(filename, case):
    with StdataWriter(filename) as writer:
        for description in case['recordings']:
            measurement = generate.create_measurement(description)
            writer.start_measurement(measurement.pop('name'))
            writer.add_samples(array('d', measurement.pop('samples').ravel()))
            writer.add_details(measurement)
        writer.commit()


def main():
    parser = argparse.ArgumentParser(description='Compare the results of the Python code and of the Rust program')
    parser.add_argument('host', choices=['klipper', 'kalico'], help='Host whose input shapers are used')
    parser.add_argument('folder', type=Path, help='Folder of the source code of the host')
    parser.add_argument('recordings', type=Path, nargs='*', help='Recordings (.stdata), or nothing for synthetic ones')
    parser.add_argument('--parameters', type=json.loads, default={}, help='Settings, such as \'{"max_freq": 150}\'')
    parser.add_argument('--program', type=Path, default=CORE / 'target/release/shaketune', help='The Rust program')
    args = parser.parse_args()
    if not args.program.is_file():
        parser.error(f'{args.program} does not exist: build it with "cargo build --release -p shaketune-cli"')
    generate.use_host(args.folder)

    def run(title, recording, kind, parameters):
        parameters = {**parameters, **args.parameters}
        settings = [f'{name}: {value}' for name, value in parameters.items() if value is not None]
        title = ' | '.join([title, args.host, *settings])
        return compare(title, args.program, recording, kind, parameters, args.host)

    if args.recordings:
        outcomes = [run(recording.name, recording, *read_settings(recording)) for recording in args.recordings]
    else:
        outcomes = []
        with tempfile.TemporaryDirectory() as folder:
            for case in generate.create_cases():
                recording = Path(folder) / 'synthetic.stdata'
                write_recording(recording, case)
                parameters = {name: value for name, value in case['parameters'].items() if name != 'kind'}
                outcomes.append(run(case['name'], recording, case['parameters']['kind'], parameters))

    different = outcomes.count(False)
    print(f'\nRecordings compared: {len(outcomes)}. OK: {len(outcomes) - different}. DIFFERENT: {different}')
    print(
        f'Difference: "none" is below {TOLERANCE * 100:.4f} %. For a spectrum or another curve, it is the largest one'
    )
    sys.exit(1 if different else 0)


if __name__ == '__main__':
    main()
