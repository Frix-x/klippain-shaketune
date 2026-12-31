"""Run the Shake&Tune commands inside the real host code, from the G-code command to the resulting graph"""

import re

import numpy as np
import pytest
from conftest import RESONANCE_X, RESONANCE_Y

from shaketune.helpers.resonance_test import SweepingVibrationGenerator
from shaketune.helpers.spectrogram import compute_spectrogram
from shaketune.helpers.stdata import load_stdata

FREQ_TOLERANCE = 2.0  # Hz, slightly more than the width of a frequency bin

REAL_SENSORS_CONFIG = """
[adxl345]
cs_pin: gpio20
axes_map: -x, -y, z

[mpu9250 bed]
i2c_bus: i2c.1
"""

TMC_CONFIG = """
[tmc5160 stepper_x]
cs_pin: gpio24
run_current: 0.8
sense_resistor: 0.075

[tmc5160 stepper_y]
cs_pin: gpio25
run_current: 1.2
sense_resistor: 0.075
"""

EXTRA_AXIS_CONFIG = """
[manual_stepper extra]
step_pin: gpio21
dir_pin: gpio22
enable_pin: !gpio23
microsteps: 16
rotation_distance: 8
"""

SHARED_ACCELEROMETER_CONFIG = """
[resonance_tester]
accel_chip_z: virtual_accelerometer
"""

SWEEPING_CONFIG = """
[resonance_tester]
sweeping_accel: 400
sweeping_period: 1.2
"""

LIMITED_ACCEL_CONFIG = """
[printer]
max_x_accel: 1000
max_y_accel: 2000
max_z_accel: 5000
scale_xy_accel: True
"""

LIMITED_VELOCITY_CONFIG = """
max_x_velocity: 20
max_y_velocity: 20
max_z_velocity: 500
"""

SHORT_COMMANDS = [
    'AXES_SHAPER_CALIBRATION AXIS=X FREQ_END=60 HZ_PER_SEC=5',
    'COMPARE_BELTS_RESPONSES FREQ_END=60 HZ_PER_SEC=5',
    'AXES_MAP_CALIBRATION',
    'EXCITATE_AXIS_AT_FREQ DURATION=2',
    'CREATE_VIBRATIONS_PROFILE MIN_SPEED=20 MAX_SPEED=60 SPEED_INCREMENT=20',
]


def assert_graphs(run, expected_count):
    assert run.returncode == 0, run.log[-3000:]
    graphs = run.results('.png')
    assert len(graphs) == expected_count, run.log[-3000:]
    assert all(graph.stat().st_size > 0 for graph in graphs)


def dominant_frequency(stdata_file, axis):
    samples = load_stdata(stdata_file)[0]['samples']
    samples[:, [column for column in (1, 2, 3) if column != 1 + 'xyz'.index(axis)]] = 0.0
    pdata, _, freqs = compute_spectrogram(samples)
    psd = pdata.mean(axis=1)
    return freqs[np.argmax(np.where(freqs > 20.0, psd, 0.0))]


def test_plugin_loads_with_real_sensors(run_gcode):
    run = run_gcode('G4 P1000', extra_config=REAL_SENSORS_CONFIG)
    assert run.returncode == 0, run.log[-3000:]


def test_axes_shaper_calibration(run_gcode):
    run = run_gcode('G28', 'AXES_SHAPER_CALIBRATION FREQ_END=100 HZ_PER_SEC=3')
    assert_graphs(run, 2)
    x_file, y_file = run.results('.stdata')
    assert dominant_frequency(x_file, 'x') == pytest.approx(RESONANCE_X, abs=FREQ_TOLERANCE)
    assert dominant_frequency(y_file, 'y') == pytest.approx(RESONANCE_Y, abs=FREQ_TOLERANCE)


@pytest.mark.parametrize('kinematics', ['corexy', 'corexz'])
def test_compare_belts_responses(run_gcode, kinematics):
    run = run_gcode('G28', 'COMPARE_BELTS_RESPONSES FREQ_END=100 HZ_PER_SEC=3', kinematics=kinematics)
    assert_graphs(run, 1)


def test_axes_map_calibration(run_gcode):
    assert_graphs(run_gcode('G28', 'AXES_MAP_CALIBRATION'), 1)


def test_excitate_axis_at_freq(run_gcode):
    run = run_gcode('G28', 'EXCITATE_AXIS_AT_FREQ CREATE_GRAPH=1 FREQUENCY=40 DURATION=5')
    assert_graphs(run, 1)
    assert dominant_frequency(run.results('.stdata')[0], 'x') == pytest.approx(40.0, abs=FREQ_TOLERANCE)


@pytest.mark.parametrize('kinematics', ['cartesian', 'corexy'])
def test_create_vibrations_profile(run_gcode, kinematics):
    run = run_gcode(
        'G28',
        'CREATE_VIBRATIONS_PROFILE MIN_SPEED=20 MAX_SPEED=100 SPEED_INCREMENT=20',
        kinematics=kinematics,
    )
    assert_graphs(run, 1)


# Compute the movements again from the saved details, and compare the response of the virtual machine with the samples.
# Only the beginning is compared, as the hosts pause the movements at random when they run without a real clock
def test_saved_details_describe_the_movements(run_gcode, host_dir):
    run = run_gcode('G28', 'AXES_SHAPER_CALIBRATION AXIS=X FREQ_END=60 HZ_PER_SEC=5', extra_config=SWEEPING_CONFIG)
    assert_graphs(run, 1)
    (measurement,) = load_stdata(run.results('.stdata')[0])
    test, times = measurement['test'], measurement['samples'][:, 0]
    assert measurement['sensor']['name'] == 'virtual_accelerometer'
    is_kalico = (host_dir / 'klippy/extras/danger_options.py').exists()
    assert measurement['printer']['host'] == ('Kalico' if is_kalico else 'Klipper')
    assert test['mode'] == 'SWEEPING'
    assert test['direction'] == [1.0, 0.0, 0.0]

    generator = SweepingVibrationGenerator(
        *[test[name] for name in ('min_freq', 'max_freq', 'accel_per_hz', 'hz_per_sec')],
        *[test[name] for name in ('sweeping_accel', 'sweeping_period')],
    )
    end_times, accels, _ = np.array(list(generator.gen_test())).T
    during_test = (times >= test['start_time']) & (times < test['start_time'] + end_times[-1])
    segments = np.searchsorted(end_times, times - test['start_time'], side='right').clip(max=len(accels) - 1)
    command = np.where(during_test, accels[segments], 0.0)
    ratio = 1j * np.fft.rfftfreq(2 * len(times), np.median(np.diff(times))) / RESONANCE_X
    transfer = (1 + 0.1 * ratio) / (1 + ratio**2 + 0.1 * ratio)
    response = np.fft.irfft(np.fft.rfft(command, 2 * len(times)) * transfer)[: len(times)]

    start = np.searchsorted(times, test['start_time'])
    beginning = slice(start, start + 1600)
    errors = [np.std(np.roll(response, shift)[beginning] - measurement['samples'][beginning, 1]) for shift in range(-9, 10)]
    assert np.argmin(errors) - 9 == pytest.approx(0, abs=1)
    assert min(errors) < 0.05 * np.std(response[beginning])
    assert test['end_time'] - test['start_time'] > end_times[-1] - 0.001


def test_steady_periods_of_the_vibrations_profile(run_gcode):
    run = run_gcode('G28', 'CREATE_VIBRATIONS_PROFILE MIN_SPEED=50 MAX_SPEED=200 SPEED_INCREMENT=50')
    assert_graphs(run, 1)
    for measurement in load_stdata(run.results('.stdata')[0]):
        times, vibrations = measurement['samples'][:, 0], measurement['samples'][:, 1:3]
        steady = np.any([(times >= start) & (times <= end) for start, end in measurement['steady_periods']], axis=0)
        assert 0.3 < np.mean(steady) < 0.9
        # The virtual machine only vibrates because of the accelerations
        assert np.abs(vibrations[steady]).max() < 0.4 * np.abs(vibrations[~steady]).max()


def test_vibrations_profile_with_too_short_movements(run_gcode):
    run = run_gcode('G28', 'EXPECT_ERROR COMMAND=CREATE_VIBRATIONS_PROFILE MAX_SPEED=400')
    assert run.returncode == 0, run.log[-3000:]
    assert 'EXPECTED ERROR: The movements are too short' in run.log


def test_motor_settings_are_read_from_the_drivers(run_gcode):
    command = 'CREATE_VIBRATIONS_PROFILE MIN_SPEED=20 MAX_SPEED=60 SPEED_INCREMENT=20'
    run = run_gcode('G28', command, extra_config=TMC_CONFIG)
    assert_graphs(run, 1)
    assert 'motors have different TMC configurations' in run.log


@pytest.mark.parametrize('command', SHORT_COMMANDS)
def test_printer_state_is_restored(run_gcode, command):
    run = run_gcode('G28', 'REPORT_STATE', command, 'REPORT_STATE')
    assert run.returncode == 0, run.log[-3000:]
    before, after = run.reported_states()
    assert after == before


@pytest.mark.parametrize(
    'command',
    [
        'AXES_SHAPER_CALIBRATION AXIS=X FREQ_START=1 FREQ_END=5 ACCEL_PER_HZ=5000',
        'COMPARE_BELTS_RESPONSES FREQ_START=60 FREQ_END=50',
        'CREATE_VIBRATIONS_PROFILE MIN_SPEED=20 MAX_SPEED=150 SPEED_INCREMENT=20 SIZE=400',
    ],
)
def test_printer_state_is_restored_after_an_error(run_gcode, command):
    run = run_gcode('G28', 'REPORT_STATE', f'EXPECT_ERROR COMMAND={command}', 'REPORT_STATE')
    assert run.returncode == 0, run.log[-3000:]
    assert re.search('EXPECTED ERROR: (Move out of range|FREQ_END must be higher)', run.log)
    before, after = run.reported_states()
    assert after == before
    assert run.results('') == [folder for folder in run.results('') if folder.is_dir()]


@pytest.mark.parametrize('command', SHORT_COMMANDS)
def test_extra_gcode_axis_does_not_move(run_gcode, command):
    run = run_gcode(
        'G28',
        'MANUAL_STEPPER STEPPER=extra GCODE_AXIS=A',
        'G1 A5 F600',
        'REPORT_STATE',
        command,
        'REPORT_STATE',
        extra_config=EXTRA_AXIS_CONFIG,
    )
    assert run.returncode == 0, run.log[-3000:]
    before, after = run.reported_states()
    assert after == before


def test_accelerometer_shared_with_z(run_gcode, host_dir):
    if 'accel_chip_z' not in (host_dir / 'klippy/extras/resonance_tester.py').read_text():
        pytest.skip('This host has no accelerometer for the Z axis')
    run = run_gcode('G28', 'AXES_SHAPER_CALIBRATION FREQ_END=60 HZ_PER_SEC=5', extra_config=SHARED_ACCELEROMETER_CONFIG)
    assert_graphs(run, 2)


# The sweeping acceleration cancels the one of the pulses at 5 Hz, and the two tests end in opposite directions
@pytest.mark.parametrize('freq_end', [60, 62])
def test_sweep_with_a_zero_acceleration(run_gcode, freq_end):
    command = f'AXES_SHAPER_CALIBRATION AXIS=X FREQ_START=5 FREQ_END={freq_end} HZ_PER_SEC=5 ACCEL_PER_HZ=80'
    run = run_gcode('G28', command, extra_config=SWEEPING_CONFIG)
    assert_graphs(run, 1)
    assert run.peak_accels() == pytest.approx([80 * freq_end + 400], rel=0.01)


@pytest.mark.parametrize(
    'kinematics, command, limits',
    [
        ('limited_cartesian', 'AXES_SHAPER_CALIBRATION', LIMITED_ACCEL_CONFIG + LIMITED_VELOCITY_CONFIG),
        ('limited_corexy', 'COMPARE_BELTS_RESPONSES', LIMITED_ACCEL_CONFIG),
        ('limited_corexz', 'COMPARE_BELTS_RESPONSES', LIMITED_ACCEL_CONFIG + LIMITED_VELOCITY_CONFIG),
    ],
    ids=['cartesian', 'corexy', 'corexz'],
)
def test_axis_limits_do_not_reduce_the_excitation(run_gcode, host_dir, kinematics, command, limits):
    if not (host_dir / f'klippy/kinematics/{kinematics}.py').exists():
        pytest.skip(f'This host has no {kinematics} kinematics')
    run = run_gcode(
        'G28',
        'REPORT_STATE',
        f'{command} FREQ_START=5 FREQ_END=60 HZ_PER_SEC=5 ACCEL_PER_HZ=100',
        'REPORT_STATE',
        kinematics=kinematics,
        extra_config=SWEEPING_CONFIG + limits,
    )
    assert run.returncode == 0, run.log[-3000:]
    assert run.peak_accels() == pytest.approx([6400.0, 6400.0], rel=0.01)
    before, after = run.reported_states()
    assert after == before
