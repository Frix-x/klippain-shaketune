"""Run the Shake&Tune commands inside the real host code, from the G-code command to the resulting graph"""

import numpy as np
import pytest
from conftest import RESONANCE_X, RESONANCE_Y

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


@pytest.mark.parametrize(
    'command',
    [
        'AXES_SHAPER_CALIBRATION AXIS=X FREQ_END=60 HZ_PER_SEC=5',
        'COMPARE_BELTS_RESPONSES FREQ_END=60 HZ_PER_SEC=5',
        'AXES_MAP_CALIBRATION',
        'EXCITATE_AXIS_AT_FREQ DURATION=2',
        'CREATE_VIBRATIONS_PROFILE MIN_SPEED=20 MAX_SPEED=60 SPEED_INCREMENT=20',
    ],
)
def test_printer_state_is_restored(run_gcode, command):
    run = run_gcode('G28', 'REPORT_STATE', command, 'REPORT_STATE')
    assert run.returncode == 0, run.log[-3000:]
    before, after = run.reported_states()
    assert after == before


@pytest.mark.parametrize(
    'command',
    [
        'AXES_SHAPER_CALIBRATION AXIS=X FREQ_START=1 FREQ_END=5 ACCEL_PER_HZ=5000',
        'CREATE_VIBRATIONS_PROFILE MIN_SPEED=20 MAX_SPEED=150 SPEED_INCREMENT=20 SIZE=400',
    ],
)
def test_printer_state_is_restored_after_an_error(run_gcode, command):
    run = run_gcode('G28', 'REPORT_STATE', f'EXPECT_ERROR COMMAND={command}', 'REPORT_STATE')
    assert run.returncode == 0, run.log[-3000:]
    assert 'EXPECTED ERROR: Move out of range' in run.log
    before, after = run.reported_states()
    assert after == before
    assert run.results('') == [folder for folder in run.results('') if folder.is_dir()]
