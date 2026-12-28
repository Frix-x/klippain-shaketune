# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: excitate_axis_at_freq.py
# Description: Provide a command to excites a specified axis at a given frequency for a duration
#              and optionally creates a graph of the vibration data collected by the accelerometer.

from typing import Callable

from ..helpers.compat import KlipperCompatibility
from ..helpers.console_output import ConsoleOutput
from ..helpers.recorder import Recorder, find_axis_accelerometer
from ..helpers.resonance_test import AXIS_CONFIG, vibrate_axis_at_static_freq
from ..worker_client import WorkerClient


def excitate_axis_at_freq(gcmd, klipper_config, start_worker: Callable[..., WorkerClient]) -> None:
    create_graph = gcmd.get_int('CREATE_GRAPH', default=0, minval=0, maxval=1) == 1
    freq = gcmd.get_float('FREQUENCY', default=25, minval=1)
    duration = gcmd.get_int('DURATION', default=30, minval=1)
    accel_per_hz = gcmd.get_float('ACCEL_PER_HZ', default=None)
    axis = gcmd.get('AXIS', default='x').lower()
    feedrate_travel = gcmd.get_float('TRAVEL_SPEED', default=120.0, minval=20.0)
    x_pos = gcmd.get_float('X_POS', default=None)
    y_pos = gcmd.get_float('Y_POS', default=None)
    z_height = gcmd.get_float('Z_HEIGHT', default=None, minval=1)
    accel_chip = gcmd.get('ACCEL_CHIP', default=None)

    if accel_chip == '':
        accel_chip = None
    if accel_per_hz == '':
        accel_per_hz = None

    axis_config = next((item for item in AXIS_CONFIG if item['axis'] == axis), None)
    if axis_config is None:
        raise gcmd.error('AXIS selection invalid. Should be either x, y, a or b!')

    printer = klipper_config.get_printer()
    if create_graph:
        if accel_chip is None:
            accel_chip = find_axis_accelerometer(printer, 'xy' if axis in {'a', 'b'} else axis)
        k_accelerometer = printer.lookup_object(accel_chip, None)
        if k_accelerometer is None:
            raise gcmd.error(f'Accelerometer chip [{accel_chip}] was not found!')

    ConsoleOutput.print(f'Excitating {axis.upper()} axis at {freq:.1f}Hz for {duration} seconds')

    gcode = printer.lookup_object('gcode')
    toolhead = printer.lookup_object('toolhead')
    systime = printer.get_reactor().monotonic()

    # Get the default values for the acceleration per Hz and the test points
    compat = KlipperCompatibility(klipper_config)
    res_config = compat.get_res_tester_config()
    default_min_freq, default_max_freq, default_accel_per_hz, test_points = res_config

    if accel_per_hz is None:
        accel_per_hz = default_accel_per_hz

    # Move to the starting point
    if len(test_points) > 1:
        raise gcmd.error('Only one test point in the [resonance_tester] section is supported by Shake&Tune.')
    if test_points[0] == (-1, -1, -1):
        if z_height is None:
            raise gcmd.error(
                'Z_HEIGHT parameter is required if the test_point in [resonance_tester] section is set to -1,-1,-1'
            )
        # Use center of bed in case the test point in [resonance_tester] is set to -1,-1,-1
        # This is usefull to get something automatic and is also used in the Klippain modular config
        kin_info = toolhead.kin.get_status(systime)
        x = (kin_info['axis_minimum'].x + kin_info['axis_maximum'].x) / 2
        y = (kin_info['axis_minimum'].y + kin_info['axis_maximum'].y) / 2
        z = z_height
    else:
        x, y, z = test_points[0]
        if z_height is not None:
            z = z_height

    if x_pos is not None:
        x = x_pos
    if y_pos is not None:
        y = y_pos
    point = (x, y, z)

    toolhead.manual_move(point, feedrate_travel)
    toolhead.dwell(0.5)

    def vibrate():
        toolhead.dwell(0.5)
        test = vibrate_axis_at_static_freq(
            toolhead, gcode, axis_config['direction'], freq, duration, accel_per_hz, klipper_config
        )
        toolhead.dwell(0.5)
        return test

    if not create_graph:
        vibrate()
        return

    with start_worker() as worker:
        with Recorder(printer, k_accelerometer, worker).record(f'staticfreq_{axis.upper()}') as details:
            details['test'] = vibrate()
        worker.create_graph(freq=freq, duration=duration, accel_per_hz=accel_per_hz)
