# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: axes_shaper_calibration.py
# Description: Provides a command for calibrating the input shaper of a 3D printer's axes using an accelerometer.
#              The script performs resonance tests along specified axes, starts and stops measurements,
#              and generates graphs for each axis to analyze the collected data.

from typing import Callable

from ..helpers.compat import KlipperCompatibility
from ..helpers.console_output import ConsoleOutput
from ..helpers.recorder import Recorder, find_axis_accelerometer
from ..helpers.resonance_test import AXIS_CONFIG, vibrate_axis
from ..worker_client import WorkerClient


def axes_shaper_calibration(gcmd, klipper_config, start_worker: Callable[..., WorkerClient]) -> None:
    printer = klipper_config.get_printer()
    toolhead = printer.lookup_object('toolhead')
    res_tester = printer.lookup_object('resonance_tester')
    systime = printer.get_reactor().monotonic()
    toolhead_info = toolhead.get_status(systime)

    # Get the default values for the frequency range and the acceleration per Hz
    compat = KlipperCompatibility(klipper_config)
    res_config = compat.get_res_tester_config()
    default_min_freq, default_max_freq, default_accel_per_hz, test_points = res_config

    min_freq = gcmd.get_float('FREQ_START', default=default_min_freq, minval=1)
    max_freq = gcmd.get_float('FREQ_END', default=default_max_freq, minval=1)
    hz_per_sec = gcmd.get_float('HZ_PER_SEC', default=1, minval=1)
    accel_per_hz = gcmd.get_float('ACCEL_PER_HZ', default=None)
    axis_input = gcmd.get('AXIS', default='all').lower()
    if axis_input not in {'x', 'y', 'all'}:
        raise gcmd.error('AXIS selection invalid. Should be either x, y, or all!')
    scv = gcmd.get_float('SCV', default=toolhead_info['square_corner_velocity'], minval=0)
    max_sm = gcmd.get_float('MAX_SMOOTHING', default=None, minval=0)
    feedrate_travel = gcmd.get_float('TRAVEL_SPEED', default=120.0, minval=20.0)
    z_height = gcmd.get_float('Z_HEIGHT', default=None, minval=1)
    max_scale = gcmd.get_int('MAX_SCALE', default=None, minval=1)
    accel_chip = gcmd.get('ACCEL_CHIP', default=None)

    if accel_per_hz == '':
        accel_per_hz = None
    if accel_chip == '':
        accel_chip = None

    if accel_per_hz is None:
        accel_per_hz = default_accel_per_hz

    gcode = printer.lookup_object('gcode')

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
        mid_x = (kin_info['axis_minimum'].x + kin_info['axis_maximum'].x) / 2
        mid_y = (kin_info['axis_minimum'].y + kin_info['axis_maximum'].y) / 2
        point = (mid_x, mid_y, z_height)
    else:
        x, y, z = test_points[0]
        if z_height is not None:
            z = z_height
        point = (x, y, z)

    # Filter axis configurations based on user input, assuming 'axis_input' can be 'x', 'y', 'all' (that means 'x' and 'y')
    filtered_config = [
        a for a in AXIS_CONFIG if a['axis'] == axis_input or (axis_input == 'all' and a['axis'] in ('x', 'y'))
    ]
    for config in filtered_config:
        # First we need to find the accelerometer chip suited for the axis (if not provided by the user)
        current_accel_chip = accel_chip  # Use manually specified chip if provided
        if current_accel_chip is None:
            current_accel_chip = find_axis_accelerometer(printer, config['axis'])
        if current_accel_chip is None:
            raise gcmd.error('No suitable accelerometer found for measurement!')
        k_accelerometer = printer.lookup_object(current_accel_chip, None)
        if k_accelerometer is None:
            raise gcmd.error(f'Accelerometer chip "{current_accel_chip}" not found!')

        with start_worker(f'_{config["label"]}') as worker:
            toolhead.manual_move(point, feedrate_travel)
            toolhead.dwell(0.5)
            toolhead.wait_moves()

            # Then do the actual measurements
            ConsoleOutput.print(f'Measuring {config["label"]}...')
            with Recorder(printer, k_accelerometer, worker).record(config['label']) as details:
                test_params, details['test'] = vibrate_axis(
                    toolhead,
                    gcode,
                    config['direction'],
                    min_freq,
                    max_freq,
                    hz_per_sec,
                    accel_per_hz,
                    res_tester,
                    klipper_config,
                )
            toolhead.dwell(0.5)
            toolhead.wait_moves()

            # And finally generate the graph for each measured axis
            ConsoleOutput.print(f'{config["axis"].upper()} axis frequency profile generation...')
            ConsoleOutput.print('This may take some time (1-3min)')
            worker.create_graph(scv=scv, max_smoothing=max_sm, test_params=test_params, max_scale=max_scale)
        toolhead.dwell(1)
