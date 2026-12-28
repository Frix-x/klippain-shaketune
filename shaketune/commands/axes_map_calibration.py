# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: axes_map_calibration.py
# Description: Provides a command for calibrating the axes map of a 3D printer using an accelerometer.
#              The script moves the printer head along specified axes, starts and stops measurements,
#              and performs post-processing to analyze the collected data.

from typing import Callable

from ..helpers.console_output import ConsoleOutput
from ..helpers.printer_state import motion_settings
from ..helpers.recorder import Recorder, find_axis_accelerometer
from ..worker_client import WorkerClient

SEGMENT_LENGTH = 30  # mm


def axes_map_calibration(gcmd, config, start_worker: Callable[..., WorkerClient]) -> None:
    z_height = gcmd.get_float('Z_HEIGHT', default=20.0)
    speed = gcmd.get_float('SPEED', default=80.0, minval=20.0)
    accel = gcmd.get_int('ACCEL', default=1500, minval=100)
    feedrate_travel = gcmd.get_float('TRAVEL_SPEED', default=120.0, minval=20.0)

    printer = config.get_printer()
    toolhead = printer.lookup_object('toolhead')
    systime = printer.get_reactor().monotonic()

    accel_chip = find_axis_accelerometer(printer, 'xy')
    k_accelerometer = printer.lookup_object(accel_chip, None)
    if k_accelerometer is None:
        raise gcmd.error('Multi-accelerometer configurations are not supported for this macro!')
    pconfig = printer.lookup_object('configfile')
    current_axes_map = pconfig.status_raw_config[accel_chip].get('axes_map', None)

    kin_info = toolhead.kin.get_status(systime)
    mid_x = (kin_info['axis_minimum'].x + kin_info['axis_maximum'].x) / 2
    mid_y = (kin_info['axis_minimum'].y + kin_info['axis_maximum'].y) / 2
    _, _, _, *extra_axes = toolhead.get_position()

    x_start, x_end = mid_x - SEGMENT_LENGTH / 2, mid_x + SEGMENT_LENGTH / 2
    y_start, y_end = mid_y - SEGMENT_LENGTH / 2, mid_y + SEGMENT_LENGTH / 2
    segments = [
        ('axesmap_X', [x_end, y_start, z_height, *extra_axes]),
        ('axesmap_Y', [x_end, y_end, z_height, *extra_axes]),
        ('axesmap_Z', [x_end, y_end, z_height + SEGMENT_LENGTH, *extra_axes]),
    ]

    with start_worker() as worker:
        recorder = Recorder(printer, k_accelerometer, worker)
        with motion_settings(printer, accel, square_corner_velocity=5.0):
            toolhead.move([x_start, y_start, z_height, *extra_axes], feedrate_travel)
            toolhead.dwell(0.5)
            for name, end_position in segments:
                with recorder.record(name) as details:
                    details['test'] = {'speed': speed, 'accel': accel, 'distance': SEGMENT_LENGTH}
                    toolhead.dwell(0.5)
                    toolhead.move(end_position, speed)
                    toolhead.dwell(0.5)
                toolhead.dwell(0.5)
        toolhead.wait_moves()

        ConsoleOutput.print('Analysis of the movements...')
        ConsoleOutput.print('This may take some time (1-3min)')
        worker.create_graph(accel=accel, current_axes_map=current_axes_map)
