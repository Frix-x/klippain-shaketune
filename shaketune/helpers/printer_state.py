# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: printer_state.py
# Description: Temporarily changes the motion settings of the printer during a test.

from contextlib import contextmanager
from typing import Optional

from .console_output import ConsoleOutput

NO_LIMIT = 99999999.9  # finite, as Kalico divides by these limits


# Apply the given limits in the "with" block, then restore the previous ones even if there was an error
@contextmanager
def motion_settings(
    printer, max_accel: float, square_corner_velocity: Optional[float] = None, disable_input_shaper: bool = True
):
    gcode = printer.lookup_object('gcode')
    toolhead_info = printer.lookup_object('toolhead').get_status(printer.get_reactor().monotonic())

    new_limits = {'ACCEL': max_accel}
    old_limits = {'ACCEL': toolhead_info['max_accel']}
    if 'minimum_cruise_ratio' in toolhead_info:  # Klipper >= v0.12.0-239
        new_limits['MINIMUM_CRUISE_RATIO'] = 0
        old_limits['MINIMUM_CRUISE_RATIO'] = toolhead_info['minimum_cruise_ratio']
    if square_corner_velocity is not None:
        new_limits['SQUARE_CORNER_VELOCITY'] = square_corner_velocity
        old_limits['SQUARE_CORNER_VELOCITY'] = toolhead_info['square_corner_velocity']

    input_shaper = printer.lookup_object('input_shaper', None) if disable_input_shaper else None
    try:
        _set_velocity_limits(gcode, new_limits)
        if input_shaper is not None:
            input_shaper.disable_shaping()
            ConsoleOutput.print('Disabled [input_shaper] for the test')
        yield
    finally:
        _set_velocity_limits(gcode, old_limits)
        if input_shaper is not None:
            input_shaper.enable_shaping()
            ConsoleOutput.print('Re-enabled [input_shaper]')


# Lift the X and Y limits of the Kalico limited_* kinematics in the "with" block, as they reduce the excitation
@contextmanager
def lifted_axis_limits(kinematics):
    lifted_limits = {
        'max_velocities': lambda limits: [NO_LIMIT, NO_LIMIT, *limits[2:]],
        'max_accels': lambda limits: [NO_LIMIT, NO_LIMIT, *limits[2:]],
        'max_x_accel': lambda _: NO_LIMIT,
        'max_y_accel': lambda _: NO_LIMIT,
        'scale_per_axis': lambda _: False,
    }
    old_limits = {name: getattr(kinematics, name) for name in lifted_limits if hasattr(kinematics, name)}
    try:
        for name, old_limit in old_limits.items():
            setattr(kinematics, name, lifted_limits[name](old_limit))
        yield
    finally:
        for name, old_limit in old_limits.items():
            setattr(kinematics, name, old_limit)


def _set_velocity_limits(gcode, limits: dict) -> None:
    parameters = ' '.join(f'{name}={value}' for name, value in limits.items())
    gcode.run_script_from_command(f'SET_VELOCITY_LIMIT {parameters}')
