# Shake&Tune: 3D printer analysis tools
#
# Adapted from Klipper's original resonance_tester.py file by Dmitry Butyugin <dmbutyugin@google.com>
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: resonance_test.py
# Description: Contains functions to test the resonance frequency of the printer and its components
#              by vibrating the toolhead in specific axis directions. This derive a bit from Klipper's
#              implementation as there are a couple of changes:
#                1. Original code doesn't use euclidean distance with projection for the coordinates calculation.
#                   The new approach implemented here ensures that the vector's total length remains constant (= L),
#                   regardless of the direction components. It's especially important when the direction vector
#                   involves combinations of movements along multiple axes like for the diagonal belt tests.
#                2. Original code doesn't allow Z axis movements that was added in order to test the Z axis resonance
#                   or CoreXZ belts frequency profiles as well.
#                3. There is the possibility to do a real static frequency test by specifying a duration and a
#                   fixed frequency to maintain.


import math
from collections import namedtuple
from typing import Any, Dict, Tuple

from ..helpers.compat import KlipperCompatibility
from ..helpers.console_output import ConsoleOutput
from ..helpers.printer_state import lifted_axis_limits, motion_settings

PAUSE_INTERVAL = 0.25  # seconds of motion queued between two pauses
PAUSE_DURATION = 0.01  # seconds

# Constant used to define the standard axis direction and names
AXIS_CONFIG = [
    {'axis': 'x', 'direction': (1, 0, 0), 'label': 'axis_X'},
    {'axis': 'y', 'direction': (0, 1, 0), 'label': 'axis_Y'},
    {'axis': 'a', 'direction': (1, -1, 0), 'label': 'belt_A'},
    {'axis': 'b', 'direction': (1, 1, 0), 'label': 'belt_B'},
    {'axis': 'corexz_x', 'direction': (1, 0, 1), 'label': 'belt_X'},
    {'axis': 'corexz_z', 'direction': (-1, 0, 1), 'label': 'belt_Z'},
]

testParams = namedtuple(
    'testParams', ['mode', 'min_freq', 'max_freq', 'accel_per_hz', 'hz_per_sec', 'sweeping_accel', 'sweeping_period']
)


# This class is used to generate the base vibration test sequences
# Note: it's almost untouched from the original Klipper code from Dmitry Butyugin
class BaseVibrationGenerator:
    def __init__(self, min_freq, max_freq, accel_per_hz, hz_per_sec):
        self.min_freq = min_freq
        self.max_freq = max_freq
        self.accel_per_hz = accel_per_hz
        self.hz_per_sec = hz_per_sec
        self.freq_start = min_freq
        self.freq_end = max_freq

    def prepare_test(self, freq_start=None, freq_end=None, accel_per_hz=None, hz_per_sec=None):
        if freq_start is not None:
            self.freq_start = freq_start
        if freq_end is not None:
            self.freq_end = freq_end
        if accel_per_hz is not None:
            self.accel_per_hz = accel_per_hz
        if hz_per_sec is not None:
            self.hz_per_sec = hz_per_sec

    def get_max_accel(self):
        return self.accel_per_hz * self.freq_end

    # Yield the segments of the test one by one, as preparing them all at once would stall the host
    def gen_test(self):
        freq = self.freq_start
        sign = 1.0
        time = 0.0
        while freq <= self.freq_end + 0.000001:
            t_seg = 0.25 / freq
            accel = self.accel_per_hz * freq
            time += t_seg
            yield time, sign * accel, freq
            time += t_seg
            yield time, -sign * accel, freq
            freq += 2.0 * t_seg * self.hz_per_sec
            sign = -sign


# This class is a derivative of BaseVibrationGenerator that adds slow sweeping acceleration to the test sequences (new style)
# Note: it's almost untouched from the original Klipper code from Dmitry Butyugin
class SweepingVibrationGenerator(BaseVibrationGenerator):
    def __init__(self, min_freq, max_freq, accel_per_hz, hz_per_sec, sweeping_accel=400.0, sweeping_period=1.2):
        super().__init__(min_freq, max_freq, accel_per_hz, hz_per_sec)
        self.sweeping_accel = sweeping_accel
        self.sweeping_period = sweeping_period

    def prepare_test(
        self,
        freq_start=None,
        freq_end=None,
        accel_per_hz=None,
        hz_per_sec=None,
        sweeping_accel=None,
        sweeping_period=None,
    ):
        super().prepare_test(freq_start, freq_end, accel_per_hz, hz_per_sec)
        if sweeping_accel is not None:
            self.sweeping_accel = sweeping_accel
        if sweeping_period is not None:
            self.sweeping_period = sweeping_period

    def get_max_accel(self):
        return super().get_max_accel() + (self.sweeping_accel if self.sweeping_period else 0.0)

    def gen_test(self):
        base_seq = super().gen_test()
        if not self.sweeping_period:
            # If sweeping_period == 0, just use the base sequence (old style pulse-only test)
            yield from base_seq
            return

        accel_fraction = math.sqrt(2.0) * 0.125
        t_rem = self.sweeping_period * accel_fraction
        sweeping_accel = self.sweeping_accel
        last_t = 0.0
        sig = 1.0
        accel_fraction += 0.25

        for next_t, accel, freq in base_seq:
            t_seg = next_t - last_t
            while t_rem <= t_seg:
                last_t += t_rem
                yield last_t, accel + sweeping_accel * sig, freq
                t_seg -= t_rem
                t_rem = self.sweeping_period * accel_fraction
                accel_fraction = 0.5
                sig = -sig
            t_rem -= t_seg
            yield next_t, accel + sweeping_accel * sig, freq
            last_t = next_t


# This class is a specialized generator for maintaining a single fixed frequency of vibration for a given duration.
# For simplicity, it uses the same old-style pulse pattern as the base class.
class StaticFrequencyVibrationGenerator(BaseVibrationGenerator):
    def __init__(self, freq, accel_per_hz, duration):
        # For a static frequency, min_freq = max_freq = freq, hz_per_sec doesn't matter.
        super().__init__(freq, freq, accel_per_hz, hz_per_sec=None)
        self.duration = duration

    def gen_test(self):
        freq = self.freq_start  # same as self.freq_end since static
        t_seg = 0.25 / freq
        accel = self.accel_per_hz * freq
        sign = 1.0
        time = 0.0
        # We'll produce pulses until we exceed the specified duration
        while time < self.duration:
            time += t_seg
            if time > self.duration:
                break
            yield time, sign * accel, freq

            time += t_seg
            if time > self.duration:
                break
            yield time, -sign * accel, freq
            sign = -sign


# This class manages and executes resonance tests, handling both old and new Klipper logic
class ResonanceTestManager:
    def __init__(self, toolhead, gcode, res_tester, compat):
        self.toolhead = toolhead
        self.gcode = gcode
        self.res_tester = res_tester
        self.reactor = self.toolhead.reactor
        self.compat = compat

    def get_parameters(self):
        """Get resonance tester parameters using the compatibility layer."""
        return self.compat.get_res_tester_parameters()

    def vibrate_axis(
        self, axis_direction, min_freq=None, max_freq=None, hz_per_sec=None, accel_per_hz=None
    ) -> Tuple[testParams, Dict[str, Any]]:
        base_min_freq, base_max_freq, base_aph, base_hps, base_s_period, base_s_accel = self.get_parameters()

        final_min_f = min_freq if min_freq is not None else base_min_freq
        final_max_f = max_freq if max_freq is not None else base_max_freq
        final_aph = accel_per_hz if accel_per_hz is not None else base_aph
        final_hps = hz_per_sec if hz_per_sec is not None else base_hps
        if final_max_f < final_min_f:
            raise self.toolhead.printer.command_error('FREQ_END must be higher than FREQ_START!')
        s_period = base_s_period
        s_accel = base_s_accel

        if s_period == 0 or self.compat.has_legacy_res_tester_api():
            ConsoleOutput.print('Using pulse-only test')
            gen = BaseVibrationGenerator(final_min_f, final_max_f, final_aph, final_hps)
            test_params = testParams('PULSE-ONLY', final_min_f, final_max_f, final_aph, final_hps, None, None)
        else:
            ConsoleOutput.print('Using pulse test with additional sweeping')
            gen = SweepingVibrationGenerator(final_min_f, final_max_f, final_aph, final_hps, s_accel, s_period)
            test_params = testParams('SWEEPING', final_min_f, final_max_f, final_aph, final_hps, s_accel, s_period)

        times = self._run_test_sequence(axis_direction, gen)
        self.toolhead.wait_moves()
        return test_params, self._describe_test(test_params, axis_direction, times)

    def vibrate_axis_at_static_freq(self, axis_direction, freq, duration, accel_per_hz) -> Dict[str, Any]:
        gen = StaticFrequencyVibrationGenerator(freq, accel_per_hz, duration)
        times = self._run_test_sequence(axis_direction, gen)
        self.toolhead.wait_moves()
        test_params = testParams('STATIC', freq, freq, accel_per_hz, None, None, None)
        return {**self._describe_test(test_params, axis_direction, times), 'duration': duration}

    # Everything needed to compute again the movements of the test, as its sequence is always the same
    def _describe_test(self, test_params, axis_direction, times) -> Dict[str, Any]:
        start_time, end_time = times
        return {
            **test_params._asdict(),
            'direction': self._normalize_direction(axis_direction),
            'start_time': start_time,
            'end_time': end_time,
        }

    # Return the start and end times of the sequence. It lasts longer than expected if the host had to pause it
    def _run_test_sequence(self, axis_direction, generator) -> Tuple[float, float]:
        toolhead = self.toolhead
        old_max_accel = toolhead.get_status(self.reactor.monotonic())['max_accel']
        with motion_settings(toolhead.printer, generator.get_max_accel()):
            with lifted_axis_limits(toolhead.get_kinematics()):
                return self._queue_moves(axis_direction, generator.gen_test(), old_max_accel)

    def _queue_moves(self, axis_direction, test_seq, old_max_accel):
        toolhead = self.toolhead
        reactor = self.reactor
        X, Y, Z, *extra_axes = toolhead.get_position()
        normalized_direction = self._normalize_direction(axis_direction)
        last_v = 0.0
        last_t = 0.0
        last_v2 = 0.0
        last_freq = 0.0
        last_pause_t = 0.0
        start_times = []

        for next_t, accel, freq in test_seq:
            t_seg = next_t - last_t
            if abs(accel) < 1e-6:
                # The hosts reject a null acceleration, and a move at constant velocity does not need one
                v = last_v
                d = v * t_seg
            else:
                self.compat.set_toolhead_acceleration(self.gcode, accel)
                v = last_v + accel * t_seg
                if abs(v) < 1e-6:
                    v = 0.0
                d = (v * v - last_v2) * (0.5 / accel)
            abs_v = abs(v)
            abs_last_v = abs(last_v)
            dX, dY, dZ = self._project_distance(d, normalized_direction)
            nX, nY, nZ = X + dX, Y + dY, Z + dZ

            if abs_v == 0.0 and abs_last_v == 0.0:
                toolhead.dwell(t_seg)
            else:
                if self.compat.can_limit_junction_speed():
                    toolhead.limit_next_junction_speed(abs_last_v)

                # If direction changed sign, must pass through zero velocity
                if v * last_v < 0:
                    d_decel = -last_v2 * (0.5 / accel)
                    decel_x, decel_y, decel_z = self._project_distance(d_decel, normalized_direction)
                    toolhead.move([X + decel_x, Y + decel_y, Z + decel_z, *extra_axes], abs_last_v)
                    toolhead.move([nX, nY, nZ, *extra_axes], abs_v)
                else:
                    toolhead.move([nX, nY, nZ, *extra_axes], max(abs_v, abs_last_v))

            # The host gives the end of the first movement once it is planned, without stopping the next ones
            if last_t == 0.0:
                toolhead.register_lookahead_callback(lambda move_end, t_seg=t_seg: start_times.append(move_end - t_seg))

            if math.floor(freq) > math.floor(last_freq):
                ConsoleOutput.print(f'Testing frequency: {freq:.1f} Hz')

            # Let the host do its other tasks regularly, as there can be hundreds of moves per second
            if next_t - last_pause_t >= PAUSE_INTERVAL:
                reactor.pause(reactor.monotonic() + PAUSE_DURATION)
                last_pause_t = next_t

            X, Y, Z = nX, nY, nZ
            last_t = next_t
            last_v = v
            last_v2 = v * v
            last_freq = freq

        # Decelerate to a stop in the direction of motion
        if last_v != 0.0:
            d_decel = 0.5 * last_v * abs(last_v) / old_max_accel
            ddX, ddY, ddZ = self._project_distance(d_decel, normalized_direction)
            self.compat.set_toolhead_acceleration(self.gcode, old_max_accel)
            toolhead.move([X + ddX, Y + ddY, Z + ddZ, *extra_axes], abs(last_v))

        end_time = toolhead.get_last_move_time() - abs(last_v) / old_max_accel
        return start_times[0], end_time

    @staticmethod
    def _normalize_direction(direction):
        magnitude = math.sqrt(sum(c * c for c in direction))
        if magnitude < 1e-12:
            raise ValueError('Invalid axis direction: zero magnitude')
        return tuple(c / magnitude for c in direction)

    @staticmethod
    def _project_distance(distance, normalized_direction):
        return (
            normalized_direction[0] * distance,
            normalized_direction[1] * distance,
            normalized_direction[2] * distance,
        )


def vibrate_axis(
    toolhead, gcode, axis_direction, min_freq, max_freq, hz_per_sec, accel_per_hz, res_tester, config
) -> Tuple[testParams, Dict[str, Any]]:
    compat = KlipperCompatibility(config)
    manager = ResonanceTestManager(toolhead, gcode, res_tester, compat)
    return manager.vibrate_axis(axis_direction, min_freq, max_freq, hz_per_sec, accel_per_hz)


def vibrate_axis_at_static_freq(
    toolhead, gcode, axis_direction, freq, duration, accel_per_hz, config
) -> Dict[str, Any]:
    compat = KlipperCompatibility(config, res_tester=None)
    manager = ResonanceTestManager(toolhead, gcode, None, compat)
    return manager.vibrate_axis_at_static_freq(axis_direction, freq, duration, accel_per_hz)
