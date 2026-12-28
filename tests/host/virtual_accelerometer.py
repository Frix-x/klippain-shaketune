# Shake&Tune: 3D printer analysis tools
#
# File: virtual_accelerometer.py
# Description: Test-only Klipper module that emulates an accelerometer in batch mode. It reads the planned
#              toolhead motion and returns the response of a machine with one known resonance per axis.
#              It also adds commands to check the state of the printer from the tests.

import math

from . import adxl345, bulk_sensor

GRAVITY = 9806.65  # mm/s²
AXIS_LIMITS = ('max_velocities', 'max_accels', 'max_x_accel', 'max_y_accel', 'scale_per_axis')
BATCH_INTERVAL = 0.001  # Batch mode runs faster than real time, so motion must be collected at every reactor pause


class Resonance:
    def __init__(self, freq, damping_ratio, dt):
        omega = 2.0 * math.pi * freq
        omega_d = omega * math.sqrt(1.0 - damping_ratio**2)
        decay = math.exp(-damping_ratio * omega * dt)
        self._cos = decay * math.cos(omega_d * dt)
        self._sin = decay * math.sin(omega_d * dt) / omega_d
        self._stiffness = omega**2
        self._half_damping = damping_ratio * omega
        self._offset = 0.0
        self._velocity = 0.0

    # Advance by one sample with a constant base acceleration and return the acceleration of the toolhead
    def step(self, accel):
        rest = -accel / self._stiffness
        delta = self._offset - rest
        drift = self._velocity + self._half_damping * delta
        self._offset = rest + delta * self._cos + drift * self._sin
        self._velocity = (
            self._velocity * self._cos - (self._half_damping * self._velocity + self._stiffness * delta) * self._sin
        )
        return -2.0 * self._half_damping * self._velocity - self._stiffness * self._offset


class VirtualQueryHelper(adxl345.AccelQueryHelper):
    def __init__(self, printer, chip):
        super().__init__(printer)
        self._chip = chip

    def finish_measurements(self):
        self._chip.collect_remaining_motion()
        super().finish_measurements()


class VirtualAccelerometer:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.data_rate = config.getint('rate', 3200)
        self._resonances = [
            Resonance(
                config.getfloat(f'resonance_{axis}', above=0.0),
                config.getfloat('damping_ratio', 0.05, above=0.0, below=1.0),
                1.0 / self.data_rate,
            )
            for axis in 'xyz'
        ]
        self._sample_count = 0
        self._start_time = 0.0
        self._velocity = (0.0, 0.0, 0.0)
        self._peak_accel = 0.0
        gcode = self.printer.lookup_object('gcode')
        gcode.register_command('REPORT_STATE', self.cmd_REPORT_STATE)
        gcode.register_command('EXPECT_ERROR', self.cmd_EXPECT_ERROR)
        self.batch_bulk = bulk_sensor.BatchBulkHelper(
            self.printer, self._process_batch, self._start_measurements, batch_interval=BATCH_INTERVAL
        )

    def start_internal_client(self):
        client = VirtualQueryHelper(self.printer, self)
        self.batch_bulk.add_client(client.handle_batch)
        return client

    def collect_remaining_motion(self):
        self.printer.lookup_object('toolhead').flush_step_generation()
        message = self._process_batch(None)
        if message:
            for client_cb in list(self.batch_bulk.client_cbs):
                client_cb(message)
        self.printer.lookup_object('gcode').respond_info(f'PEAK_ACCEL {self._peak_accel:.3f}')

    def _start_measurements(self):
        self._start_time = self.printer.lookup_object('toolhead').get_last_move_time()
        self._sample_count = 0
        self._velocity = (0.0, 0.0, 0.0)
        self._peak_accel = 0.0

    # Convert the motion planned since the previous batch into accelerometer samples
    def _process_batch(self, eventtime):
        trapq = self.printer.lookup_object('motion_report').dtrapqs['toolhead']
        dt = 1.0 / self.data_rate
        first_time = self._start_time + self._sample_count * dt
        moves, _ = trapq.extract_trapq(first_time, 9999999999999999.0)
        samples = []
        for move in moves:
            end_time = move.print_time + move.move_t
            self._peak_accel = max(self._peak_accel, abs(move.accel))
            while True:
                sample_time = self._start_time + self._sample_count * dt
                if sample_time >= end_time:
                    break
                if sample_time >= move.print_time:
                    speed = move.start_v + move.accel * (sample_time - move.print_time)
                    velocity = (move.x_r * speed, move.y_r * speed, move.z_r * speed)
                else:
                    velocity = (0.0, 0.0, 0.0)
                accel = [
                    resonance.step((new - old) / dt)
                    for resonance, new, old in zip(self._resonances, velocity, self._velocity)
                ]
                self._velocity = velocity
                self._sample_count += 1
                samples.append((sample_time, accel[0], accel[1], accel[2] + GRAVITY))
        return {'data': samples, 'errors': 0, 'overflows': 0} if samples else {}

    # Print what a test must leave unchanged
    def cmd_REPORT_STATE(self, gcmd):
        toolhead = self.printer.lookup_object('toolhead')
        status = toolhead.get_status(self.printer.get_reactor().monotonic())
        limits = [
            status[name] for name in ('max_velocity', 'max_accel', 'minimum_cruise_ratio', 'square_corner_velocity')
        ]
        limits += [getattr(toolhead.get_kinematics(), name, None) for name in AXIS_LIMITS]
        extra_axes = toolhead.get_position()[3:]
        shapers = [shaper.n for shaper in self.printer.lookup_object('input_shaper').shapers]
        gcmd.respond_info(f'STATE limits={limits} shaper_pulses={shapers} extra_axes={extra_axes}')

    # Run a Shake&Tune command that must fail. The host would stop at the first error if it was called directly
    def cmd_EXPECT_ERROR(self, gcmd):
        try:
            getattr(self.printer.lookup_object('shaketune'), f'cmd_{gcmd.get("COMMAND")}')(gcmd)
        except self.printer.command_error as e:
            gcmd.respond_info(f'EXPECTED ERROR: {e}')
            return
        raise gcmd.error('The command was expected to fail')


def load_config(config):
    return VirtualAccelerometer(config)
