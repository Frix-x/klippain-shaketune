"""Minimal stand-ins for the host objects used by the recorder and the worker client"""

import select
import time


class CommandError(Exception):
    pass


class FakeReactor:
    NEVER = 9999999999999999.0

    def __init__(self):
        self._fds = {}
        self._timers = []

    def monotonic(self):
        return time.monotonic()

    def register_fd(self, fd, callback):
        self._fds[fd] = callback
        return fd

    def unregister_fd(self, handler):
        del self._fds[handler]

    def register_timer(self, callback, waketime=NEVER):
        timer = [callback, waketime]
        self._timers.append(timer)
        return timer

    def update_timer(self, timer, waketime):
        timer[1] = waketime

    def unregister_timer(self, timer):
        self._timers.remove(timer)

    def pause(self, waketime):
        while True:
            now = time.monotonic()
            for timer in list(self._timers):
                if timer[1] <= now:
                    timer[1] = timer[0](now)
            ready, _, _ = select.select(list(self._fds), [], [], min(0.01, max(0.0, waketime - now)))
            for fd in ready:
                self._fds[fd](now)
            if time.monotonic() >= waketime:
                return time.monotonic()


class FakeGCode:
    def __init__(self):
        self.messages = []

    def respond_info(self, message):
        self.messages.append(message)


class FakeToolhead:
    def get_status(self, eventtime):
        return {'max_velocity': 300.0, 'max_accel': 5000.0, 'square_corner_velocity': 5.0, 'homed_axes': 'xyz'}

    def get_position(self):
        return [10.0, 20.0, 30.0, 0.0]


class FakeConfigFile:
    def get_status(self, eventtime):
        return {
            'settings': {
                'printer': {'kinematics': 'corexy'},
                'input_shaper': {'shaper_type': 'mzv'},
                'adxl345 hotend': {'axes_map': ['x', 'z', 'y']},
            }
        }


class FakePrinter:
    command_error = CommandError

    def __init__(self):
        self.reactor = FakeReactor()
        self.objects = {'gcode': FakeGCode(), 'configfile': FakeConfigFile(), 'toolhead': FakeToolhead()}

    def get_start_args(self):
        return {'software_version': 'v0.14.0'}

    def lookup_objects(self):
        return list(self.objects.items())

    def get_reactor(self):
        return self.reactor

    def lookup_object(self, name):
        return self.objects[name]
