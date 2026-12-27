from types import SimpleNamespace

import pytest

from shaketune.helpers.printer_state import motion_settings

INITIAL_LIMITS = {'max_accel': 5000.0, 'minimum_cruise_ratio': 0.5, 'square_corner_velocity': 8.0}
PARAMETERS = {
    'ACCEL': 'max_accel',
    'MINIMUM_CRUISE_RATIO': 'minimum_cruise_ratio',
    'SQUARE_CORNER_VELOCITY': 'square_corner_velocity',
}


class FakePrinter:
    def __init__(self):
        self.limits = dict(INITIAL_LIMITS)
        self.shaping = True

    def lookup_object(self, name, default=None):
        return self

    def get_reactor(self):
        return SimpleNamespace(monotonic=lambda: 0.0)

    def get_status(self, eventtime):
        return dict(self.limits)

    def run_script_from_command(self, script):
        for parameter in script.split()[1:]:
            name, value = parameter.split('=')
            self.limits[PARAMETERS[name]] = float(value)

    def disable_shaping(self):
        self.shaping = False

    def enable_shaping(self):
        self.shaping = True


@pytest.mark.parametrize('fails', [False, True])
def test_settings_are_applied_then_restored(fails):
    printer = FakePrinter()
    try:
        with motion_settings(printer, 1500.0, square_corner_velocity=5.0):
            assert printer.limits == {'max_accel': 1500.0, 'minimum_cruise_ratio': 0, 'square_corner_velocity': 5.0}
            assert not printer.shaping
            if fails:
                raise RuntimeError
    except RuntimeError:
        pass
    assert printer.limits == INITIAL_LIMITS
    assert printer.shaping


def test_input_shaper_can_stay_enabled():
    printer = FakePrinter()
    with motion_settings(printer, 1500.0, disable_input_shaper=False):
        assert printer.shaping
