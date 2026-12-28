from types import SimpleNamespace

import pytest

from shaketune.helpers.printer_state import lifted_axis_limits, motion_settings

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


@pytest.mark.parametrize('fails', [False, True])
@pytest.mark.parametrize(
    'limits',
    [
        {'max_velocities': [200.0, 100.0, 15.0], 'max_accels': [3000.0, 2000.0, 100.0], 'scale_per_axis': True},
        {'max_x_accel': 3000.0, 'max_y_accel': 2000.0, 'max_z_accel': 100.0, 'scale_per_axis': True},
    ],
)
def test_axis_limits_are_lifted_except_for_z_then_restored(limits, fails):
    kinematics = SimpleNamespace(**limits)
    try:
        with lifted_axis_limits(kinematics):
            lifted = vars(kinematics)
            assert lifted.keys() == limits.keys()
            assert not lifted['scale_per_axis']
            for name in limits.keys() & {'max_velocities', 'max_accels'}:
                assert min(lifted[name][:2]) > 1e6
                assert lifted[name][2] == limits[name][2]
            for name in limits.keys() & {'max_x_accel', 'max_y_accel'}:
                assert lifted[name] > 1e6
            assert lifted.get('max_z_accel') == limits.get('max_z_accel')
            if fails:
                raise RuntimeError
    except RuntimeError:
        pass
    assert vars(kinematics) == limits


def test_other_kinematics_are_left_untouched():
    kinematics = SimpleNamespace(max_z_accel=100.0)
    with lifted_axis_limits(kinematics):
        assert vars(kinematics) == {'max_z_accel': 100.0}
