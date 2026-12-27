from types import SimpleNamespace

import pytest

from shaketune.helpers.motors_config_parser import MotorsConfigParser

ALL_FIELDS = {'CHOPCONF': {'toff': 0x0F}, 'PWMCONF': {'pwm_ofs': 0xFF}, 'COOLCONF': {'semin': 0x0F}}


class FakeDriver:
    def __init__(self, registers, read_registers):
        self.fields = SimpleNamespace(registers=registers, all_fields=ALL_FIELDS, get_field=self._get_field)
        self.read_registers = read_registers
        self.read_translate = None
        self.mcu_tmc = SimpleNamespace(get_register=lambda register: 7)
        self.current_helper = SimpleNamespace(get_current=lambda: (0.8, 0.5))

    def _get_field(self, name, value, register):
        return value & ALL_FIELDS[register][name]

    def get_status(self, eventtime=None):
        return {}


class FakePrinter:
    status_raw_config = {'printer': {'kinematics': 'corexy'}, 'stepper_x': {'microsteps': '16'}}

    def __init__(self, driver_name, driver):
        self._objects = {'configfile': self, f'{driver_name} stepper_x': driver}

    def get_printer(self):
        return self

    def lookup_object(self, name, default=None):
        return self._objects.get(name, default)


def parse_motors(driver_name, driver):
    return MotorsConfigParser(FakePrinter(driver_name, driver), motors=['stepper_x']).get_motors()


@pytest.mark.parametrize(
    'registers, read_registers, expected',
    [
        ({'CHOPCONF': 3}, [], {'CHOPCONF': {'toff': 3, 'intpol': '0'}}),
        ({'PWMCONF': 36}, [], {'PWMCONF': {'ofs': 36}}),
        ({'CHOPCONF': 3}, ['COOLCONF'], {'CHOPCONF': {'toff': 3, 'intpol': '0'}, 'COOLCONF': {'semin': 7}}),
    ],
)
def test_only_the_available_registers_are_reported(registers, read_registers, expected):
    (motor,) = parse_motors('tmc2209', FakeDriver(registers, read_registers))
    assert motor.get_registers() == expected


def test_tmc5262_is_detected():
    (motor,) = parse_motors('tmc5262', FakeDriver({'CHOPCONF': 3}, []))
    assert motor.get_config('tmc') == 'tmc5262'
