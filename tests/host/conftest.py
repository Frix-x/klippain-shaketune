import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

HOST_TIMEOUT = 300  # seconds
START = (125, 125, 20)  # the printer is not homed: its position is given to it
ROOT = Path(__file__).parents[2]


class Move(NamedTuple):
    """A move of the planner: an acceleration, a constant speed, then a deceleration of the same size"""

    print_time: float
    accel_time: float
    cruise_time: float
    decel_time: float
    start_x: float
    start_y: float
    start_z: float
    direction_x: float
    direction_y: float
    direction_z: float
    start_speed: float
    cruise_speed: float
    accel: float

    @property
    def end_time(self):
        return self.print_time + self.accel_time + self.cruise_time + self.decel_time

    @property
    def end_speed(self):
        return self.cruise_speed - self.accel * self.decel_time

    @property
    def end(self):
        distance = (self.start_speed + self.cruise_speed) / 2 * self.accel_time + self.cruise_speed * self.cruise_time
        distance += (self.cruise_speed + self.end_speed) / 2 * self.decel_time
        start, direction = self[4:7], self[7:10]
        return tuple(position + distance * part for position, part in zip(start, direction))


@pytest.fixture(scope='session')
def host_dir():
    path = os.environ.get('SHAKETUNE_HOST_DIR')
    if path is None:
        pytest.skip('SHAKETUNE_HOST_DIR is not set to a prepared Klipper or Kalico checkout')
    return Path(path).resolve()


@pytest.fixture(scope='session')
def has_limited_kinematics(host_dir):
    """Kalico has kinematics with a limit for each axis"""
    return (host_dir / 'klippy/kinematics/limited_corexy.py').exists()


@pytest.fixture(scope='session')
def program():
    """The program `shaketune`, built by `cargo build --release -p shaketune-cli`"""
    path = os.environ.get('SHAKETUNE_PROGRAM', ROOT / 'core/target/release/shaketune')
    assert Path(path).exists(), f'{path} is missing: build it, or give another one in SHAKETUNE_PROGRAM'
    return path


@pytest.fixture
def run_gcode(host_dir, tmp_path):
    """Run G-code lines in the real host, from the START position, and return the moves that its planner made"""

    def run(*lines, kinematics='corexy', size=250, start=START):
        config_file, gcode_file, moves_file = (tmp_path / name for name in ('printer.cfg', 'test.gcode', 'moves.json'))
        config = (Path(__file__).parent / 'printer.cfg').read_text()
        config = config.replace('kinematics: corexy', f'kinematics: {kinematics}').replace(
            'position_max: 250', f'position_max: {size}'
        )
        config_file.write_text(f'{config}\n[moves_recorder]\npath: {moves_file}\n')
        moves_file.unlink(missing_ok=True)
        position = 'X={} Y={} Z={}'.format(*start)
        gcode_file.write_text('\n'.join([f'SET_KINEMATIC_POSITION {position}', *lines, 'SAVE_MOVES']) + '\n')

        command = [sys.executable, 'klippy/klippy.py', config_file, '-i', gcode_file, '-l', tmp_path / 'klippy.log']
        command += ['-o', os.devnull, '-d', 'out/klipper.dict']
        subprocess.run(command, cwd=host_dir, timeout=HOST_TIMEOUT)
        log = (tmp_path / 'klippy.log').read_text(errors='replace')
        assert moves_file.exists(), f'the host stopped before the end of the G-code:\n{log[-3000:]}'
        recorded = json.loads(moves_file.read_text())
        assert recorded['refused_commands'] == 0, f'the host refused a command:\n{log[-3000:]}'
        return [Move(*move) for move in recorded['moves']]

    return run
