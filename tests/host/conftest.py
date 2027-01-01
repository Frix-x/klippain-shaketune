import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

HOST_TIMEOUT = 120  # seconds
START = 'X=125 Y=125 Z=20'  # the printer is not homed: its position is given to it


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


@pytest.fixture(scope='session')
def host_dir():
    path = os.environ.get('SHAKETUNE_HOST_DIR')
    if path is None:
        pytest.skip('SHAKETUNE_HOST_DIR is not set to a prepared Klipper or Kalico checkout')
    return Path(path).resolve()


@pytest.fixture
def run_gcode(host_dir, tmp_path):
    """Run G-code lines in the real host, from the START position, and return the moves that its planner made"""

    def run(*lines):
        config_file, gcode_file, moves_file = (tmp_path / name for name in ('printer.cfg', 'test.gcode', 'moves.json'))
        config = (Path(__file__).parent / 'printer.cfg').read_text()
        config_file.write_text(f'{config}\n[moves_recorder]\npath: {moves_file}\n')
        moves_file.unlink(missing_ok=True)
        gcode_file.write_text('\n'.join([f'SET_KINEMATIC_POSITION {START}', *lines, 'SAVE_MOVES']) + '\n')

        command = [sys.executable, 'klippy/klippy.py', config_file, '-i', gcode_file, '-l', tmp_path / 'klippy.log']
        command += ['-o', os.devnull, '-d', 'out/klipper.dict']
        subprocess.run(command, cwd=host_dir, timeout=HOST_TIMEOUT)
        log = (tmp_path / 'klippy.log').read_text(errors='replace')
        assert moves_file.exists(), f'the host stopped before the end of the G-code:\n{log[-3000:]}'
        recorded = json.loads(moves_file.read_text())
        assert recorded['refused_commands'] == 0, f'the host refused a command:\n{log[-3000:]}'
        return [Move(*move) for move in recorded['moves']]

    return run
