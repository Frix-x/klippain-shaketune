import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import pytest

RESONANCE_X = 62.0
RESONANCE_Y = 44.0
KLIPPY_TIMEOUT = 120  # seconds


class HostRun:
    """Outcome of G-code commands executed by the real Klipper or Kalico host code"""

    def __init__(self, returncode, log, results_folder):
        self.returncode = returncode
        self.log = log
        self._results_folder = results_folder

    def results(self, suffix):
        return sorted(self._results_folder.rglob(f'*{suffix}'))

    # Velocity limits printed by each call to the REPORT_LIMITS macro
    def reported_limits(self):
        return re.findall(r'^LIMITS (.+)$', self.log, re.MULTILINE)


@pytest.fixture(scope='session')
def host_dir():
    path = os.environ.get('SHAKETUNE_HOST_DIR')
    if path is None:
        pytest.skip('SHAKETUNE_HOST_DIR is not set to a prepared Klipper or Kalico checkout')
    return Path(path).resolve()


@pytest.fixture
def run_gcode(host_dir, tmp_path):
    def run(*commands, kinematics='corexy', extra_config=''):
        results_folder = tmp_path / 'results'
        replacements = {
            '@KINEMATICS@': kinematics,
            '@RESONANCE_X@': str(RESONANCE_X),
            '@RESONANCE_Y@': str(RESONANCE_Y),
            '@RESULTS@': str(results_folder),
        }
        config = (Path(__file__).parent / 'printer.cfg').read_text()
        for placeholder, value in replacements.items():
            config = config.replace(placeholder, value)
        config_file = tmp_path / 'printer.cfg'
        config_file.write_text(f'{config}\n{extra_config}\n')
        gcode_file = tmp_path / 'test.gcode'
        gcode_file.write_text('\n'.join(commands) + '\n')
        log_file = tmp_path / 'klippy.log'

        args = [sys.executable, 'klippy/klippy.py', config_file, '-i', gcode_file, '-l', log_file, '-v']
        args += ['-o', tmp_path / 'mcu.out', '-d', 'out/klipper.dict']
        process = subprocess.Popen([str(arg) for arg in args], cwd=host_dir, start_new_session=True)
        try:
            returncode = process.wait(timeout=KLIPPY_TIMEOUT)
            leftovers = _process_group_exists(process.pid)
        finally:
            if _process_group_exists(process.pid):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        assert not leftovers, 'processes are still running after the host exited'
        return HostRun(returncode, log_file.read_text(errors='replace'), results_folder)

    return run


def _process_group_exists(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True
