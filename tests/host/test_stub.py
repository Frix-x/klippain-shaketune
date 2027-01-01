"""The module that answers to the [shaketune] section of version 7, loaded by the real hosts."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parent.parent.parent
MESSAGE = 'Shake&Tune 8 does not need the [shaketune] section any more. You can remove it from your configuration.'
# Every option that a version from 5 to 7 accepted, and one that none of them knew
SECTION = """
[shaketune]
result_folder: ~/printer_data/config/ShakeTune_results
number_of_results_to_keep: 10
keep_raw_data: False
show_macros_in_webui: True
timeout: 600
measurements_chunk_size: 2
max_freq: 200
dpi: 300
option_of_a_later_version: 1
"""
CONSOLE_DELAY = 5  # seconds, as in the module


@pytest.fixture
def run_host(host_dir, tmp_path):
    """Start a copy of the host that has the module in one of its folders, and return what it said"""

    def run(place, section=SECTION):
        # The module is linked as the installer does it, in a copy, so that the checkout stays as it is
        klippy = tmp_path / 'host/klippy'
        shutil.copytree(host_dir / 'klippy', klippy, symlinks=True, ignore=shutil.ignore_patterns('shaketune'))
        (klippy / place / 'shaketune').symlink_to(REPOSITORY / 'klipper_stub')
        (klippy / 'extras/stub_observer.py').symlink_to(Path(__file__).parent / 'stub_observer.py')

        config_file, gcode_file, messages_file = (
            tmp_path / name for name in ('printer.cfg', 'test.gcode', 'said.json')
        )
        config = (Path(__file__).parent / 'printer.cfg').read_text()
        config_file.write_text(f'{config}\n{section}\n[stub_observer]\npath: {messages_file}\n')
        gcode_file.write_text(f'AXES_SHAPER_CALIBRATION\nSAVE_MESSAGES WAIT={CONSOLE_DELAY + 1}\n')
        command = [sys.executable, klippy / 'klippy.py', config_file, '-i', gcode_file, '-l', tmp_path / 'klippy.log']
        command += ['-o', os.devnull, '-d', host_dir / 'out/klipper.dict']
        subprocess.run(command, cwd=tmp_path, timeout=120)
        log = (tmp_path / 'klippy.log').read_text(errors='replace')
        assert messages_file.exists(), f'the host did not start, or stopped:\n{log[-3000:]}'
        return json.loads(messages_file.read_text())

    return run


@pytest.mark.parametrize('place', ['extras', 'plugins'])
def test_host_starts_with_every_option_and_tells_to_remove_the_section(host_dir, run_host, place):
    if not (host_dir / 'klippy' / place).is_dir():
        pytest.skip('only Kalico has this folder')
    said = run_host(place)
    console = '\n'.join(said['console'])
    assert console.count(MESSAGE) == 1
    # An old host has no warnings of the configuration: the console line is all that it gets
    assert [warning['message'] for warning in said['warnings']] == ([MESSAGE] if said['host_has_warnings'] else [])
    assert 'Unknown command:"AXES_SHAPER_CALIBRATION"' in console


def test_host_starts_with_an_empty_section(run_host):
    assert MESSAGE in '\n'.join(run_host('extras', '[shaketune]')['console'])
