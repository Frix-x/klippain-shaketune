# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: shaketune.py
# Description: Main class implementation for Shake&Tune, handling Klipper initialization and
#              loading of the plugin, and the registration of the tuning commands


import os
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Tuple

from .commands import (
    axes_map_calibration,
    axes_shaper_calibration,
    compare_belts_responses,
    create_vibrations_profile,
    excitate_axis_at_freq,
)
from .helpers.console_output import ConsoleOutput
from .shaketune_config import ShakeTuneConfig
from .worker_client import WorkerClient

DEFAULT_FOLDER = '~/printer_data/config/ShakeTune_results'
DEFAULT_NUMBER_OF_RESULTS = 10
DEFAULT_KEEP_RAW_DATA = False
DEFAULT_MAX_FREQ = 200.0
DEFAULT_DPI = 150
DEFAULT_TIMEOUT = 600
DEFAULT_SHOW_MACROS = True
ST_COMMANDS = {
    'EXCITATE_AXIS_AT_FREQ': (
        'Maintain a specified excitation frequency for a period of time to diagnose and locate a source of vibrations'
    ),
    'AXES_MAP_CALIBRATION': (
        'Perform a set of movements to measure the orientation of the accelerometer '
        'and help you set the best axes_map configuration for your printer'
    ),
    'COMPARE_BELTS_RESPONSES': (
        'Perform a custom half-axis test to analyze and compare the '
        'frequency profiles of individual belts on CoreXY or CoreXZ printers'
    ),
    'AXES_SHAPER_CALIBRATION': 'Perform standard axis input shaper tests on one or both XY axes to select the best input shaper filter',
    'CREATE_VIBRATIONS_PROFILE': (
        'Run a series of motions to find speed/angle ranges where the printer could be '
        'exposed to VFAs to optimize your slicer speed profiles and TMC driver parameters'
    ),
}


class ShakeTune:
    def __init__(self, config) -> None:
        self._config = config
        self._printer = config.get_printer()
        self._worker = None
        self._printer.register_event_handler('klippy:connect', self._on_klippy_connect)
        self._printer.register_event_handler('klippy:ready', self._on_klippy_ready)
        self._printer.register_event_handler('klippy:shutdown', self._stop_worker)
        self._printer.register_event_handler('klippy:disconnect', self._stop_worker)

        # Register the console print output callback to the corresponding Klipper function
        gcode = self._printer.lookup_object('gcode')
        ConsoleOutput.register_output_callback(gcode.respond_info)

        st_config, timeout, show_macros = self._initialize_config(config)
        self._st_config = st_config
        self.timeout = timeout
        self._show_macros = show_macros

        self._register_commands()

    # Initialize the ShakeTune object and its configuration
    def _initialize_config(self, k_conf) -> Tuple[ShakeTuneConfig, float, bool]:
        result_folder = k_conf.get('result_folder', default=DEFAULT_FOLDER)
        keep_n_results = k_conf.getint('number_of_results_to_keep', default=DEFAULT_NUMBER_OF_RESULTS, minval=0)
        keep_raw_data = k_conf.getboolean('keep_raw_data', default=DEFAULT_KEEP_RAW_DATA)
        max_freq = k_conf.getfloat('max_freq', default=DEFAULT_MAX_FREQ, minval=100.0)
        dpi = k_conf.getint('dpi', default=DEFAULT_DPI, minval=100, maxval=500)
        # This option has no effect, but reading it allows the configurations that still have it to load
        self._has_ignored_option = k_conf.get('measurements_chunk_size', None) is not None
        st_config = ShakeTuneConfig(
            result_folder=Path(result_folder).expanduser().resolve(),
            keep_n_results=keep_n_results,
            keep_raw_data=keep_raw_data,
            max_freq=max_freq,
            max_freq_vibrations=max_freq * 5,
            dpi=dpi,
        )
        timeout = k_conf.getfloat('timeout', DEFAULT_TIMEOUT, above=0.0)
        show_macros = k_conf.getboolean('show_macros_in_webui', default=DEFAULT_SHOW_MACROS)
        return st_config, timeout, show_macros

    # Create the Klipper commands to allow the user to run Shake&Tune's tools
    def _register_commands(self) -> None:
        gcode = self._printer.lookup_object('gcode')
        measurement_commands = [
            ('EXCITATE_AXIS_AT_FREQ', self.cmd_EXCITATE_AXIS_AT_FREQ, ST_COMMANDS['EXCITATE_AXIS_AT_FREQ']),
            ('AXES_MAP_CALIBRATION', self.cmd_AXES_MAP_CALIBRATION, ST_COMMANDS['AXES_MAP_CALIBRATION']),
            ('COMPARE_BELTS_RESPONSES', self.cmd_COMPARE_BELTS_RESPONSES, ST_COMMANDS['COMPARE_BELTS_RESPONSES']),
            ('AXES_SHAPER_CALIBRATION', self.cmd_AXES_SHAPER_CALIBRATION, ST_COMMANDS['AXES_SHAPER_CALIBRATION']),
            ('CREATE_VIBRATIONS_PROFILE', self.cmd_CREATE_VIBRATIONS_PROFILE, ST_COMMANDS['CREATE_VIBRATIONS_PROFILE']),
        ]

        # Register Shake&Tune's measurement commands using the official Klipper API (gcode.register_command)
        # Doing this makes the commands available in Klipper but they are not shown in the web interfaces
        # and are only available by typing the full name in the console (like all the other Klipper commands)
        for name, command, description in measurement_commands:
            gcode.register_command(f'_{name}' if self._show_macros else name, command, desc=description)

        # Then, a hack to inject the macros into Klipper's config system in order to show them in the web
        # interfaces. This is not a good way to do it, but it's the only way to do it for now to get
        # a good user experience while using Shake&Tune (it's indeed easier to just click a macro button)
        if self._show_macros:
            configfile = self._printer.lookup_object('configfile')
            dirname = os.path.dirname(os.path.realpath(__file__))
            filename = os.path.join(dirname, 'dummy_macros.cfg')
            try:
                dummy_macros_cfg = configfile.read_config(filename)
            except Exception as err:
                raise self._config.error(f'Cannot load Shake&Tune dummy macro {filename}') from err

            for gcode_macro in dummy_macros_cfg.get_prefix_sections('gcode_macro '):
                gcode_macro_name = gcode_macro.get_name()

                # Replace the dummy description by the one from ST_COMMANDS (to avoid code duplication and define it in only one place)
                command = gcode_macro_name.split(' ', 1)[1]
                description = ST_COMMANDS.get(command, 'Shake&Tune macro')
                gcode_macro.fileconfig.set(gcode_macro_name, 'description', description)

                # Add the section to the Klipper configuration object with all its options
                if not self._config.fileconfig.has_section(gcode_macro_name.lower()):
                    self._config.fileconfig.add_section(gcode_macro_name.lower())
                for option in gcode_macro.fileconfig.options(gcode_macro_name):
                    value = gcode_macro.fileconfig.get(gcode_macro_name, option)
                    self._config.fileconfig.set(gcode_macro_name.lower(), option, value)
                    # Small trick to ensure the new injected sections are considered valid by Klipper config system
                    self._config.access_tracking[(gcode_macro_name.lower(), option.lower())] = 1

                # Finally, load the section within the printer objects
                self._printer.load_object(self._config, gcode_macro_name.lower())

    def _on_klippy_connect(self) -> None:
        # Check if the resonance_tester object is available in the printer
        # configuration as it is required for Shake&Tune to work properly
        res_tester = self._printer.lookup_object('resonance_tester', None)
        if res_tester is None:
            raise self._config.error(
                'No [resonance_tester] config section found in printer.cfg! Please add one to use Shake&Tune!'
            )

        # Ensure the output folders exist
        for f in self._st_config.get_results_subfolders():
            f.mkdir(parents=True, exist_ok=True)

    def _on_klippy_ready(self) -> None:
        if self._has_ignored_option:
            ConsoleOutput.print(
                'Shake&Tune: "measurements_chunk_size" has no effect anymore and can be removed from the [shaketune] section'
            )

    def _stop_worker(self) -> None:
        if self._worker is not None:
            self._worker.close()

    # Start the process that records the measurements and creates the graph of a command
    def _start_worker(self, graph_type: str, name_suffix: str = '') -> WorkerClient:
        date = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{graph_type.replace(" ", "")}_{date}{name_suffix}'
        output = self._st_config.get_results_folder(graph_type) / filename
        self._worker = WorkerClient(self._printer, self._st_config, graph_type, output, self.timeout)
        return self._worker

    # ------------------------------------------------------------------------------------------
    # Following are all the Shake&Tune commands that are registered to the Klipper console
    # ------------------------------------------------------------------------------------------

    def cmd_EXCITATE_AXIS_AT_FREQ(self, gcmd) -> None:
        excitate_axis_at_freq(gcmd, self._config, partial(self._start_worker, 'static frequency'))

    def cmd_AXES_MAP_CALIBRATION(self, gcmd) -> None:
        axes_map_calibration(gcmd, self._config, partial(self._start_worker, 'axes map'))

    def cmd_COMPARE_BELTS_RESPONSES(self, gcmd) -> None:
        compare_belts_responses(gcmd, self._config, partial(self._start_worker, 'belts comparison'))

    def cmd_AXES_SHAPER_CALIBRATION(self, gcmd) -> None:
        axes_shaper_calibration(gcmd, self._config, partial(self._start_worker, 'input shaper'))

    def cmd_CREATE_VIBRATIONS_PROFILE(self, gcmd) -> None:
        create_vibrations_profile(gcmd, self._config, partial(self._start_worker, 'vibrations profile'))
