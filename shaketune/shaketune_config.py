# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: shaketune_config.py
# Description: Defines the ShakeTuneConfig class for handling configuration settings
#              and file paths related to Shake&Tune operations.


from pathlib import Path

from .helpers.console_output import ConsoleOutput

KLIPPER_FOLDER = Path.home() / 'klipper'
KLIPPER_LOG_FOLDER = Path.home() / 'printer_data/logs'
RESULTS_BASE_FOLDER = Path.home() / 'printer_data/config/K-ShakeTune_results'
RESULTS_SUBFOLDERS = {
    'axes map': 'axes_map',
    'belts comparison': 'belts',
    'input shaper': 'input_shaper',
    'vibrations profile': 'vibrations',
    'static frequency': 'static_freq',
}


class ShakeTuneConfig:
    def __init__(
        self,
        result_folder: Path = RESULTS_BASE_FOLDER,
        keep_n_results: int = 10,
        keep_raw_data: bool = False,
        chunk_size: int = 2,
        max_freq: float = 200.0,
        dpi: int = 150,
    ) -> None:
        self._result_folder = result_folder

        self.keep_n_results = keep_n_results
        self.keep_raw_data = keep_raw_data
        self.chunk_size = chunk_size
        self.max_freq = max_freq
        self.max_freq_vibrations = max_freq * 5  # 1000Hz is the default (5 * 200.0)
        self.dpi = dpi

        self.klipper_folder = KLIPPER_FOLDER
        self.klipper_log_folder = KLIPPER_LOG_FOLDER

    def get_results_folder(self, type: str = None) -> Path:
        if type is None:
            return self._result_folder
        else:
            return self._result_folder / RESULTS_SUBFOLDERS[type]

    def get_results_subfolders(self) -> Path:
        subfolders = [self._result_folder / subfolder for subfolder in RESULTS_SUBFOLDERS.values()]
        return subfolders

    _git_version = None

    @staticmethod
    def get_git_version() -> str:
        # The version is read once and cached: running `git describe` (a subprocess) from inside Klipper's main
        # process at the start of every test blocks the reactor and can contribute to "Timer too close" errors.
        # A failed lookup ('unknown') is not cached, so a later call can retry it.
        if ShakeTuneConfig._git_version is None:
            version = ShakeTuneConfig._read_git_version()
            if version == 'unknown':
                return version
            ShakeTuneConfig._git_version = version
        return ShakeTuneConfig._git_version

    @staticmethod
    def prefetch_git_version() -> None:
        # Fill the cache in a background thread: the thread only waits on the git subprocess (GIL released),
        # so a slow or stalled git cannot delay Klipper's startup or reactor
        import threading

        threading.Thread(target=ShakeTuneConfig.get_git_version, name='shaketune-version', daemon=True).start()

    @staticmethod
    def _read_git_version() -> str:
        # Plain git call instead of GitPython: same result without loading GitPython into Klipper
        import subprocess

        repo_path = Path(__file__).resolve().parents[1]
        try:
            for cmd in (['git', 'describe', '--tags'], ['git', 'rev-parse', '--short=7', 'HEAD']):
                # static argument list, no shell, no external input
                res = subprocess.run(cmd, cwd=repo_path, capture_output=True, text=True, timeout=5, check=False)
                if res.returncode == 0 and res.stdout.strip():
                    return res.stdout.strip()
            raise RuntimeError(res.stderr.strip() or 'git returned no version')
        except Exception as e:
            ConsoleOutput.print(f'Warning: unable to retrieve Shake&Tune version number: {e}')
            return 'unknown'
