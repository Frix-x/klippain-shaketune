# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: shaketune_config.py
# Description: Defines the ShakeTuneConfig class for handling configuration settings
#              and file paths related to Shake&Tune operations.


import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

RESULTS_SUBFOLDERS = {
    'axes map': 'axes_map',
    'belts comparison': 'belts',
    'input shaper': 'input_shaper',
    'vibrations profile': 'vibrations',
    'static frequency': 'static_freq',
}


@dataclass
class ShakeTuneConfig:
    result_folder: Path = Path.home() / 'printer_data/config/ShakeTune_results'
    keep_n_results: int = 10
    keep_raw_data: bool = False
    max_freq: float = 200.0
    max_freq_vibrations: float = 1000.0
    dpi: int = 150

    def get_results_folder(self, graph_type: str) -> Path:
        return self.result_folder / RESULTS_SUBFOLDERS[graph_type]

    def get_results_subfolders(self) -> List[Path]:
        return [self.result_folder / subfolder for subfolder in RESULTS_SUBFOLDERS.values()]

    # JSON compatible representation, used to give the configuration to the worker process
    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), 'result_folder': str(self.result_folder)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ShakeTuneConfig':
        return cls(**{**data, 'result_folder': Path(data['result_folder'])})

    # This runs git, so it must not be called from the host process
    @staticmethod
    def get_git_version() -> str:
        try:
            return subprocess.run(
                ['git', 'describe', '--tags', '--always'],
                cwd=Path(__file__).resolve().parent,
                capture_output=True,
                check=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return 'unknown'
