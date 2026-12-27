# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: graph_creator.py
# Description: Base class for creating graphs using composition-based architecture


import abc
from pathlib import Path
from typing import List, Optional, Type

from matplotlib.figure import Figure

from ..helpers.stdata import Measurement
from ..shaketune_config import ShakeTuneConfig
from .base_models import Computation, PlotterStrategy


class GraphCreator(abc.ABC):
    """Base class for graph creators using composition-based architecture"""

    registry = {}

    @classmethod
    def register(cls, graph_type: str):
        """Decorator to register graph creator subclasses"""

        def decorator(subclass):
            cls.registry[graph_type] = subclass
            return subclass

        return decorator

    def __init__(
        self, config: ShakeTuneConfig, computation_class: Type[Computation], plotter_class: Type[PlotterStrategy]
    ):
        self._config = config
        self._version = ShakeTuneConfig.get_git_version()
        self._output_target: Optional[Path] = None

        self._computation_class = computation_class
        self._plotter = plotter_class()

    @abc.abstractmethod
    def configure(self, **kwargs) -> None:
        """Configure the graph creator with specific parameters"""
        pass

    @abc.abstractmethod
    def _create_computation(self, measurements: List[Measurement]) -> Computation:
        """Create the computation instance with proper configuration"""
        pass

    def create_graph(self, measurements: List[Measurement]) -> None:
        """Create and save the graph"""
        computation = self._create_computation(measurements)
        result = computation.compute()
        fig = self._plotter.plot(result)
        self._save_figure(fig)

    def _save_figure(self, fig: Figure) -> None:
        """Save the figure to disk"""
        if self._output_target is None:
            raise ValueError(
                'Output target not defined. Please call define_output_target() before trying to save the figure!'
            )

        fig.savefig(f'{self._output_target.with_suffix(".png")}', dpi=self._config.dpi)

    def define_output_target(self, filepath: Path) -> None:
        """Define the output file path"""
        # Remove the extension if it exists (to be safer when using the CLI mode)
        if filepath.suffix:
            filepath = filepath.with_suffix('')
        self._output_target = filepath
