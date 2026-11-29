# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: axes_map_graph_creator.py
# Description: Axes map graph creator implementation

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ..helpers.accelerometer import MeasurementsManager
from ..shaketune_config import ShakeTuneConfig
from .graph_creator import GraphCreator

if TYPE_CHECKING:
    from .computations.axes_map_computation import AxesMapComputation


def _plotter():
    from .plotters.axes_map_plotter import AxesMapPlotter

    return AxesMapPlotter()


@GraphCreator.register('axes map')
class AxesMapGraphCreator(GraphCreator):
    """Axes map graph creator using composition-based architecture"""

    def __init__(self, config: ShakeTuneConfig):
        super().__init__(config, 'AxesMapComputation', _plotter)
        self._accel: Optional[int] = None
        self._current_axes_map: Optional[str] = None

    def configure(self, accel: int, current_axes_map: Optional[str] = None) -> None:
        """Configure the axes map detection parameters"""
        self._accel = accel
        self._current_axes_map = current_axes_map

    def _create_computation(self, measurements_manager: MeasurementsManager) -> AxesMapComputation:
        """Create the computation instance with proper configuration"""
        from .computations.axes_map_computation import AxesMapComputation

        return AxesMapComputation(
            measurements=measurements_manager.get_measurements(),
            accel=self._accel,
            st_version=self._version,
            current_axes_map=self._current_axes_map,
        )
