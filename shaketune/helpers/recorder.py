# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: recorder.py
# Description: Streams the samples of a host accelerometer to the Shake&Tune worker process during a measurement,
#              so that they never accumulate in the host.

import time
from array import array
from contextlib import contextmanager
from itertools import chain
from typing import Any, Dict, Iterator, Optional

from ..worker_client import WorkerClient
from .printer_state import describe_accelerometer, describe_printer

DRAIN_INTERVAL = 0.25  # seconds


# Find the first chip that measures all the requested axes. A chip can be shared by several axes, such as 'xyz'
def find_axis_accelerometer(printer, axis: str = 'xy') -> Optional[str]:
    accel_chip_names = printer.lookup_object('resonance_tester').accel_chip_names
    for chip_axis, chip_name in accel_chip_names:
        if set(axis) <= set(chip_axis):
            return chip_name
    return None


class Recorder:
    def __init__(self, printer, accelerometer, worker: WorkerClient):
        self._printer = printer
        self._reactor = printer.get_reactor()
        self._accelerometer = accelerometer
        self._worker = worker
        self._client = None
        self._sample_count = 0
        self._losses = {}

    # Record everything that happens in the "with" block as one measurement. The block can add details about its test
    # to the given dictionary, to save them with the samples
    @contextmanager
    def record(self, name: str) -> Iterator[Dict[str, Any]]:
        self._worker.start_measurement(f'{name}_{time.strftime("%Y%m%d_%H%M%S")}')
        self._sample_count = 0
        self._losses = {}
        details = {'printer': describe_printer(self._printer)}
        self._client = self._accelerometer.start_internal_client()
        timer = self._reactor.register_timer(self._handle_drain_timer, self._reactor.monotonic() + DRAIN_INTERVAL)
        try:
            yield details
            self._client.finish_measurements()
            self._drain()
            sensor = {**describe_accelerometer(self._printer, self._accelerometer), **self._losses}
            self._worker.add_details({**details, 'sensor': sensor})
        finally:
            self._reactor.unregister_timer(timer)
            self._client.is_finished = True
            self._client = None
        if self._sample_count == 0:
            raise self._printer.command_error('No data received from the accelerometer! Please check its connection.')

    def _handle_drain_timer(self, eventtime: float) -> float:
        # Clients without a message list can only be read at the end of the measurement
        if hasattr(self._client, 'msgs'):
            self._drain()
        return self._reactor.monotonic() + DRAIN_INTERVAL

    # Take the samples out of the host client and send them to the worker
    def _drain(self) -> None:
        if hasattr(self._client, 'msgs'):
            messages, self._client.msgs = self._client.msgs, []
            for message in messages:
                self._send(self._trim(message['data']))
                # The hosts count these since the start of the measurement
                self._losses = {name: message[name] for name in ('errors', 'overflows') if name in message}
        else:
            self._send(self._client.get_samples())

    # Keep the samples between the start and end of the measurement, as get_samples() does. The end is only known
    # once finish_measurements() is called, and is equal to the start before that
    def _trim(self, samples):
        start, end = self._client.request_start_time, self._client.request_end_time
        if end <= start:
            end = float('inf')
        if samples and samples[0][0] >= start and samples[-1][0] <= end:
            return samples
        return [sample for sample in samples if start <= sample[0] <= end]

    def _send(self, samples) -> None:
        if samples:
            self._sample_count += len(samples)
            self._worker.add_samples(array('d', chain.from_iterable(samples)).tobytes())
