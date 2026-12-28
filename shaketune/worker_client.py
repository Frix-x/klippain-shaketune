# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: worker_client.py
# Description: Host side of the Shake&Tune worker process. It never blocks the host's reactor: samples are written
#              to a non-blocking pipe, and what does not fit waits in memory as plain bytes.

import json
import logging
import os
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import List, Tuple

from .helpers.worker_protocol import GRAPH, JOB, MEASUREMENT, PERIODS, SAMPLES, encode, encode_json
from .shaketune_config import ShakeTuneConfig

RETRY_INTERVAL = 0.05  # seconds before writing again to a full pipe
WAIT_INTERVAL = 0.05  # seconds


class WorkerClient:
    def __init__(self, printer, st_config: ShakeTuneConfig, graph_type: str, output: Path, timeout: float):
        self._printer = printer
        self._reactor = printer.get_reactor()
        self._gcode = printer.lookup_object('gcode')
        self._timeout = timeout
        self._pending = deque()
        self._received = b''
        self._creating_graph = False
        self._finished = False
        self._error = None

        # The configfile module is in the klippy folder on every host, wherever this plugin is installed
        klippy_dir = Path(sys.modules[type(printer.lookup_object('configfile')).__module__].__file__).resolve().parent
        try:
            self._process = subprocess.Popen(
                [sys.executable, '-m', 'shaketune.worker'],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                cwd=Path(__file__).resolve().parents[1],
            )
        except OSError as e:
            raise printer.command_error(f'Unable to start the Shake&Tune worker process: {e}') from e
        self._stdin_fd = self._process.stdin.fileno()
        self._stdout_fd = self._process.stdout.fileno()
        os.set_blocking(self._stdin_fd, False)
        os.set_blocking(self._stdout_fd, False)
        self._stdout_handler = self._reactor.register_fd(self._stdout_fd, self._handle_output)
        self._write_timer = self._reactor.register_timer(self._handle_write_timer)

        job = {
            'graph_type': graph_type,
            'config': st_config.to_dict(),
            'output': str(output),
            'klippy_dir': str(klippy_dir),
        }
        self._send(encode_json(JOB, job))

    def __enter__(self) -> 'WorkerClient':
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def start_measurement(self, name: str) -> None:
        self._check_error()
        self._send(encode(MEASUREMENT, name.encode()))

    def add_samples(self, samples: bytes) -> None:
        self._send(encode(SAMPLES, samples))

    def set_steady_periods(self, periods: List[Tuple[float, float]]) -> None:
        self._send(encode_json(PERIODS, periods))

    # Create the graph from everything recorded so far, and wait for it without blocking the host
    def create_graph(self, **options) -> None:
        self._check_error()
        self._creating_graph = True
        self._send(encode_json(GRAPH, options))
        eventtime = self._reactor.monotonic()
        endtime = eventtime + self._timeout
        while self._error is None and (self._stdout_handler is not None or self._process.poll() is None):
            if eventtime >= endtime:
                self._error = f'the graph was not created within {self._timeout:.0f} seconds'
                break
            eventtime = self._reactor.pause(eventtime + WAIT_INTERVAL)
        self._check_error()

    # Stop the worker. It cleans up by itself when its input is closed, except when it is busy creating the graph
    def close(self) -> None:
        if self._stdin_fd is None:
            return
        if not self._finished and self._error is None:
            self._error = 'the command was interrupted'
        self._pending.clear()
        self._reactor.unregister_timer(self._write_timer)
        self._stop_reading()
        self._stdin_fd = None
        self._process.stdin.close()
        self._process.stdout.close()
        if self._creating_graph and self._process.poll() is None:
            self._process.terminate()

    def _check_error(self) -> None:
        if self._error is not None:
            raise self._printer.command_error(f'Shake&Tune error: {self._error}')

    def _send(self, message: bytes) -> None:
        if self._stdin_fd is not None and self._error is None:
            self._pending.append(message)
            self._flush()

    def _flush(self) -> None:
        while self._pending:
            message = self._pending[0]
            try:
                written = os.write(self._stdin_fd, message)
            except BlockingIOError:
                self._reactor.update_timer(self._write_timer, self._reactor.monotonic() + RETRY_INTERVAL)
                return
            except BrokenPipeError:
                # The reason is given by the output of the worker, or by the end of it
                self._pending.clear()
                return
            if written == len(message):
                self._pending.popleft()
            else:
                self._pending[0] = message[written:]

    def _handle_write_timer(self, eventtime: float) -> float:
        self._flush()
        return self._reactor.monotonic() + RETRY_INTERVAL if self._pending else self._reactor.NEVER

    def _handle_output(self, eventtime: float) -> None:
        try:
            data = os.read(self._stdout_fd, 65536)
        except BlockingIOError:
            return
        if not data:
            self._stop_reading()
            if not self._finished and self._error is None:
                self._error = 'the worker process stopped unexpectedly'
            return
        *lines, self._received = (self._received + data).split(b'\n')
        for line in lines:
            self._handle_message(json.loads(line))

    def _handle_message(self, message: dict) -> None:
        if message['type'] == 'print':
            self._gcode.respond_info(message['text'].rstrip())
        elif message['type'] == 'done':
            self._finished = True
        elif message['type'] == 'error':
            logging.error('Shake&Tune worker error:\n%s', message['traceback'])
            self._error = message['text']

    def _stop_reading(self) -> None:
        if self._stdout_handler is not None:
            self._reactor.unregister_fd(self._stdout_handler)
            self._stdout_handler = None
