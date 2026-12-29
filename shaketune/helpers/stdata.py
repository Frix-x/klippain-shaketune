# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: stdata.py
# Description: Reads and writes measurement files. A .stdata file is a Zstandard compressed text file with one JSON
#              object per line: {"name": ..., "samples": [[time, accel_x, accel_y, accel_z], ...]}, and
#              optional details about how the measurement was made: "sensor", "printer", "test", "shaketune_version" and
#              "steady_periods", the [start, end] times of its constant speed phases.
#              The legacy raw accelerometer CSV files from Klipper can also be read.

import json
import uuid
from array import array
from io import TextIOWrapper
from pathlib import Path
from typing import Any, Dict, List, TypedDict

import numpy as np
from zstandard import ZstdCompressor, ZstdDecompressor, ZstdError

COMPRESSION_LEVEL = 11  # Zstandard compression level (0 to 22, higher is slower but better compression)
CSV_HEADER = '#time,accel_x,accel_y,accel_z'


class _RequiredFields(TypedDict):
    name: str
    samples: np.ndarray


class Measurement(_RequiredFields, total=False):
    shaketune_version: str
    sensor: Dict[str, Any]
    printer: Dict[str, Any]
    test: Dict[str, Any]
    steady_periods: List[List[float]]


class StdataWriter:
    """Write measurements as they are recorded. The file only gets its final name when commit() is called"""

    def __init__(self, filename: Path):
        self._final_file = filename
        self._temp_file = filename.parent / f'snt_tmp-{uuid.uuid4().hex[:8]}.stdata'
        self._file = open(self._temp_file, 'wb')
        self._compressor = ZstdCompressor(level=COMPRESSION_LEVEL).stream_writer(self._file)
        self._in_measurement = False
        self._has_samples = False
        self._details = {}

    def __enter__(self) -> 'StdataWriter':
        return self

    def __exit__(self, *_) -> None:
        self._file.close()
        self._temp_file.unlink(missing_ok=True)

    def start_measurement(self, name: str) -> None:
        self._end_measurement()
        self._compressor.write(f'{{"name": {json.dumps(name)}, "samples": ['.encode())
        self._in_measurement = True
        self._has_samples = False
        self._details = {}

    def add_samples(self, samples: array) -> None:
        rows = json.dumps([samples[i : i + 4].tolist() for i in range(0, len(samples), 4)])[1:-1]
        self._compressor.write(f'{", " if self._has_samples else ""}{rows}'.encode())
        self._has_samples = True

    # Written at the end of the measurement, as its samples are already being written
    def add_details(self, details: Dict[str, Any]) -> None:
        self._details.update(details)

    def commit(self) -> None:
        self._end_measurement()
        self._compressor.close()
        self._temp_file.replace(self._final_file)

    def _end_measurement(self) -> None:
        if self._in_measurement:
            details = ''.join(f', {json.dumps(key)}: {json.dumps(value)}' for key, value in self._details.items())
            self._compressor.write(f']{details}}}\n'.encode())
            self._in_measurement = False


def load_stdata(filename: Path) -> List[Measurement]:
    measurements = []
    try:
        with open(filename, 'rb') as f, ZstdDecompressor().stream_reader(f) as decompressor:
            for line in TextIOWrapper(decompressor, encoding='utf-8'):
                if line.strip():
                    measurement = json.loads(line)
                    # Convert to NumPy right away as nested lists use a lot more memory
                    measurement['samples'] = np.asarray(measurement['samples'], dtype=np.float64)
                    measurements.append(measurement)
    except (ZstdError, ValueError) as err:
        raise ValueError(f'{filename} is damaged or incomplete!') from err
    if not measurements:
        raise ValueError(f'{filename} is empty or incomplete!')
    return measurements


def load_csvs(filenames: List[Path]) -> List[Measurement]:
    measurements = []
    for filename in filenames:
        with open(filename) as f:
            if not any(line.strip().startswith(CSV_HEADER) for line in f):
                raise ValueError(f'{filename} is not a Klipper raw accelerometer data file!')
        samples = np.loadtxt(filename, comments='#', delimiter=',', ndmin=2)
        if samples.shape[1] != 4:
            raise ValueError(f'{filename} does not have the expected 4 columns!')
        measurements.append({'name': filename.stem, 'samples': samples})
    return measurements


def load_measurements(filenames: List[Path]) -> List[Measurement]:
    extensions = {filename.suffix for filename in filenames}
    if extensions == {'.stdata'}:
        return [measurement for filename in filenames for measurement in load_stdata(filename)]
    if extensions == {'.csv'}:
        return load_csvs(filenames)
    raise ValueError('Only .stdata or legacy Klipper raw accelerometer CSV files are supported!')
