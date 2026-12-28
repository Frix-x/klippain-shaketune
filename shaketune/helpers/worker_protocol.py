# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: worker_protocol.py
# Description: Messages sent by the host to the Shake&Tune worker process through its standard input.
#              Each message is made of a one byte type, the size of its payload, and the payload.

import json
import struct
from typing import Any, BinaryIO, Optional, Tuple

HEADER = struct.Struct('<cI')

JOB = b'J'  # JSON: what to record and where to save it. Always the first message
MEASUREMENT = b'M'  # UTF-8 name of the measurement that the next samples belong to
SAMPLES = b'S'  # Native doubles, 4 per sample: time, accel_x, accel_y, accel_z
PERIODS = b'P'  # JSON: [start, end] times of the constant speed phases of the current measurement
GRAPH = b'G'  # JSON: options of the graph to create. Always the last message


def encode(kind: bytes, payload: bytes) -> bytes:
    return HEADER.pack(kind, len(payload)) + payload


def encode_json(kind: bytes, data: Any) -> bytes:
    return encode(kind, json.dumps(data).encode())


# Return None when the stream ends, even in the middle of a message
def read_message(stream: BinaryIO) -> Optional[Tuple[bytes, bytes]]:
    header = stream.read(HEADER.size)
    if len(header) < HEADER.size:
        return None
    kind, size = HEADER.unpack(header)
    payload = stream.read(size)
    return (kind, payload) if len(payload) == size else None
