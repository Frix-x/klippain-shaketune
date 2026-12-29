# Shake&Tune: 3D printer analysis tools
#
# Copyright (C) 2024 Félix Boisselier <felix@fboisselier.fr> (Frix_x on Discord)
# Licensed under the GNU General Public License v3.0 (GPL-3.0)
#
# File: worker.py
# Description: Entry point of the Shake&Tune worker process. It saves the samples streamed by the host while the
#              printer is moving, then creates the graph. Everything it has to say to the host is written to its
#              standard output, as one JSON object per line.

import json
import os
import sys
import traceback
from array import array
from pathlib import Path
from typing import BinaryIO

from .helpers.console_output import ConsoleOutput
from .helpers.worker_protocol import DETAILS, GRAPH, JOB, MEASUREMENT, SAMPLES, read_message
from .shaketune_config import ShakeTuneConfig


# Record the measurements, then create the graph. Return early if the host goes away before the end of the recording
def run(stream: BinaryIO) -> None:
    message = read_message(stream)
    if message is None:
        return
    kind, payload = message
    if kind != JOB:
        raise ValueError('the first message received by the worker is not a job')
    job = json.loads(payload)
    config = ShakeTuneConfig.from_dict(job['config'])
    output = Path(job['output'])
    version = ShakeTuneConfig.get_git_version()
    ConsoleOutput.print(f'Shake&Tune version: {version}')

    from .helpers.stdata import StdataWriter, load_stdata

    stdata_file = output.with_suffix('.stdata')
    with StdataWriter(stdata_file) as writer:
        while True:
            message = read_message(stream)
            if message is None:
                return
            kind, payload = message
            if kind == MEASUREMENT:
                writer.start_measurement(payload.decode())
                writer.add_details({'shaketune_version': version})
            elif kind == SAMPLES:
                writer.add_samples(array('d', payload))
            elif kind == DETAILS:
                writer.add_details(json.loads(payload))
            elif kind == GRAPH:
                options = json.loads(payload)
                writer.commit()
                break

    # Imported only now because loading matplotlib is slow and would compete with the host during the recording
    from .graph_creators import create_graph

    create_graph(job['graph_type'], config, output, load_stdata(stdata_file), options, Path(job['klippy_dir']))
    ConsoleOutput.print(f'{job["graph_type"]} graph created successfully!')

    if not config.keep_raw_data:
        stdata_file.unlink()
    _delete_old_results(output.parent, config.keep_n_results)


def _delete_old_results(folder: Path, keep_n_results: int) -> None:
    graphs = sorted(folder.glob('*.png'), key=lambda file: file.stat().st_mtime, reverse=True)
    for graph in graphs[keep_n_results:]:
        graph.with_suffix('.stdata').unlink(missing_ok=True)
        graph.unlink()


# Let the host run first, as delaying it can cause "Timer too close" errors
def _lower_priority() -> None:
    os.nice(19)
    os.sched_setscheduler(0, os.SCHED_BATCH, os.sched_param(0))


def main() -> None:
    # Keep the original standard output for the messages, so that nothing else can be written in the middle of them
    messages_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def send(**message) -> None:
        try:
            os.write(messages_fd, json.dumps(message).encode() + b'\n')
        except BrokenPipeError:
            pass  # The host is gone, which is handled when reading its messages

    ConsoleOutput.register_output_callback(lambda text: send(type='print', text=text))
    try:
        _lower_priority()
        run(sys.stdin.buffer)
        send(type='done')
    except Exception as e:
        send(type='error', text=str(e), traceback=traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    main()
