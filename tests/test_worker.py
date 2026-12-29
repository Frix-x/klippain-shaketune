"""Exercise the recorder and the client together with the real worker process"""

import math
import time
from types import SimpleNamespace

import pytest
from matplotlib.figure import Figure
from fake_host import CommandError, FakePrinter

from shaketune import worker_client
from shaketune.graph_creators import StaticGraphCreator
from shaketune.helpers.recorder import Recorder
from shaketune.helpers.stdata import load_stdata
from shaketune.shaketune_config import ShakeTuneConfig
from shaketune.worker_client import WorkerClient

SAMPLE_RATE = 1600
GRAPH_OPTIONS = {'freq': 40.0, 'duration': 2.0, 'accel_per_hz': 60.0}


def sine_batches(start, duration, batch_size=160):
    count = int(duration * SAMPLE_RATE)
    samples = [
        (start + i / SAMPLE_RATE, 5000.0 * math.sin(2 * math.pi * 40.0 * i / SAMPLE_RATE), 0.0, 9800.0)
        for i in range(count)
    ]
    return [{'data': samples[i : i + batch_size]} for i in range(0, count, batch_size)]


class FakeAccelerometer:
    """Give a host-like client that receives all its batches at once"""

    def __init__(self, batches, end_time):
        self.client = SimpleNamespace(msgs=batches, request_start_time=10.0, request_end_time=10.0, is_finished=False)
        self.client.finish_measurements = lambda: setattr(self.client, 'request_end_time', end_time)

    data_rate = SAMPLE_RATE

    def start_internal_client(self):
        return self.client


def create_recorder(printer, accelerometer, worker):
    printer.objects['adxl345 Hotend'] = accelerometer
    return Recorder(printer, accelerometer, worker)


@pytest.fixture
def printer():
    return FakePrinter()


@pytest.fixture
def start_worker(printer, tmp_path):
    clients = []

    def start(timeout=60, **config):
        client = WorkerClient(
            printer, ShakeTuneConfig(tmp_path, **config), 'static frequency', tmp_path / 'result', timeout
        )
        clients.append(client)
        return client

    yield start
    for client in clients:
        client.close()
        client._process.wait(timeout=30)


def files(tmp_path):
    return sorted(file.name for file in tmp_path.iterdir())


def test_record_and_create_graph(printer, start_worker, tmp_path):
    accelerometer = FakeAccelerometer(sine_batches(9.5, 4.0), end_time=12.5)
    with start_worker(keep_raw_data=True) as worker:
        with create_recorder(printer, accelerometer, worker).record('staticfreq_X'):
            pass
        worker.create_graph(**GRAPH_OPTIONS)
    assert files(tmp_path) == ['result.png', 'result.stdata']
    (measurement,) = load_stdata(tmp_path / 'result.stdata')
    assert measurement['name'].startswith('staticfreq_X_')
    times = measurement['samples'][:, 0]
    assert (times[0], times[-1]) == (10.0, 12.5)
    assert accelerometer.client.msgs == []
    assert accelerometer.client.is_finished
    assert any('graph created successfully' in message for message in printer.lookup_object('gcode').messages)


def test_dotted_png_name_preserves_previous_graph(tmp_path):
    previous_graph = tmp_path / 'calibration.png'
    previous_graph.write_bytes(b'previous report')
    output = tmp_path / 'calibration.1.png'
    graph = StaticGraphCreator(ShakeTuneConfig(tmp_path))
    graph.define_output_target(output)
    graph._save_figure(Figure())

    assert previous_graph.read_bytes() == b'previous report'
    assert output.is_file()


def test_details_are_saved_with_the_samples(printer, start_worker, tmp_path):
    batches = [{**batch, 'errors': 0, 'overflows': index} for index, batch in enumerate(sine_batches(10.0, 2.0))]
    accelerometer = FakeAccelerometer(batches, end_time=12.0)
    with start_worker(keep_raw_data=True) as worker:
        with create_recorder(printer, accelerometer, worker).record('staticfreq_X') as details:
            details['test'] = {'mode': 'STATIC', 'start_time': 10.5}
        worker.create_graph(**GRAPH_OPTIONS)
    (measurement,) = load_stdata(tmp_path / 'result.stdata')
    assert measurement['test'] == {'mode': 'STATIC', 'start_time': 10.5}
    assert measurement['sensor'] == {
        'name': 'adxl345 Hotend',
        'rate': SAMPLE_RATE,
        'axes_map': ['x', 'z', 'y'],
        'errors': 0,
        'overflows': len(batches) - 1,
    }
    assert measurement['printer'] == {
        'host': 'Klipper',
        'host_version': 'v0.14.0',
        'kinematics': 'corexy',
        'position': [10.0, 20.0, 30.0],
        'limits': {'max_velocity': 300.0, 'max_accel': 5000.0, 'square_corner_velocity': 5.0},
        'input_shaper': {'shaper_type': 'mzv'},
    }
    assert measurement['shaketune_version']


def test_samples_leave_the_host_during_the_measurement(printer, start_worker, tmp_path):
    accelerometer = FakeAccelerometer(sine_batches(10.0, 2.0), end_time=20.0)
    reactor = printer.get_reactor()
    with start_worker(keep_raw_data=True) as worker:
        with create_recorder(printer, accelerometer, worker).record('staticfreq_X'):
            for start in (12.0, 14.0, 16.0, 18.0):
                reactor.pause(reactor.monotonic() + 0.3)
                assert accelerometer.client.msgs == []
                accelerometer.client.msgs.extend(sine_batches(start, 2.0))
            deadline = time.monotonic() + 30.0
            while worker._pending and time.monotonic() < deadline:
                reactor.pause(reactor.monotonic() + 0.1)
            assert not worker._pending
        worker.create_graph(**GRAPH_OPTIONS)
    (measurement,) = load_stdata(tmp_path / 'result.stdata')
    assert len(measurement['samples']) == 10 * SAMPLE_RATE


def test_raw_data_and_old_results_are_deleted(printer, start_worker, tmp_path):
    for index in range(3):
        (tmp_path / f'old{index}.png').touch()
        (tmp_path / f'old{index}.stdata').touch()
        time.sleep(0.01)
    with start_worker(keep_n_results=2) as worker:
        with create_recorder(printer, FakeAccelerometer(sine_batches(10.0, 2.0), 12.0), worker).record('staticfreq_X'):
            pass
        worker.create_graph(**GRAPH_OPTIONS)
    assert files(tmp_path) == ['old2.png', 'old2.stdata', 'result.png']


def test_no_samples_is_an_error(printer, start_worker):
    with start_worker() as worker, pytest.raises(CommandError, match='No data received'):
        with create_recorder(printer, FakeAccelerometer([], 12.0), worker).record('staticfreq_X'):
            pass


def test_interrupted_recording_leaves_nothing_behind(printer, start_worker, tmp_path):
    worker = start_worker()
    with pytest.raises(CommandError, match='move out of range'):
        with create_recorder(printer, FakeAccelerometer(sine_batches(10.0, 2.0), 12.0), worker).record('staticfreq_X'):
            reactor = printer.get_reactor()
            reactor.pause(reactor.monotonic() + 1.0)
            raise CommandError('move out of range')
    worker.close()
    assert worker._process.wait(timeout=30) == 0
    assert files(tmp_path) == []


def test_worker_errors_are_reported(printer, start_worker):
    with start_worker() as worker:
        worker.start_measurement('staticfreq_X')
        with pytest.raises(CommandError, match='unexpected keyword argument'):
            worker.create_graph(unknown_option=1)


def test_killed_worker_is_reported(printer, start_worker):
    with start_worker() as worker:
        worker._process.kill()
        with pytest.raises(CommandError, match='stopped unexpectedly'):
            worker.create_graph(**GRAPH_OPTIONS)


def test_timeout_stops_the_worker(printer, start_worker):
    worker = start_worker(timeout=0.01)
    with worker, pytest.raises(CommandError, match='not created within'):
        worker.create_graph(**GRAPH_OPTIONS)
    assert worker._process.wait(timeout=30) != 0


def test_worker_that_cannot_start_is_reported(monkeypatch, start_worker):
    monkeypatch.setattr(worker_client.sys, 'executable', '/nonexistent/python')
    with pytest.raises(CommandError, match='Unable to start'):
        start_worker()
