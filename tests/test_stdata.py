import json
from array import array

import numpy as np
import pytest
from zstandard import ZstdCompressor

from shaketune.helpers.stdata import StdataWriter, load_measurements

SAMPLES = np.arange(40, dtype=float).reshape(10, 4) / 3


def test_measurements_written_in_chunks_are_read_back(tmp_path):
    file = tmp_path / 'test.stdata'
    with StdataWriter(file) as writer:
        for name in ('first', 'second "quoted"'):
            writer.start_measurement(name)
            for chunk in (SAMPLES[:3], SAMPLES[3:]):
                writer.add_samples(array('d', chunk.ravel()))
        writer.start_measurement('empty')
        writer.commit()
    first, second, empty = load_measurements([file])
    assert [first['name'], second['name'], empty['name']] == ['first', 'second "quoted"', 'empty']
    np.testing.assert_array_equal(first['samples'], SAMPLES)
    np.testing.assert_array_equal(second['samples'], SAMPLES)
    assert len(empty['samples']) == 0
    assert list(tmp_path.iterdir()) == [file]


def test_details_only_belong_to_their_measurement(tmp_path):
    file = tmp_path / 'test.stdata'
    with StdataWriter(file) as writer:
        for name in ('first', 'second'):
            writer.start_measurement(name)
            if name == 'first':
                writer.add_details({'steady_periods': [[1.5, 2.5], [3.5, 4.5]]})
                writer.add_details({'sensor': {'name': 'adxl345 "hotend"', 'rate': 3200}})
            writer.add_samples(array('d', SAMPLES.ravel()))
        writer.commit()
    first, second = load_measurements([file])
    assert first['steady_periods'] == [[1.5, 2.5], [3.5, 4.5]]
    assert first['sensor'] == {'name': 'adxl345 "hotend"', 'rate': 3200}
    np.testing.assert_array_equal(first['samples'], SAMPLES)
    assert second.keys() == {'name', 'samples'}


def test_uncommitted_file_is_deleted(tmp_path):
    with StdataWriter(tmp_path / 'test.stdata') as writer:
        writer.start_measurement('first')
        writer.add_samples(array('d', SAMPLES.ravel()))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('damage', ['cut', 'cut_in_a_measurement', 'corrupted', 'not_compressed'])
def test_damaged_file_is_rejected(tmp_path, damage):
    samples = np.random.default_rng(0).random((20000, 4)).tolist()
    content = ZstdCompressor(level=1).compress(f'{json.dumps({"name": "belt_A", "samples": samples})}\n'.encode())
    middle = len(content) // 2
    damaged = {
        'cut': content[:20],
        'cut_in_a_measurement': content[:middle],
        'corrupted': content[:middle] + bytes(500) + content[middle + 500 :],
        'not_compressed': b'not a recording' * 10,
    }
    file = tmp_path / 'damaged.stdata'
    file.write_bytes(damaged[damage])
    with pytest.raises(ValueError, match='incomplete'):
        load_measurements([file])


def test_files_from_previous_versions_are_readable(tmp_path):
    file = tmp_path / 'v6.stdata'
    lines = ''.join(json.dumps({'name': name, 'samples': SAMPLES.tolist()}) + '\n' for name in ('belt_A', 'belt_B'))
    file.write_bytes(ZstdCompressor(level=11).compress(lines.encode()))
    measurements = load_measurements([file])
    assert [measurement['name'] for measurement in measurements] == ['belt_A', 'belt_B']
    np.testing.assert_array_equal(measurements[1]['samples'], SAMPLES)


def test_klipper_csv(tmp_path):
    file = tmp_path / 'adxl345-x.csv'
    file.write_text('#time,accel_x,accel_y,accel_z\n0.1,1,2,3\n0.2,4,5,6\n')
    (measurement,) = load_measurements([file])
    assert measurement['name'] == 'adxl345-x'
    np.testing.assert_array_equal(measurement['samples'], [[0.1, 1, 2, 3], [0.2, 4, 5, 6]])


def test_processed_klipper_csv_is_rejected(tmp_path):
    file = tmp_path / 'calibration.csv'
    file.write_text('#freq,psd_x,psd_y,psd_z,psd_xyz\n1,2,3,4,5\n')
    with pytest.raises(ValueError, match='not a Klipper raw accelerometer'):
        load_measurements([file])
