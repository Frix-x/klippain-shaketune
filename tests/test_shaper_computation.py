from types import SimpleNamespace

import numpy as np
import pytest

from shaketune.graph_creators.computations.shaper_computation import ShaperComputation

FREQ_BINS = np.arange(0.0, 401.0, 2.0)


@pytest.mark.parametrize(('max_freq', 'host_limit'), [(100.0, 150.0), (200.0, 200.0), (300.0, 200.0)])
def test_shapers_without_freq_bins_are_aligned_with_the_graph(monkeypatch, max_freq, host_limit):
    psd = np.exp(-(((FREQ_BINS - 50) / 5) ** 2))
    calibration_data = SimpleNamespace(freq_bins=FREQ_BINS, psd_sum=psd, psd_x=psd, psd_y=psd, psd_z=psd)
    # The value of this shaper at each frequency is the frequency itself
    shaper = SimpleNamespace(
        name='mzv', freq=50.0, vals=FREQ_BINS[FREQ_BINS <= host_limit], vibrs=0.01, smoothing=0.1, max_accel=5000.0
    )
    calibration = ('mzv', [shaper], None, calibration_data, 50.0, 0.1, False)
    monkeypatch.setattr(ShaperComputation, '_calibrate_shaper', lambda *args: calibration)

    time = np.arange(3200) / 3200
    samples = np.column_stack([time, np.sin(2 * np.pi * 50 * time), np.zeros((3200, 2))])
    measurements = [{'name': 'axis_X', 'samples': samples}]
    result = ShaperComputation(measurements, None, 5.0, max_freq, None, None, 'test').compute()

    vals = result.shaper_table_data['shapers'][0]['vals']
    assert vals == pytest.approx(np.minimum(result.calibration_data.freqs, host_limit))
