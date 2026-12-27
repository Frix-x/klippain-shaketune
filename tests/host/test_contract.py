"""Check the host features that Shake&Tune replaces with a fallback when they are missing, as no command would fail"""

import importlib
from types import SimpleNamespace


# Without this list, all the samples of a measurement would stay in the host until its end
def test_samples_can_be_taken_during_a_measurement(host_dir, monkeypatch):
    monkeypatch.syspath_prepend(host_dir / 'klippy')
    monkeypatch.syspath_prepend(host_dir)
    adxl345 = importlib.import_module('extras.adxl345')
    toolhead = SimpleNamespace(get_last_move_time=lambda: 1.0)
    client = adxl345.AccelQueryHelper(SimpleNamespace(lookup_object=lambda name: toolhead))

    client.handle_batch({'data': [(1.5, 0.0, 0.0, 0.0)]})
    messages, client.msgs = client.msgs, []
    assert messages == [{'data': [(1.5, 0.0, 0.0, 0.0)]}]
    client.handle_batch({'data': [(2.5, 0.0, 0.0, 0.0)]})
    assert client.msgs == [{'data': [(2.5, 0.0, 0.0, 0.0)]}]
    assert client.request_start_time == client.request_end_time == 1.0
