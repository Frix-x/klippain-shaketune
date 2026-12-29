import numpy as np
import pytest

from shaketune.graph_creators.computations.axes_map_computation import AxesMapComputation


@pytest.mark.parametrize(
    ('directions', 'status'),
    [([[0, 0, -1], [0, 1, 0], [1, 0, 0]], 'ok'), ([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], 'warning')],
    ids=['rotated', 'mirrored'],
)
def test_mirrored_orientation_is_reported(directions, status):
    computation = AxesMapComputation([], 1500, 'test')
    vectors = [np.array(direction, dtype=float) for direction in directions]
    result = computation._validate_results(vectors, [0.9] * 3, [1.0] * 3, 50.0, computation.EXPECTED_GRAVITY)
    assert result['status'] == status
    assert ('mirrored' in result['messages'][0]) == (status == 'warning')
