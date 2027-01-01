import json

import result_types


def test_the_types_of_the_page_are_the_ones_of_the_results_of_the_core():
    content = result_types.write_types(json.loads(result_types.SCHEMA.read_text()))

    assert result_types.OUTPUT.read_text() == content, 'run python3 tools/result_types.py, and look at what uses it'


def test_a_shape_becomes_a_type():
    shape = {
        'data': {'kind': 'text', 'freqs': {'len': 'number', 'start': 'number', 'step': 'number'}, 'peaks': ['number']}
    }

    types = result_types.write_types({'belts': {**shape, 'findings': [], 'truncated': 'boolean', 'later': 'nothing'}})

    assert 'export interface BeltsResult {' in types
    assert '    kind: "belts";\n    freqs: Grid;\n    peaks: number[];' in types
    assert '  findings: Finding[];\n  truncated: boolean;\n  later: unknown;' in types
    assert 'export type Result = BeltsResult;' in types
