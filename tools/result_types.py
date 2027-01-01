"""Writes the types of the results for the page, from the shape of the results that the tests of the core keep.

    python3 tools/result_types.py [--check]

It reads core/crates/core/tests/references/schema.json and writes web/compute/result.d.ts. With --check, it fails when
the file is not the one that it would write: the shape of the results changed, and the page must be looked at.
"""

import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
SCHEMA = REPOSITORY / 'core/crates/core/tests/references/schema.json'
OUTPUT = REPOSITORY / 'web/compute/result.d.ts'

PLAIN = {'number': 'number', 'text': 'string', 'boolean': 'boolean'}
# What the references cannot show: they have no value there, or an empty list
KNOWN = {
    'checks_run': 'string[]',
    'warnings': 'string[]',
    'unknown_parameters': 'string[]',
    'findings': 'Finding[]',
    'context': 'Context',
    'data.warnings': 'string[]',
    'data.extrapolated_axis': 'string | null',
    'data.comparison.stronger_belt': 'string | null',
    'data.belts[].unpaired_peaks': 'number[]',
    'data.constant_tone.fan': 'boolean | null',
    'data.shapers[].choice.against': 'string | null',
    'data.subject': 'Subject',
}
HEADER = """/** The results of the core. Written by tools/result_types.py from the references of the core: do not edit. */

export interface Grid { start: number; step: number; len: number }
export interface Subject { type: string; value?: unknown }
export interface Finding {
  id: string;
  severity: "error" | "warning" | "info";
  confidence: "low" | "medium" | "high";
  subject: string | null;
  values: { [name: string]: number };
  marks: { panel: string; from: number; to: number }[];
}
/** What the recording says of the printer and of the test. Every field can be missing */
export interface Context {
  host?: string | null;
  printer?: { kinematics?: string; host_version?: string; [name: string]: unknown } | null;
  sensor?: { name?: string; axes_map?: string; [name: string]: unknown } | null;
  test?: { kind?: string; [name: string]: unknown } | null;
  [name: string]: unknown;
}
"""


def is_grid(shape):
    return isinstance(shape, dict) and set(shape) == {'len', 'start', 'step'}


def write_type(shape, path, indent):
    if path in KNOWN:
        return KNOWN[path]
    if isinstance(shape, str):
        return PLAIN.get(shape, 'unknown')
    if isinstance(shape, list):
        return f'{write_type(shape[0], path + "[]", indent)}[]' if shape else 'unknown[]'
    if is_grid(shape):
        return 'Grid'
    if not shape:
        return '{ [name: string]: unknown }'
    inner = '  ' * (indent + 1)
    fields = [
        f'{inner}{name}: {write_type(value, f"{path}.{name}" if path else name, indent + 1)};'
        for name, value in shape.items()
    ]
    return '{\n' + '\n'.join(fields) + '\n' + '  ' * indent + '}'


def type_name(kind):
    return ''.join(word.capitalize() for word in kind.split('_')) + 'Result'


def write_types(schema):
    parts = [HEADER]
    for kind, shape in schema.items():
        # The kind is written as itself, so that the types of the tests can be told apart
        body = write_type(shape, '', 0).replace('kind: string;', f'kind: {json.dumps(kind)};')
        parts.append(f'export interface {type_name(kind)} {body}\n')
    names = ' | '.join(type_name(kind) for kind in schema)
    parts.append(f'export type Result = {names};\n')
    parts.append(f'export type Kind = {" | ".join(json.dumps(kind) for kind in schema)};\n')
    return '\n'.join(parts)


def main():
    content = write_types(json.loads(SCHEMA.read_text()))
    if '--check' not in sys.argv[1:]:
        OUTPUT.write_text(content)
    elif not OUTPUT.exists() or OUTPUT.read_text() != content:
        raise SystemExit(f'{OUTPUT} is not up to date: run python3 tools/result_types.py, and look at what uses it')


if __name__ == '__main__':
    main()
