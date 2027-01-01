"""The real Moonraker with the real component and the page of this checkout, for real.mjs.

    python3 web/tests/journeys/real_printer.py <checkout of Moonraker>

It prints one line of JSON with its port and its data folder, and stops when its input is closed. The program is the
stand-in of tests/component, whose `test` says how a run goes. No host is connected to this Moonraker.
"""

import json
import shutil
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPOSITORY), str(REPOSITORY / 'tools'), str(REPOSITORY / 'tests/component')]

from real_moonraker import Printer  # noqa: E402

# What the stand-in proposes: a test that lasts a few seconds, one that dies, and one that the printer cannot run
PROPOSALS = [
    {'kind': 'input_shaper', 'test': {'kind': 'input_shaper', 'axis': 'x', 'frames': 60, 'interval': 0.05}},
    {'kind': 'input_shaper', 'test': {'kind': 'input_shaper', 'axis': 'y', 'dies': True}},
    {'kind': 'belts', 'unavailable': 'kinematics_without_belts', 'values': {}},
]


def main():
    printer = Printer(sys.argv[1])
    try:
        # The page, its documentation and its core in place of the small ones of the tests of the component
        for name in ('web', 'docs', 'dist/wasm'):
            shutil.rmtree(printer.release / name)
            shutil.copytree(REPOSITORY / name, printer.release / name, ignore=shutil.ignore_patterns('node_modules'))
        events = [{'event': 'proposal', 'seconds': 3.0, **proposal} for proposal in PROPOSALS]
        printer.set_world(propose={'events': events})
        # The result that the stand-in names at the end of a test
        result = (REPOSITORY / 'web/printer/demo/x.json').read_bytes()
        printer.write('config/ShakeTune_results/fake.json', result, folder=printer.data)
        # A page needs a trusted client: Moonraker refuses every call of another one
        with open(printer.data / 'config/moonraker.conf', 'a') as conf:
            conf.write('\n[authorization]\ntrusted_clients: 127.0.0.1\n')
        printer.start()
        print(json.dumps({'port': printer.port, 'data': str(printer.data)}), flush=True)
        sys.stdin.read()
    finally:
        printer.stop()


if __name__ == '__main__':
    main()
