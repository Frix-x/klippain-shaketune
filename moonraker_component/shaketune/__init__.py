"""The Moonraker component of Shake&Tune, loaded for the [shaketune] section of moonraker.conf.

It serves the page, starts and stops the program `shaketune` of dist/, and relays its events. It knows no test, computes
nothing and reads no result: what a test is and what its events mean is in core/crates/runner.

    files.py      the page, the core for the browser, the documentation and the manifest, under /server/shaketune/
    program.py    the program of this machine, compared with dist/manifest.json before it is started
    runs.py       a program that runs: its events, its stop, what is kept of it

The API is described in ARCHITECTURE.md, section 4. A refusal of the component is a code, as the ones of the program:

    not_built         dist/ is missing: this folder is not the one of a release
    no_program        dist/ has no program that this machine can start
    program_changed   the program is not the file that was released
    program_ended     the program ended without saying why. "exit_code" is negative for the number of a signal
    busy              a program already runs
"""

import json
import pathlib

from tornado.web import RedirectHandler

from ...common import RequestType
from .files import Files
from .program import Program, Refusal, read_version
from .runs import Runs, collect

FOLDER = pathlib.Path(__file__).resolve().parent.parent.parent
# Under /server/files/ of Moonraker: the root of the recordings, and the folder of the results in the root "config"
RECORDINGS = 'shaketune_recordings'
RESULTS = 'config/ShakeTune_results'


class ShakeTune:
    def __init__(self, config):
        self.server = config.get_server()
        data = pathlib.Path(self.server.get_app_args()['data_path'])
        # The API socket of the host is the one that Moonraker itself uses
        self.socket = str(self.server.lookup_component('klippy_connection').uds_address)
        # G-code that `restore` will send: it is kept where only the user of the printer writes
        self.journal = str(data / 'misc/shaketune.journal')
        # Read only for the clients of Moonraker. The program keeps the folder small
        self.recordings = str(self.server.lookup_component('file_manager').register_data_folder(RECORDINGS))
        self.results = str(data / RESULTS)
        # Read once: it is the version that this Moonraker runs, also after an update that it did not restart for
        self.version = read_version(FOLDER / 'dist')
        self.program = Program(FOLDER / 'dist')
        self.runs = Runs(self.program, self._notify)
        self.proposals = []

        for name, request_type, handler in (
            ('propose', RequestType.GET, self._propose),
            ('start', RequestType.POST, self._start),
            ('stop', RequestType.POST, self._stop),
            ('restore', RequestType.POST, self._restore),
            ('watch', RequestType.POST, self._watch),
        ):
            self.server.register_endpoint(f'/server/shaketune/{name}', request_type, handler)
        self.server.register_notification('shaketune:event', 'shaketune')

        # After the endpoints, which the router then tries first
        application = self.server.lookup_component('application')
        address = f'{application.route_prefix}/server/shaketune'
        dist = FOLDER / 'dist'
        roots = (('core/', dist / 'wasm'), ('docs/', FOLDER / 'docs'), ('manifest.json', dist / 'manifest.json'))
        roots += (('', FOLDER / 'web'),)
        application.mutable_router.add_handler(f'{address}/(.*)', Files, {'roots': roots})
        application.mutable_router.add_handler(address, RedirectHandler, {'url': f'{address}/'})

    def _notify(self, run, event):
        self.server.send_event('shaketune:event', {'run': run, 'event': event})

    async def _propose(self, web_request):
        error = None
        # A test is left alone: the tests that were proposed before it are given again
        if self.runs.current is None:
            try:
                events = await collect(self.program, 'propose', self.socket)
            except Refusal as refusal:
                events, error = [], refusal.describe()
            self.proposals = [event for event in events if event.get('event') == 'proposal']
            for event in events:
                if event.get('event') == 'error':
                    error = {'code': event.get('code'), 'values': event.get('values')}
        return {
            'version': self.version,
            'proposals': self.proposals,
            'error': error,
            'running': self.runs.describe_current(),
            'last_run': self.runs.last,
            'needs_restore': self.runs.current is None and pathlib.Path(self.journal).exists(),
            'files': {'recordings': RECORDINGS, 'results': RESULTS},
        }

    async def _start(self, web_request):
        test = web_request.get('test')
        request = {'socket': self.socket, 'journal': self.journal, 'recordings': self.recordings}
        request.update(results=self.results, test=test)
        return await self._run('run', [json.dumps(request)], test)

    async def _restore(self, web_request):
        return await self._run('restore', [self.socket, self.journal])

    async def _run(self, command, arguments, test=None):
        try:
            return {'run': await self.runs.start(command, arguments, test)}
        except Refusal as refusal:
            raise self.server.error(refusal.code, 409) from None

    async def _stop(self, web_request):
        return {'run': self.runs.stop()}

    async def _watch(self, web_request):
        return {'seconds': self.runs.watch()}

    async def on_exit(self):
        await self.runs.leave()


def load_component(config):
    return ShakeTune(config)
