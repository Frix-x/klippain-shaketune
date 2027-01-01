"""A component of Moonraker that has only what the installer expects from the real one, which is not written yet:

- it is the folder moonraker_component/shaketune, loaded by Moonraker for the [shaketune] section of moonraker.conf;
- server.shaketune.propose answers with the version of dist/manifest.json, also on a printer that cannot run a test;
- /server/shaketune/ answers without a login.
"""

import json
import pathlib

from tornado.web import RequestHandler

from ...common import RequestType

FOLDER = pathlib.Path(__file__).resolve().parent.parent.parent


class Page(RequestHandler):
    def get(self):
        self.finish('Shake&Tune')


class ShakeTune:
    def __init__(self, config):
        server = config.get_server()
        self.version = json.loads((FOLDER / 'dist/manifest.json').read_text())['version']
        server.register_endpoint('/server/shaketune/propose', RequestType.GET, self._propose)
        server.lookup_component('application').mutable_router.add_handler('/server/shaketune/', Page, {})

    async def _propose(self, web_request):
        return {'version': self.version}


def load_component(config):
    return ShakeTune(config)
