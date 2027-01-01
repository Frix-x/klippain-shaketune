"""Serves the page at the addresses that the Moonraker component gives it, to work on the page without a printer.

    python3 tools/serve_page.py [--port 8137]

    /server/shaketune/          web/
    /server/shaketune/core/     dist/wasm/, the core for the page: "python3 tools/dist.py --wasm" builds it
    /server/shaketune/docs/     docs/

Nothing answers as Moonraker here: open the page with "#demo=voron" after its address, or drop a recording on it.
"""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

REPOSITORY = Path(__file__).resolve().parent.parent
PAGE = '/server/shaketune/'
# The folder of each address, the longest address first
FOLDERS = (
    (PAGE + 'core/', 'dist/wasm'),
    (PAGE + 'docs/', 'docs'),
    (PAGE, 'web'),
)


def find_file(address, repository=REPOSITORY):
    """The file of an address, or None when the address is not one of the page or leaves its folder"""
    path = unquote(urlsplit(address).path)
    for start, folder in FOLDERS:
        if path.startswith(start):
            root = (repository / folder).resolve()
            file = (root / path[len(start) :]).resolve()
            if file.is_dir():
                file = file / 'index.html'
            return file if file.is_relative_to(root) else None
    return None


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.wasm': 'application/wasm', '.js': 'text/javascript'}

    def __init__(self, *args, repository, **kwargs):
        self.repository = repository
        super().__init__(*args, **kwargs)

    def translate_path(self, path):
        file = find_file(path, self.repository)
        return str(file) if file else str(self.repository / 'web' / 'no such file')

    def end_headers(self):
        # A file that was just edited must be the one that the browser gets
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()


def create_server(port, repository=REPOSITORY):
    return ThreadingHTTPServer(('127.0.0.1', port), partial(Handler, repository=repository))


def main():
    parser = argparse.ArgumentParser(description='Serve the page without a printer')
    parser.add_argument('--port', type=int, default=8137)
    args = parser.parse_args()
    server = create_server(args.port)
    print(f'http://127.0.0.1:{server.server_port}{PAGE}#demo=voron')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
