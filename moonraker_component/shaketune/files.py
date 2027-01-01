"""The files of the page, sent to anybody: no login is asked. Nothing outside of the given folders is ever sent."""

import asyncio
import mimetypes
import os

from tornado.iostream import StreamClosedError
from tornado.web import HTTPError, RequestHandler

# What a browser must be told for these files, whatever the tables of the system say
TYPES = {'.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm'}
CHUNK = 256 * 1024  # bytes


def open_file(roots, path, accepts_gzip):
    """Open the file of a path of the address: the file, its ETag, its size and its encoding. None when there is none.
    It reads the disk: it runs in a thread"""
    prefix, folder = next((prefix, folder) for prefix, folder in roots if path.startswith(prefix))
    name = path[len(prefix) :] if path else 'index.html'
    # A compressed copy beside a file is sent in its place to who can read it
    for candidate, encoding in ((f'{name}.gz', 'gzip'), (name, None)) if accepts_gzip else ((name, None),):
        try:
            root = os.path.realpath(folder)
            target = os.path.realpath(os.path.join(root, candidate))
            # Where the path really leads, once its "..", its links and an absolute path are followed
            if os.path.commonpath([root, target]) != root:
                return None
            file = open(target, 'rb')
        except (OSError, ValueError):
            continue
        status = os.fstat(file.fileno())
        return file, f'"{status.st_size:x}-{status.st_mtime_ns:x}"', status.st_size, encoding
    return None


def content_type(path):
    kind = TYPES.get(os.path.splitext(path)[1].lower()) or mimetypes.guess_type(path)[0] or 'application/octet-stream'
    return f'{kind}; charset=utf-8' if kind.startswith('text/') else kind


class Files(RequestHandler):
    """Sends the files of several folders, each one under its part of the address"""

    def initialize(self, roots):
        # Pairs of a start of path and a folder, or of a whole path and a file. The first start that a path has counts
        self.roots = roots

    async def get(self, path):
        loop = asyncio.get_running_loop()
        accepts_gzip = 'gzip' in self.request.headers.get('Accept-Encoding', '')
        found = await loop.run_in_executor(None, open_file, self.roots, path, accepts_gzip)
        if found is None:
            raise HTTPError(404)
        file, etag, size, encoding = found
        try:
            # The ETag of Tornado is kept until Moonraker restarts: this one changes with the file
            self.set_header('Cache-Control', 'no-cache')
            self.set_header('Etag', etag)
            self.set_header('Vary', 'Accept-Encoding')
            if etag in self.request.headers.get('If-None-Match', ''):
                self.set_status(304)
                return
            self.set_header('Content-Type', content_type(path or 'index.html'))
            self.set_header('Content-Length', size)
            if encoding:
                self.set_header('Content-Encoding', encoding)
            while True:
                chunk = await loop.run_in_executor(None, file.read, CHUNK)
                if not chunk:
                    break
                self.write(chunk)
                await self.flush()
        except StreamClosedError:
            # The browser left
            pass
        finally:
            file.close()
