"""The programs that run: their events as they come, the stop of a test, and what is kept for a page that arrives later.

A program is a plain child process, and not one of asyncio, which kills its child processes when Moonraker restarts: a
program that restores a printer must be left alone. Once nobody reads its events any more, it stops its test and
restores the printer by itself.
"""

import asyncio
import contextlib
import secrets
import subprocess

from ...utils import json_wrapper as jsonw
from .program import Refusal

# The events of a program that are kept, the last one of each name
KEPT = ('status', 'hello', 'measurement', 'result', 'error')
# Time for which the frames are relayed after a page asked for them
LEASE = 30.0  # seconds
# Time that Moonraker gives to a test to stop and restore the printer, when it stops itself
LEAVING = 10.0  # seconds
LONGEST_LINE = 2**20  # bytes


class Output(asyncio.Protocol):
    """The output of a program: one event per line, as a JSON object. A line that is not one is skipped"""

    def __init__(self, receive, closed):
        # Called with each event
        self.receive = receive
        # A future, done once the program closed its output
        self.closed = closed
        self.rest = b''

    def data_received(self, data):
        *lines, rest = (self.rest + data).split(b'\n')
        # The start of a line without end is dropped: what comes until its end is then no event
        self.rest = rest if len(rest) <= LONGEST_LINE else b''
        for line in lines:
            self._read(line)

    def connection_lost(self, error):
        self._read(self.rest)
        if not self.closed.done():
            self.closed.set_result(None)

    def _read(self, line):
        try:
            event = jsonw.loads(line)
        except (ValueError, jsonw.JSONDecodeError):
            return
        if isinstance(event, dict):
            self.receive(event)


async def follow(process, receive):
    """Give each event of a program to `receive` as it comes, until the program is gone"""
    loop = asyncio.get_running_loop()
    closed = loop.create_future()
    transport, _ = await loop.connect_read_pipe(lambda: Output(receive, closed), process.stdout)
    try:
        await closed
    finally:
        # Also when nobody waits any more: the program then loses its reader
        transport.close()
    # Its output is closed: its end follows at once
    while process.poll() is None:
        await asyncio.sleep(0.02)


def tell_failure(process):
    """The event that a program owed, when it failed without an error. A negative code is the number of a signal"""
    return {'event': 'error', 'code': 'program_ended', 'values': {'exit_code': process.returncode}}


async def collect(program, *arguments):
    """Run the program to its end, and give its events. One of them is an error when it failed"""
    loop = asyncio.get_running_loop()
    process = await loop.run_in_executor(None, program.start, arguments, subprocess.DEVNULL)
    events = []
    await follow(process, events.append)
    if process.returncode != 0 and not any(event.get('event') == 'error' for event in events):
        events.append(tell_failure(process))
    return events


class Runs:
    """One program at a time, for a test or for the restore of the printer"""

    def __init__(self, program, notify):
        self.program = program
        # Called with the id of a run and one of its events
        self.notify = notify
        # What is kept of the program that runs, and of the last one that ended
        self.current = None
        self.last = None
        self.process = None
        self.follower = None
        self.is_stop_asked = False
        # Time of the loop at the `hello` of the program that runs
        self.hello_time = None
        self.watched_until = 0.0

    async def start(self, command, arguments, test=None):
        """Start the program and give the id of this run. It is refused while another one runs"""
        if self.current is not None:
            raise Refusal('busy')
        state = {'run': secrets.token_hex(8), 'command': command, 'test': test, **dict.fromkeys(KEPT)}
        # The place is taken before anything is waited for
        self.current, self.is_stop_asked, self.hello_time = state, False, None
        try:
            start = (self.program.start, [command, *arguments], subprocess.PIPE)
            self.process = await asyncio.get_running_loop().run_in_executor(None, *start)
        except BaseException:
            self.current = None
            raise
        self.follower = asyncio.ensure_future(self._follow(self.process, state))
        # A stop that came while the program was started
        if self.is_stop_asked:
            self.stop()
        return state['run']

    async def _follow(self, process, state):
        loop = asyncio.get_running_loop()

        def relay(event):
            name = event.get('event')
            # A frame is the whole spectrum so far: nothing is lost when nobody watches
            if name == 'frame' and loop.time() >= self.watched_until:
                return
            if name in KEPT:
                state[name] = event
            if name == 'hello':
                self.hello_time = loop.time()
            self.notify(state['run'], event)

        try:
            await follow(process, relay)
            if process.returncode != 0 and state['error'] is None:
                relay(tell_failure(process))
        finally:
            process.stdin.close()
            self.current, self.last, self.process = None, state, None
        # Said once the place is free: who hears it can start another program
        self.notify(state['run'], {'event': 'end', 'exit_code': process.returncode})

    def describe_current(self):
        """What is kept of the program that runs, with `elapsed`: the seconds since its `hello`, or None before it"""
        if self.current is None:
            return None
        elapsed = None if self.hello_time is None else asyncio.get_running_loop().time() - self.hello_time
        return {**self.current, 'elapsed': elapsed}

    def stop(self):
        """Ask the program to stop its test. Its input is closed behind: a second request has nothing to write to"""
        self.is_stop_asked = True
        if self.process is not None and not self.process.stdin.closed:
            # The program is ending when its input is gone
            with contextlib.suppress(OSError):
                self.process.stdin.write(b'stop\n')
            self.process.stdin.close()
        return self.current and self.current['run']

    def watch(self):
        self.watched_until = asyncio.get_running_loop().time() + LEASE
        return LEASE

    async def leave(self):
        """Moonraker stops: stop the test, and wait a moment for the printer to be restored. The program is not ended
        after that: it loses the reader of its events, which makes it stop and restore by itself"""
        self.stop()
        if self.follower is not None:
            await asyncio.wait([self.follower], timeout=LEAVING)
            self.follower.cancel()
