"""The printers of the tests: see real_moonraker.py. Without a checkout of Moonraker, the tests are skipped."""

import os
import platform

import pytest
from real_moonraker import PROCESSOR, Printer

import install


@pytest.fixture(scope='session')
def checkout():
    folder = os.environ.get('SHAKETUNE_MOONRAKER_DIR')
    if folder is None:
        pytest.skip('SHAKETUNE_MOONRAKER_DIR is not set to a checkout of Moonraker')
    assert PROCESSOR, f'no program is built for the processor of this machine ({platform.machine()})'
    return folder


@pytest.fixture
def make_printer(checkout):
    """Printers that a test builds, changes, starts and stops as it needs"""
    printers = []

    def make(**options):
        printers.append(Printer(checkout, **options))
        return printers[-1]

    try:
        yield make
    finally:
        for printer in printers:
            printer.stop()


@pytest.fixture(scope='module')
def shared_printer(checkout):
    printer = Printer(checkout).start()
    try:
        yield printer
    finally:
        printer.stop()


@pytest.fixture
def printer(shared_printer):
    """A printer whose Moonraker runs, shared by the tests of a file: each one leaves it with no program and no journal"""
    yield shared_printer
    shared_printer.close_clients()
    state = install.call(shared_printer.sock, 'server.shaketune.propose')
    assert state['running'] is None and not state['needs_restore'], state
    shared_printer.set_world()


@pytest.fixture
def client(printer):
    return printer.client()
