"""Module of Klipper and Kalico that does nothing, for the printers that had Shake&Tune 7.

Their configuration still has a [shaketune] section, and a host refuses to start when no module answers to a section.
This file answers to it: it accepts every option, and tells the user to remove the section.
"""

import logging

MESSAGE = 'Shake&Tune 8 does not need the [shaketune] section any more. You can remove it from your configuration.'
# Moonraker, which shows the console, connects some seconds after the start of the host
CONSOLE_DELAY = 5.0  # seconds


class ShakeTuneStub:
    def __init__(self, config):
        self.printer = config.get_printer()
        # An option that nobody reads stops the host
        for option in config.get_prefix_options(''):
            config.get(option)
        self.printer.register_event_handler('klippy:connect', self._warn)
        self.printer.register_event_handler('klippy:ready', self._schedule_console_message)

    # Mainsail and Fluidd show the warnings of the configuration until the section is removed
    def _warn(self):
        try:
            configfile = self.printer.lookup_object('configfile')
            if hasattr(configfile, 'runtime_warning'):
                configfile.runtime_warning(MESSAGE)
        except Exception:
            logging.exception('Shake&Tune: no warning of the configuration on this host')

    def _schedule_console_message(self):
        try:
            reactor = self.printer.get_reactor()
            reactor.register_callback(self._say_in_console, reactor.monotonic() + CONSOLE_DELAY)
        except Exception:
            logging.exception('Shake&Tune: no console message on this host')

    # An error that leaves a callback of the reactor stops the host
    def _say_in_console(self, eventtime):
        try:
            self.printer.lookup_object('gcode').respond_info(MESSAGE)
        except Exception:
            logging.exception('Shake&Tune: no console message on this host')


def load_config(config):
    return ShakeTuneStub(config)
