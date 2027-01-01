"""Module of Klipper and Kalico, for the host tests only: SAVE_MESSAGES WAIT=<seconds> waits, then writes to a file
what the host said in the console and the warnings of its configuration."""

import json


class StubObserver:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.path = config.get('path')
        self.console = []
        gcode = self.printer.lookup_object('gcode')
        gcode.register_output_handler(self.console.append)
        gcode.register_command('SAVE_MESSAGES', self.cmd_SAVE_MESSAGES)

    def cmd_SAVE_MESSAGES(self, gcmd):
        reactor = self.printer.get_reactor()
        reactor.pause(reactor.monotonic() + gcmd.get_float('WAIT'))
        configfile = self.printer.lookup_object('configfile')
        said = {'console': self.console, 'warnings': configfile.get_status(reactor.monotonic()).get('warnings', [])}
        said['host_has_warnings'] = hasattr(configfile, 'runtime_warning')
        with open(self.path, 'w') as file:
            json.dump(said, file)


def load_config(config):
    return StubObserver(config)
