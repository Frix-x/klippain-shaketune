"""Module of Klipper and Kalico, for the host tests only: SAVE_MOVES writes to a file the moves that the planner made,
and the number of commands that the host refused."""

import json


class MovesRecorder:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.path = config.get('path')
        self.moves = []
        self.refused_commands = 0
        self.printer.register_event_handler('klippy:connect', self._record_moves)
        self.printer.register_event_handler('gcode:command_error', self._count_refused_command)
        self.printer.lookup_object('gcode').register_command('SAVE_MOVES', self.cmd_SAVE_MOVES)

    # The toolhead gives each move of its planner to this function of the C code
    def _record_moves(self):
        toolhead = self.printer.lookup_object('toolhead')
        trapq_append = toolhead.trapq_append

        def record(trapq, *move):
            self.moves.append(move)
            trapq_append(trapq, *move)

        toolhead.trapq_append = record

    def _count_refused_command(self):
        self.refused_commands += 1

    def cmd_SAVE_MOVES(self, gcmd):
        self.printer.lookup_object('toolhead').wait_moves()
        with open(self.path, 'w') as file:
            json.dump({'moves': self.moves, 'refused_commands': self.refused_commands}, file)


def load_config(config):
    return MovesRecorder(config)
