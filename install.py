#!/usr/bin/env python3
"""Installs Shake&Tune 8 on a printer, updates it, removes it, or brings version 7 back.

    python3 install.py [--dry-run] [--yes] [--beta | --branch <name>] [--remove | --back-to-v7] [<printer data folder>]

detect() reads the machine and changes nothing. plan() turns what was found into a list of steps, as data. apply()
runs the steps and writes, before each one, how to undo it: a step that fails, Ctrl+C or a power cut never leaves a
printer half changed, as the same run or the next one puts everything back.

It talks to Moonraker through its unix socket, which asks for no login, and restarts the services through it: it is
never root and needs no sudo. Only the standard library, for Python 3.8 or newer.
"""

import argparse
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ORIGIN = 'https://github.com/Frix-x/klippain-shaketune.git'
V7_INSTALL = 'wget -O - https://raw.githubusercontent.com/Frix-x/klippain-shaketune/main/install.sh | bash'
V7_COMMANDS = (
    'AXES_MAP_CALIBRATION',
    'AXES_SHAPER_CALIBRATION',
    'COMPARE_BELTS_RESPONSES',
    'CREATE_VIBRATIONS_PROFILE',
    'EXCITATE_AXIS_AT_FREQ',
)
# The folder of dist/bin that has the program of each processor
PROGRAMS = {'aarch64': 'aarch64', 'armv7l': 'armv7', 'armv8l': 'armv7', 'x86_64': 'x86_64'}
OLDEST_MOONRAKER = (0, 9)
FREE_SPACE = 150  # MB
# In front of the lines of moonraker.conf that this program turned off
OFF = b'#~ '
NOTE_V7 = b'# Shake&Tune 7, turned off by the installer of Shake&Tune 8. Its option --back-to-v7 turns it on again.'
NOTE_V8 = b'# Shake&Tune 8. Its installer wrote these lines, and its option --remove takes them away.'
HEADER = re.compile(rb'\[([^\]]+)\]')
OPTION = re.compile(rb'(\w+)\s*[:=]\s*(.*\S)')
CLONE_TIMEOUT = 1800  # seconds
KLIPPER_TIMEOUT = 180
MOONRAKER_TIMEOUT = 120

log_file = None


class Refusal(Exception):
    """The reasons why nothing can be done here. Nothing was changed"""


class Failure(Exception):
    """A step did not work"""


def say(text=''):
    if log_file is not None:
        log_file.write(text + '\n')
        log_file.flush()
    try:
        print(text, flush=True)
    except OSError:
        # The terminal is gone, as after a closed session: the log file has the text
        sys.stdout = open(os.devnull, 'w')


def short(path):
    home = str(Path.home())
    return '~' + str(path)[len(home) :] if str(path).startswith(home + '/') else str(path)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git(*arguments, timeout=60, quiet=True):
    environment = {**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'LC_ALL': 'C'}
    pipe = subprocess.PIPE if quiet else None
    try:
        result = subprocess.run(
            ['git', *arguments], env=environment, stdout=subprocess.PIPE, stderr=pipe, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.decode(errors='replace').strip() if result.returncode == 0 else None


# ---------------------------------------------------------------------------------------------------------------------
# Moonraker
# ---------------------------------------------------------------------------------------------------------------------


class NoAnswer(Exception):
    """Moonraker is not there, or does not know the method"""


def call(sock, method, timeout=15, **params):
    """One request on the unix socket of Moonraker"""
    request = {'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params}
    try:
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(timeout)
            connection.connect(str(sock))
            connection.sendall(json.dumps(request).encode() + b'\x03')
            data = b''
            while True:
                chunk = connection.recv(65536)
                if not chunk:
                    raise NoAnswer(f'Moonraker closed the connection during {method}')
                *messages, data = (data + chunk).split(b'\x03')
                # Moonraker also sends what it tells to every client: only the answer has the identifier
                for answer in map(json.loads, messages):
                    if answer.get('id') == 1 and 'error' in answer:
                        raise NoAnswer(f'{method}: {answer["error"].get("message")}')
                    if answer.get('id') == 1:
                        return answer['result']
    except (OSError, ValueError) as error:
        raise NoAnswer(f'Moonraker does not answer to {method} ({error})') from None


def try_call(sock, method, **params):
    try:
        return call(sock, method, **params)
    except NoAnswer:
        return None


def server_process(sock):
    """The process that listens on a unix socket and its user, or None twice"""
    try:
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(5)
            connection.connect(str(sock))
            credentials = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i'))
            return struct.unpack('3i', credentials)[:2]
    except OSError:
        return None, None


def find_moonraker_files(sock, data):
    """The folder of the components of the Moonraker that listens on this socket, and its configuration file"""
    conf = data / 'config/moonraker.conf'
    try:
        pid = server_process(sock)[0]
        arguments = Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace').split('\0')
        folder = Path(os.readlink(f'/proc/{pid}/cwd'))
    except OSError:
        return None, conf
    for option in ('-c', '--configfile'):
        if option in arguments[:-1]:
            conf = folder / Path(arguments[arguments.index(option) + 1]).expanduser()
    scripts = [folder / argument for argument in arguments if Path(argument).name == 'moonraker.py']
    components = scripts[0].resolve().parent / 'components' if scripts else None
    return (components if components and components.is_dir() else None), conf


def component_version(sock):
    """The version that the component of Shake&Tune gives, or None when Moonraker did not load it"""
    info = try_call(sock, 'server.info') or {}
    if 'shaketune' not in info.get('components', []):
        return None
    return (try_call(sock, 'server.shaketune.propose') or {}).get('version')


def page_answers(sock):
    config = call(sock, 'server.config')['config']['server']
    host = config.get('host', '')
    host = '127.0.0.1' if host in ('', 'all', '0.0.0.0', '::') else host
    address = f'http://{host}:{config.get("port", 7125)}{config.get("route_prefix") or ""}/server/shaketune/'
    try:
        # A proxy of the environment must not be asked for an address of this machine
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(address, timeout=15).status == 200
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------------------------------------------------
# moonraker.conf, as bytes: it is never decoded, so its encoding and its line endings stay as they are
# ---------------------------------------------------------------------------------------------------------------------


def read_sections(lines):
    """The sections of a list of lines: name, first line, line after its last option, options"""
    sections = []
    for number, line in enumerate(lines):
        header = HEADER.match(line)
        option = OPTION.match(line)
        if header:
            sections.append({'name': header.group(1).strip().decode(errors='replace'), 'start': number, 'options': {}})
            sections[-1]['end'] = number + 1
        elif sections and line.strip() and not line.lstrip().startswith((b'#', b';')):
            sections[-1]['end'] = number + 1
            if option:
                sections[-1]['options'][option.group(1).decode()] = option.group(2).decode(errors='replace')
    return sections


def expand(home, value):
    return home / value[2:] if value.startswith('~/') else Path(value)


def is_update_of(section, home, folder=None):
    """True for the update section of Shake&Tune that follows this folder, or any other folder when None is given"""
    if (
        not section['name'].startswith('update_manager ')
        or 'klippain-shaketune' not in section['options'].get('origin', '').lower()
    ):
        return False
    followed = os.path.realpath(expand(home, section['options'].get('path', '')))
    return (folder is not None) == (followed == os.path.realpath(folder or ''))


def read_conf(data, home):
    """What moonraker.conf says of Shake&Tune: sections of version 8, of version 7, and of version 7 turned off"""
    clone = home / 'shaketune'
    lines = data.splitlines(keepends=True)
    sections = read_sections(lines)
    off = read_sections([line[len(OFF) :] if line.startswith(OFF) else b'\n' for line in lines])
    return {
        'lines': lines,
        'v8': [s for s in sections if s['name'] == 'shaketune' or is_update_of(s, home, clone)],
        'v7': [s for s in sections if is_update_of(s, home) and not is_update_of(s, home, clone)],
        'v7_off': [s for s in off if is_update_of(s, home)],
    }


def rewrite_conf(data, home, branch=None, v7=None):
    """moonraker.conf with the sections of version 8 for this branch (none without a branch), and the update section
    of version 7 turned 'on', turned 'off', or left as it is. Returns the new content, and each change with its lines"""
    conf = read_conf(data, home)
    lines = conf['lines']
    newline = b'\r\n' if data.count(b'\r\n') > data.count(b'\n') / 2 else b'\n'
    removed, replaced, changes = set(), {}, []

    def note_change(title, numbers):
        text = b''.join(lines[number] for number in numbers).decode(errors='replace')
        changes.append((title, tuple(text.strip().splitlines())))

    for section in conf['v8']:
        start = section['start']
        # The note and the empty line that came with the section go with it
        if start and lines[start - 1].strip() == NOTE_V8:
            start -= 2 if start > 1 and not lines[start - 2].strip() else 1
        removed.update(range(start, section['end']))
    # The empty line between two of these sections
    removed.update(n for n, line in enumerate(lines) if not line.strip() and {n - 1, n + 1} <= removed)
    if removed and not branch:
        note_change('Remove these lines of Shake&Tune 8:', sorted(removed))
    for section in conf['v7'] if v7 == 'off' else []:
        numbers = range(section['start'], section['end'])
        note_change('Turn off the updates of version 7, with "#~ " in front of these lines:', numbers)
        replaced.update({number: OFF + lines[number] for number in numbers})
        replaced[section['start']] = NOTE_V7 + newline + replaced[section['start']]
    for section in conf['v7_off'] if v7 == 'on' else []:
        numbers = range(section['start'], section['end'])
        note_change('Turn on the updates of version 7, without "#~ " in front of these lines:', numbers)
        replaced.update({number: lines[number][len(OFF) :] for number in numbers})
        if section['start'] and lines[section['start'] - 1].strip() == NOTE_V7:
            removed.add(section['start'] - 1)
    result = b''.join(replaced.get(number, line) for number, line in enumerate(lines) if number not in removed)
    if branch:
        block = [
            NOTE_V8,
            b'[update_manager shaketune]',
            b'type: git_repo',
            b'origin: ' + ORIGIN.encode(),
            b'path: ~/shaketune',
            b'primary_branch: ' + branch.encode(),
            b'managed_services: moonraker',
            b'',
            b'[shaketune]',
        ]
        title = 'Write the lines of Shake&Tune 8 again, as:' if removed else 'Add these lines at the end:'
        changes.append((title, tuple(line.decode() for line in block)))
        result += (b'' if not result or result.endswith(b'\n') else newline) + newline + newline.join(block) + newline
    return result, tuple(changes)


# ---------------------------------------------------------------------------------------------------------------------
# detect
# ---------------------------------------------------------------------------------------------------------------------


def check_clone(folder, program):
    """The version of a folder of Shake&Tune 8 whose files are complete and whose program runs here, else a Failure"""
    try:
        manifest = json.loads((folder / 'dist/manifest.json').read_bytes())
        for name, digest in manifest['files'].items():
            if sha256((folder / 'dist' / name).read_bytes()) != digest:
                raise ValueError(f'{name} is not the file that was released')
        for name in ('moonraker_component/shaketune', 'klipper_stub/__init__.py'):
            if not (folder / name).exists():
                raise ValueError(f'{name} is missing')
        command = [str(folder / 'dist/bin' / program / 'shaketune'), 'version']
        json.loads(subprocess.run(command, check=True, stdout=subprocess.PIPE, timeout=60).stdout)
        return str(manifest['version'])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as error:
        raise Failure(
            f'{short(folder)} is not complete, or its program does not run on this machine ({error})'
        ) from None


def read_clone(folder, program):
    """The folder of Shake&Tune 8, when it is there"""
    if not folder.exists():
        return None
    clone = {'branch': git('-C', str(folder), 'rev-parse', '--abbrev-ref', 'HEAD'), 'version': None}
    clone['commit'] = git('-C', str(folder), 'rev-parse', 'HEAD')
    # Files that git does not follow, as the ones that Python writes beside a module, are not a change
    clone['modified'] = bool(git('-C', str(folder), 'status', '--porcelain', '--untracked-files=no'))
    try:
        clone['version'] = check_clone(folder, program) if program and clone['commit'] else None
    except Failure:
        pass
    return clone


def is_running(home):
    """True when this program is changing the machine now: it holds its journal until its end, whatever ends it"""
    for path in (home / '.shaketune-install').glob('*/journal'):
        with open(path, 'rb') as journal:
            try:
                fcntl.flock(journal, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    return False


def find_open_journal(home):
    """The folder of the newest run that stopped before its end"""
    for run in sorted((home / '.shaketune-install').glob('*/journal'), reverse=True):
        entries = read_journal(run.parent)
        if entries and 'done' not in entries[-1]:
            return run.parent
    return None


def read_klipper(sock, home, stub):
    """What Moonraker says of Klipper, and what is in the place of the module of version 7"""
    info = try_call(sock, 'printer.info')
    if info is None:
        return None
    klipper = {
        'path': Path(info.get('klipper_path', '')),
        'state': info.get('state'),
        'message': info.get('state_message', ''),
    }
    status = (
        try_call(sock, 'printer.objects.query', objects={'print_stats': None, 'configfile': ['config']}) or {}
    ).get('status', {})
    config = status.get('configfile', {}).get('config')
    if config is None:
        return None
    klipper['printing'] = status.get('print_stats', {}).get('state') in ('printing', 'paused')
    klipper['section'] = 'shaketune' in config
    command = re.compile(r'\b(%s)\b' % '|'.join(V7_COMMANDS), re.IGNORECASE)
    macros = {name for name in config if name.split()[-1].upper() in V7_COMMANDS}
    klipper['renamed'] = sorted(name for name in macros if 'rename_existing' in config[name])
    klipper['callers'] = sorted(
        name
        for name, options in config.items()
        if name not in macros and any(command.search(str(value)) for value in options.values())
    )
    # Kalico also loads modules from "plugins"; the link is used where it already is
    places = [klipper['path'] / 'klippy' / folder / 'shaketune' for folder in ('extras', 'plugins')]
    link = next((place for place in places if os.path.lexists(place)), places[0])
    klipper['link'] = link
    klipper['is_link'] = link.is_symlink() or not os.path.lexists(link)
    klipper['target'] = Path(os.path.realpath(link)) if link.is_symlink() else None
    klipper['stub'] = klipper['target'] == Path(os.path.realpath(stub))
    return klipper


def detect(home, data=None, branch=None):
    """Read the machine. Nothing is changed"""
    clone_folder = home / 'shaketune'
    instances = sorted(path.parent.parent for path in home.glob('*_data/comms/moonraker.sock'))
    found = {
        'home': home,
        'user': os.geteuid(),
        'machine': platform.machine(),
        'git': shutil.which('git') is not None,
        'free': shutil.disk_usage(home).free // 2**20,
        'instances': instances,
        'data': Path(data).expanduser().resolve() if data else (instances[0] if len(instances) == 1 else None),
        'busy': is_running(home),
        'journal': find_open_journal(home),
        'clone_folder': clone_folder,
    }
    found['clone'] = read_clone(clone_folder, PROGRAMS.get(found['machine']))
    found['branch'] = branch or (found['clone'] or {}).get('branch') or 'stable'
    remote = git('ls-remote', ORIGIN, f'refs/heads/{found["branch"]}') if found['git'] else None
    found['remote'] = remote if remote is None else remote.split('\t')[0]
    if found['data'] is None:
        return found

    sock = found['sock'] = found['data'] / 'comms/moonraker.sock'
    info = found['moonraker'] = try_call(sock, 'server.info')
    if info is None:
        return found
    found['moonraker_user'] = server_process(sock)[1]
    found['components'], found['main_conf'] = find_moonraker_files(sock, found['data'])
    system = (try_call(sock, 'machine.system_info') or {}).get('system_info', {})
    units = system.get('instance_ids', {})
    restartable = {'klipper', 'moonraker'} <= set(units) and set(units.values()) <= set(
        system.get('available_services', [])
    )
    found['units'] = units if restartable else None
    found['running'] = component_version(sock)

    # Moonraker names each file of its configuration, so its rules of inclusion are not written again here
    files = [found['main_conf'].parent / file['filename'] for file in call(sock, 'server.config').get('files', [])]
    found['conf'] = {path: path.read_bytes() for path in [found['main_conf'], *files] if path.is_file()}
    shaketune = {path: read_conf(content, home) for path, content in found['conf'].items()}
    found['v7_update'] = [s for conf in shaketune.values() for s in conf['v7'] + conf['v7_off']]
    # Another printer of this machine that uses version 8: what they share must stay
    others = [path / 'config/moonraker.conf' for path in instances if path != found['data']]
    found['shared'] = any(read_conf(path.read_bytes(), home)['v8'] for path in others if path.is_file())

    link = found['components'] / 'shaketune' if found['components'] else None
    found['component_link'] = link
    found['component_target'] = Path(os.path.realpath(link)) if link and link.is_symlink() else None
    klipper = found['klipper'] = read_klipper(sock, home, clone_folder / 'klipper_stub')
    if klipper is None:
        return found

    # The module of version 7 is where the link goes, or beside the update section when the link was switched
    if klipper['target'] and not klipper['stub']:
        found['v7'] = klipper['target']
    else:
        folders = [expand(home, section['options'].get('path', '')) for section in found['v7_update']]
        found['v7'] = next(
            (folder / 'shaketune' for folder in [*folders, home / 'klippain_shaketune'] if folder.is_dir()), None
        )
    describe = (
        git('-C', str(found['v7'].parent), 'describe', '--tags', '--always') if found['v7'] and found['git'] else None
    )
    found['v7_version'] = (describe or '').lstrip('v').split('-')[0]
    return found


# ---------------------------------------------------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------------------------------------------------


def find_refusals(found, mode):
    """Why nothing can be done on this machine, in the words shown to the user"""
    if found['user'] == 0:
        return ['Do not run this as root or with sudo. Run it as the user that runs Klipper (often "pi").']
    if found['busy']:
        return ['This program is already running on this machine. Wait until it has finished.']
    if found['data'] is None and found['instances']:
        lines = [f'    {short(path)}' for path in found['instances']]
        return [
            'This machine has several printers. Run this once for each of them, with its folder after the command:',
            *lines,
        ]
    if found['data'] is None or found.get('moonraker') is None:
        return [
            'Moonraker was not found, or it does not answer.',
            f'This program looks for {short(found.get("sock", found["home"] / "printer_data/comms/moonraker.sock"))}.',
            'Start Moonraker, or update it if it is older than 2023, then run this again.',
            'If the data folder of your printer has another name, give it after the command.',
        ]
    if found['moonraker_user'] != found['user']:
        return ['Moonraker runs as another user of this machine. Run this as that user.']
    if found['units'] is None:
        return ['Moonraker cannot restart Klipper and Moonraker on this system, so this program cannot either.']
    # What an unfinished run changed is put back even when it left Klipper with an error
    if found['journal']:
        return []
    klipper = found['klipper']
    if klipper is None or klipper['state'] != 'ready':
        message = klipper['message'].strip().splitlines()[0] if klipper and klipper['message'].strip() else 'no answer'
        return [
            f'Klipper is not ready ({message}).',
            'Turn the printer on and correct its errors, then run this again.',
        ]
    if klipper['printing']:
        return ['A print is running or paused. Run this again when it is finished.']
    if not klipper['link'].parent.is_dir():
        return [f'The folder of Klipper was not found ({short(klipper["link"].parent)}).']

    reasons = []
    if mode == 'install':
        if found['components'] is None:
            reasons.append('The folder of Moonraker was not found from its running process.')
        for name in klipper['renamed']:
            reasons += [
                f'[{name}] of your configuration replaces a command of version 7, with "rename_existing".',
                'Klipper would not start without this command. Remove this macro or change it, then run this again.',
            ]
        name = found['moonraker'].get('moonraker_version', '')
        version = re.match(r'v(\d+)\.(\d+)', name)
        if version and tuple(map(int, version.groups())) < OLDEST_MOONRAKER:
            reasons.append(
                f'Moonraker {name} is too old: Shake&Tune 8 needs Moonraker 0.9.0 or newer. Update it first.'
            )
        if found['machine'] not in PROGRAMS:
            reasons += [
                f'Shake&Tune 8 has no program for the processor of this machine ({found["machine"]}).',
                'Keep version 7 here: it still gets corrections.',
            ]
        if not found['git']:
            reasons.append('The "git" command is missing.')
        if found['v7_update'] and klipper['target'] is None and klipper['is_link']:
            folder = expand(found['home'], found['v7_update'][0]['options'].get('path', ''))
            reasons += [
                f'An older or incomplete Shake&Tune is in {short(folder)}. Update it to version 7 first:',
                f'    {V7_INSTALL}',
            ]
        if not klipper['is_link']:
            reasons.append(
                f'{short(klipper["link"])} is not a link: this program did not put it there, and does not replace it.'
            )
        if needs_clone(found):
            if found['remote'] is None:
                reasons.append('GitHub cannot be reached. Check the network of the printer, then run this again.')
            elif not found['remote']:
                reasons.append(f'Shake&Tune has no branch "{found["branch"]}".')
            if found['free'] < FREE_SPACE:
                reasons.append(f'Only {found["free"]} MB are free on the disk: {FREE_SPACE} MB are needed.')
    elif mode == 'back' and not (found['v7'] and (found['v7'] / '__init__.py').is_file()):
        reasons += [
            'The folder of version 7 is no longer on this machine. Install version 7 again first:',
            f'    {V7_INSTALL}',
            'Then run this again.',
        ]
    elif mode == 'remove' and klipper['stub'] and klipper['section']:
        reasons += [
            'Your configuration still has the [shaketune] section of version 7, and Klipper does not start',
            'when nothing answers to a section. Remove this section and restart Klipper, then run this again.',
            'Or use --back-to-v7 to get version 7 back.',
        ]
    return reasons


def is_kept(clone):
    """True for a folder that is not a release as it was downloaded: it may hold the work of somebody"""
    return clone is not None and (clone['modified'] or clone['version'] is None)


def needs_clone(found):
    clone = found['clone']
    if clone is None or is_kept(clone) or clone['branch'] != found['branch']:
        return True
    return bool(found['remote']) and found['remote'] != clone['commit']


def plan(found, mode):
    """The steps that bring this machine to what was asked: 'install', 'remove' or 'back' (to version 7)"""
    reasons = find_refusals(found, mode)
    if reasons:
        raise Refusal('\n'.join(reasons))
    if found['journal']:
        return [('undo', found['journal'])]

    home, clone, klipper = found['home'], found['clone_folder'], found['klipper']
    install = mode == 'install'
    steps = [('clone', found['branch'])] if install and needs_clone(found) else []
    component = clone / 'moonraker_component/shaketune'
    if install and found['component_target'] != Path(os.path.realpath(component)):
        steps.append(('link', found['component_link'], component))
    for path, content in found['conf'].items():
        branch = found['branch'] if install and path == found['main_conf'] else None
        new, changes = rewrite_conf(content, home, branch, {'install': 'off', 'back': 'on'}.get(mode))
        if new != content:
            steps.append(('edit', path, new, changes))
    keep_shared = install or found['shared']
    if not keep_shared and found['component_target'] == Path(os.path.realpath(component)):
        steps.append(('link', found['component_link'], None))
    expected = (found['clone'] or {}).get('version') if install else None
    if steps or found['running'] != expected:
        steps.append(('restart', 'moonraker'))

    stub = clone / 'klipper_stub'
    if install and klipper['section'] and not klipper['stub']:
        steps += [('link', klipper['link'], stub), ('restart', 'klipper')]
    elif mode == 'back' and klipper['target'] != Path(os.path.realpath(found['v7'])):
        # Without the section the host loads no module of Shake&Tune, so it has nothing new to read
        steps += [('link', klipper['link'], found['v7'])] + ([('restart', 'klipper')] if klipper['section'] else [])
    elif klipper['stub'] and not klipper['section'] and len(found['instances']) == 1:
        steps.append(('link', klipper['link'], None))
    if not keep_shared and found['clone'] is not None:
        steps.append(('drop', clone))
    return steps


# ---------------------------------------------------------------------------------------------------------------------
# What the user reads
# ---------------------------------------------------------------------------------------------------------------------


def describe_found(found, mode, steps):
    klipper, clone = found['klipper'], found['clone']
    lines = ['Found on this machine:', f'  Printer      {short(found["data"])}']
    lines.append(f'  Moonraker    {found["moonraker"].get("moonraker_version", "?")}')
    if clone:
        state = f'version {clone["version"]}' if clone['version'] else 'not complete'
        lines.append(f'  Shake&Tune   {state}, in {short(found["clone_folder"])} (branch "{clone["branch"]}")')
    if found['journal']:
        lines += ['', f'An earlier run of this program did not finish ({found["journal"].name}).']
        return [*lines, 'What it changed is put back first. Run this again after that.']

    lines.insert(2, f'  Klipper      {short(klipper["path"])}')
    if klipper['target'] and not klipper['stub']:
        lines.append(f'  Shake&Tune   version {found["v7_version"] or "5 to 7"}, in {short(found["v7"].parent)}')
    elif not clone:
        lines.append('  Shake&Tune   not installed')
    moving = mode == 'install' and klipper['section'] and not klipper['stub']
    if moving:
        lines += [
            '',
            'What changes with version 8:',
            '  - Every test is started from a web page, which also shows the results.',
            '  - The console commands of version 7 no longer exist, and no image is made.',
            '  - Your old results stay where they are. Your printer.cfg is not changed,',
            f'    and {short(found["v7"].parent)} is not touched.',
            '  To come back to version 7, at any time:',
            f'      python3 {short(found["clone_folder"] / "install.py")} --back-to-v7',
        ]
    if moving and klipper['callers']:
        lines += ['', 'These parts of your configuration call a command of version 7. With version 8 they will']
        lines += ['fail with "Unknown command" when they run, until you change them:']
        lines += [f'  [{name}]' for name in klipper['callers']]
    if moving and len(found['instances']) > 1:
        lines += ['', 'This machine has several printers. The ones that use the same Klipper folder lose the']
        lines += ['commands of version 7 too, at their next restart.']
    if is_kept(clone) and any(step[0] in ('clone', 'drop') for step in steps):
        lines += ['', f'{short(found["clone_folder"])} is not complete, or was changed by hand: a copy of it is kept.']
    if mode == 'install' and found['remote'] is None and not needs_clone(found):
        lines += ['', 'GitHub cannot be reached: this program cannot tell if a newer version exists.']
    return lines


def describe_step(found, step):
    """The title of a step, then its details"""
    kind, subject = step[0], step[1]
    if kind == 'undo':
        return [f'Put back what the run of {subject.name} changed']
    if kind == 'clone':
        return [f'Download Shake&Tune 8 (branch "{subject}") into {short(found["clone_folder"])}, and check it']
    if kind == 'drop':
        return [f'Delete {short(subject)}']
    if kind == 'restart':
        return [f'Restart {subject.capitalize()}' + (' (its heaters are turned off)' if subject == 'klipper' else '')]
    if kind == 'link' and step[2] is None:
        return [f'Remove the link {short(subject)}']
    if kind == 'link':
        now = f'  (now: {short(os.path.realpath(subject))})' if subject.is_symlink() else ''
        return [f'Link {short(subject)}', f'  to {short(step[2])}{now}']
    details = [line for title, lines in step[3] for line in (title, *(f'    {text}' for text in lines))]
    return [f'Edit {short(subject)}', *(f'  {line}' for line in details)]


def describe_plan(found, steps):
    if not steps:
        return ['', 'Nothing to do: everything is already as asked.']
    lines = ['', 'This will be done:']
    described = [describe_step(found, step) for step in steps]
    if any(step[0] == 'edit' for step in steps):
        described.insert(0, [f'Copy the files that are edited into {short(found["home"] / ".shaketune-install")}'])
    for number, (title, *details) in enumerate(described, 1):
        lines += [f'  {number}. {title}', *(f'     {line}'.rstrip() for line in details)]
    return [*lines, 'If a step fails, everything is put back as it was.']


def describe_end(found, steps, mode):
    if steps[0][0] == 'undo':
        return ['', 'Everything is back as it was before the run that did not finish. Run this again now.']
    if mode != 'install':
        lines = ['', 'Done. Version 7 is back.' if mode == 'back' else 'Done. Shake&Tune 8 is removed.']
        if mode == 'back' and not found['klipper']['section']:
            lines += ['Version 7 needs its [shaketune] section: add it again to your printer.cfg, and restart Klipper.']
        return lines
    lines = ['', 'Done. Shake&Tune 8 is installed.']
    lines += ['Open the address of your printer in a browser, followed by /server/shaketune/']
    lines += ['(the same address as Mainsail or Fluidd). Later versions come with the updates of Moonraker.']
    if found['klipper']['section']:
        lines += ['', 'You can now remove the [shaketune] section from your printer.cfg: version 8 does not use it.']
    return lines


# ---------------------------------------------------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------------------------------------------------


def sync_folder(folder):
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def temporary_name(path):
    return path.with_name(path.name + '.shaketune-new')


def write_file(path, content):
    """Replace a file by a complete new one, so that a power cut leaves the old file or the new one"""
    path = Path(os.path.realpath(path))
    with open(temporary_name(path), 'wb') as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    if path.exists():
        shutil.copymode(path, temporary_name(path))
    os.replace(temporary_name(path), path)
    sync_folder(path.parent)


def set_link(path, target):
    """Point a link to a target with one rename, or remove it when there is no target"""
    if os.path.lexists(path) and not path.is_symlink():
        raise Failure(f'{short(path)} is not a link')
    if os.path.lexists(temporary_name(path)):
        temporary_name(path).unlink()
    if target is None and path.is_symlink():
        path.unlink()
    elif target is not None:
        os.symlink(target, temporary_name(path))
        os.replace(temporary_name(path), path)
    sync_folder(path.parent)


def read_journal(run):
    entries = []
    for line in (run / 'journal').read_bytes().splitlines() if (run / 'journal').exists() else []:
        try:
            entries.append(json.loads(line))
        except ValueError:
            pass  # A line cut by a power cut: its step had not started
    return entries


def write_journal(run, entry):
    """Write in the journal of a run how to undo what comes next, before it is done"""
    with open(run / 'journal', 'ab') as journal:
        # On its own line, also after a line that a power cut left unfinished
        journal.write(b'\n' + json.dumps(entry).encode() + b'\n')
        journal.flush()
        os.fsync(journal.fileno())
    sync_folder(run)


def copy_name(found, run, path):
    return run / f'{list(found["conf"]).index(path)}-{path.name}'


def is_printing(sock):
    status = (try_call(sock, 'printer.objects.query', objects={'print_stats': None}) or {}).get('status', {})
    return status.get('print_stats', {}).get('state') in ('printing', 'paused')


def check_component(found):
    """Moonraker must run the Shake&Tune that its configuration and the folder of version 8 describe, or none"""
    conf = read_conf(found['main_conf'].read_bytes(), found['home'])
    in_conf = any(section['name'] == 'shaketune' for section in conf['v8'])
    expected = check_clone(found['clone_folder'], PROGRAMS[found['machine']]) if in_conf else None
    running = component_version(found['sock'])
    log = short(found['data'] / 'logs/moonraker.log')
    if running != expected:
        raise Failure(f'Moonraker runs Shake&Tune {running}, and {expected} was expected. Its log is {log}')
    if expected and not page_answers(found['sock']):
        raise Failure(f'Moonraker loaded Shake&Tune, but its page does not answer. Its log is {log}')


def restart(found, service):
    """Restart a service through Moonraker, and wait until it works with what is on the disk"""
    sock = found['sock']
    if is_printing(sock):
        raise Failure(
            f'A print started, so {service.capitalize()} is not restarted. Restart it when the print is finished'
        )
    if service == 'klipper':
        call(sock, 'machine.services.restart', timeout=KLIPPER_TIMEOUT, service=found['units']['klipper'])
    else:
        before = server_process(sock)[0]
        # Moonraker can stop before it answers
        try_call(sock, 'machine.services.restart', service=found['units']['moonraker'])
        deadline = time.monotonic() + MOONRAKER_TIMEOUT
        while server_process(sock)[0] in (before, None) or try_call(sock, 'server.info') is None:
            if time.monotonic() > deadline:
                raise Failure(
                    f'Moonraker did not start again. Its log is {short(found["data"] / "logs/moonraker.log")}'
                )
            time.sleep(0.5)
    deadline = time.monotonic() + KLIPPER_TIMEOUT
    while True:
        info = try_call(sock, 'printer.info') or {}
        if info.get('state') == 'ready':
            break
        if info.get('state') in ('error', 'shutdown') or time.monotonic() > deadline:
            reason = (info.get('state_message') or 'no answer').strip().splitlines()[0]
            raise Failure(f'Klipper is not ready after the restart of {service.capitalize()} ({reason})')
        time.sleep(0.5)
    if service == 'moonraker':
        check_component(found)


def do_clone(found, run, branch):
    new, clone = found['home'] / 'shaketune.new', found['clone_folder']
    write_journal(run, {'undo': ['delete', str(new)]})
    if os.path.lexists(new):
        shutil.rmtree(new)
    if (
        git('clone', '--branch', branch, '--single-branch', ORIGIN, str(new), timeout=CLONE_TIMEOUT, quiet=False)
        is None
    ):
        raise Failure('The download failed')
    check_clone(new, PROGRAMS[found['machine']])
    # The files must be on the disk before anything points to them
    os.sync()
    if os.path.lexists(clone):
        do_drop(found, run, clone)
    write_journal(run, {'undo': ['move', str(clone), str(run / 'shaketune.failed')]})
    os.rename(new, clone)


def do_drop(found, run, folder):
    write_journal(run, {'undo': ['move', str(run / 'shaketune.old'), str(folder)]})
    os.rename(folder, run / 'shaketune.old')


def do_link(found, run, path, target):
    if os.path.lexists(path) and not path.is_symlink():
        raise Failure(f'{short(path)} is not a link')
    write_journal(run, {'undo': ['link', str(path), os.readlink(path) if path.is_symlink() else None]})
    # A relative link, as the one of version 7: it stays right when the home folder moves
    set_link(path, target and os.path.relpath(target, path.parent))


def do_edit(found, run, path, content, changes):
    if path.read_bytes() != found['conf'][path]:
        raise Failure(f'{short(path)} was changed by somebody else in the meantime')
    write_journal(run, {'undo': ['restore', str(path), str(copy_name(found, run, path)), sha256(content)]})
    write_file(path, content)


def do_restart(found, run, service):
    write_journal(run, {'undo': ['restart', service]})
    restart(found, service)


def do_undo(found, run, earlier_run):
    undo(found, earlier_run)


ACTIONS = {'clone': do_clone, 'drop': do_drop, 'link': do_link, 'edit': do_edit, 'restart': do_restart, 'undo': do_undo}


def undo(found, run):
    """Put back what a run changed, from its journal. Doing it twice changes nothing more"""
    entries = [entry['undo'] for entry in read_journal(run) if 'undo' in entry]
    for kind, *details in reversed(entries):
        if kind == 'delete' and os.path.lexists(details[0]):
            shutil.rmtree(details[0])
        elif kind == 'move' and os.path.lexists(details[0]) and not os.path.lexists(details[1]):
            os.rename(details[0], details[1])
        elif kind == 'link':
            set_link(Path(details[0]), details[1])
        elif kind == 'restore':
            path, copy, written = Path(details[0]), Path(details[1]), details[2]
            if os.path.lexists(temporary_name(path)):
                temporary_name(path).unlink()
            now = path.read_bytes() if path.is_file() else None
            if now is not None and sha256(now) == written:
                write_file(path, copy.read_bytes())
            elif now != copy.read_bytes():
                say(f'{short(path)} was changed by somebody else: it is left as it is. Its copy is {short(copy)}')
    os.sync()
    for service in ('klipper', 'moonraker'):
        if ['restart', service] in entries:
            say(f'Restarting {service.capitalize()}...')
            restart(found, service)
    shutil.rmtree(run / 'shaketune.failed', ignore_errors=True)
    write_journal(run, {'done': 'undone'})


def put_back(found, run):
    say('Putting everything back as it was...')
    try:
        undo(found, run)
    except Exception as error:
        say(f'Not everything could be put back: {error}')
        return False
    say('Everything is back as it was before.')
    return True


def new_run_folder(home):
    name = time.strftime('%Y-%m-%d_%H-%M-%S')
    (home / '.shaketune-install').mkdir(exist_ok=True)
    for suffix in ['', *(f'-{number}' for number in range(2, 100))]:
        try:
            (home / '.shaketune-install' / (name + suffix)).mkdir()
            return home / '.shaketune-install' / (name + suffix)
        except FileExistsError:
            pass
    raise Failure('Too many runs in the same second')


def interrupt(signal_number, frame):
    raise KeyboardInterrupt


def apply(found, steps, mode):
    """Run the steps. Returns True when all of them worked; otherwise everything is put back"""
    global log_file
    try:
        run = new_run_folder(found['home'])
        log_file = open(run / 'log.txt', 'a')
        journal = open(run / 'journal', 'ab')
        fcntl.flock(journal, fcntl.LOCK_EX)
        for step in steps:
            if step[0] == 'edit':
                write_file(copy_name(found, run, step[1]), found['conf'][step[1]])
    except (Failure, OSError) as error:
        say(f'\n{short(found["home"] / ".shaketune-install")} cannot be written ({error}).\n\nNothing was changed.')
        return False
    # A closed session must not stop the work in the middle; a stop that is asked for undoes it
    handlers = {number: signal.getsignal(number) for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        say()
        for step in steps:
            say(f'{describe_step(found, step)[0]}...')
            ACTIONS[step[0]](found, run, *step[1:])
        if steps[0][0] != 'undo':
            check_nothing_left(found, mode)
        os.sync()
        write_journal(run, {'done': 'applied'})
    except (Exception, KeyboardInterrupt) as error:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        known = isinstance(error, (Failure, NoAnswer, OSError))
        say(
            '\nIt was stopped.'
            if isinstance(error, KeyboardInterrupt)
            else f'\nThis did not work: {error if known else repr(error)}'
        )
        if steps[0][0] == 'undo' or not put_back(found, run):
            say('Run this program again: it finishes putting things back before anything else.')
        say(f'The details are in {short(run / "log.txt")}')
        return False
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)
        log_file.close()
        log_file = None
        journal.close()
    if is_kept(found['clone']) and (run / 'shaketune.old').exists():
        say(f'The folder that was in {short(found["clone_folder"])} is now {short(run / "shaketune.old")}')
    else:
        shutil.rmtree(run / 'shaketune.old', ignore_errors=True)
    return True


def check_nothing_left(found, mode):
    """After the steps, the machine must be what was asked: a new plan has nothing to do"""
    try:
        after = detect(found['home'], found['data'], found['branch'])
        # The journal of this run is still open
        left = plan({**after, 'busy': False, 'journal': None}, mode)
    except Refusal:
        return  # For example a print that has just started: nothing can be checked, and nothing is wrong
    if left:
        raise Failure(
            f'The machine is not as expected after the changes (left to do: {", ".join(step[0] for step in left)})'
        )


# ---------------------------------------------------------------------------------------------------------------------


def ask(question):
    """The answer typed on the terminal, which is not the standard input when this program comes through a pipe"""
    try:
        with open('/dev/tty', 'r+') as terminal:
            terminal.write(question)
            terminal.flush()
            return terminal.readline().strip().lower() in ('y', 'yes')
    except OSError:
        say('\nThere is no terminal to ask the question. Use --yes to apply without it.')
        return False


def main(arguments=None):
    parser = argparse.ArgumentParser(description='Install Shake&Tune 8, update it, remove it, or bring version 7 back.')
    parser.add_argument('printer', nargs='?', help='data folder of the printer, when the machine has several')
    parser.add_argument('--dry-run', action='store_true', help='show what would be done, and stop')
    parser.add_argument('--yes', action='store_true', help='apply without asking')
    parser.add_argument('--beta', action='store_const', const='beta', dest='branch', help='follow the versions in test')
    parser.add_argument('--branch', help='follow another branch of Shake&Tune')
    parser.add_argument('--remove', action='store_const', const='remove', dest='mode', help='remove Shake&Tune 8')
    parser.add_argument('--back-to-v7', action='store_const', const='back', dest='mode', help='bring version 7 back')
    args = parser.parse_args(arguments)
    if args.branch and not re.fullmatch(r'[\w./-]+', args.branch):
        parser.error('this is not the name of a branch')
    mode = args.mode or 'install'

    say('Shake&Tune installer. Looking at this machine...\n')
    try:
        found = detect(Path.home(), args.printer, args.branch)
        steps = plan(found, mode)
    except (Refusal, NoAnswer, OSError) as refusal:
        say(f'{refusal}\n\nNothing was changed.')
        return 1
    say('\n'.join(describe_found(found, mode, steps) + describe_plan(found, steps)))
    if args.dry_run or not steps:
        return 0
    if not (args.yes or ask('\nApply? [y/N] ')):
        say('\nNothing was changed.')
        return 1
    try:
        if plan(detect(Path.home(), args.printer, args.branch), mode) != steps:
            raise Refusal('Something changed on this machine while this program was waiting.')
    except (Refusal, NoAnswer, OSError) as refusal:
        say(f'\n{refusal}\n\nNothing was changed. Run this again.')
        return 1
    if not apply(found, steps, mode):
        return 1
    say('\n'.join(describe_end(found, steps, mode)))
    return 0


# The last line starts everything: a file that was cut during its download does nothing
if __name__ == '__main__':
    sys.exit(main())
