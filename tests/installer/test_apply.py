"""The installer applied to a complete printer in a temporary home: every way forward and back, a failure and a kill
at each step. "As before" always means that every file, folder and link of the home is compared."""

import json
import os
import signal
import subprocess
import sys
import time

import pytest
from conftest import REPOSITORY, git, release, write

import install

STUB = 'shaketune/klipper_stub'
V7 = 'klippain_shaketune/shaketune'
# The steps of an installation on a printer that has version 7, and what they write in the journal
STEPS = ['clone', 'link', 'edit', 'restart', 'link', 'restart']
JOURNAL = ['new clone', 'clone in place', 'component', 'moonraker.conf', 'moonraker', 'module', 'klipper']
# Started as a program: the installer, which kills itself after a given number of journal lines or of restarts
KILLED = """
import os, signal, sys
sys.path.insert(0, sys.argv[1])
import install

name, left = sys.argv[2], [int(sys.argv[3])]
original = getattr(install, name)

def count(*arguments, **options):
    result = original(*arguments, **options)
    left[0] -= 1
    if left[0] < 0:
        os.kill(os.getpid(), signal.SIGKILL)
    return result

setattr(install, name, count)
sys.exit(install.main(sys.argv[4:]))
"""


def loaded(machine):
    """What runs in the stand-in: the module that the host loaded, and the version of the component of Moonraker"""
    module = json.loads((machine.home / '.stand-in/klipper.json').read_text())['module']
    version = (install.try_call(machine.sock, 'server.shaketune.propose') or {}).get('version')
    return module and os.path.relpath(module, machine.home), version


def untouched(state):
    return {
        name: what
        for name, what in state.items()
        if name.startswith(('klippain_shaketune', 'printer_data/config/printer'))
    }


def fail(monkeypatch, number, when, error=None):
    """Make the step of this number fail, before it starts or after it is done"""
    calls = []
    for kind, action in list(install.ACTIONS.items()):

        def act(*arguments, action=action):
            calls.append(action)
            mine = len(calls) - 1 == number
            if mine and when == 'before':
                raise error or install.Failure('as the test asked')
            action(*arguments)
            if mine and when == 'after':
                raise error or install.Failure('as the test asked')

        monkeypatch.setitem(install.ACTIONS, kind, act)


def run_killed(machine, name, count, *arguments):
    command = [sys.executable, '-c', KILLED, REPOSITORY, name, str(count), '--yes', *arguments]
    return subprocess.run(command, cwd=machine.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)


@pytest.mark.parametrize('host', ['klipper', 'kalico'])
def test_to_version_8_and_back_to_version_7(make_machine, check_screen, host):
    machine = make_machine(v7='plugins', kalico=True) if host == 'kalico' else make_machine()
    before = machine.snapshot()

    code, text = machine.install('--yes')

    assert code == 0
    assert loaded(machine) == (STUB, '8.0.0')
    # Moonraker is restarted first: the host is not touched when the component does not load
    assert [event.split(':')[0] for event in machine.events()[2:]] == ['moonraker started', 'klipper started']
    # The folder of version 7 and printer.cfg are not touched
    assert untouched(machine.snapshot()) == untouched(before)
    assert git(machine.home / 'shaketune', 'branch', '--all').split() == ['*', 'stable', 'remotes/origin/stable']
    assert git(machine.home / 'shaketune', 'config', 'remote.origin.url') == install.ORIGIN
    assert not (machine.home / 'shaketune.new').exists() and not machine.open_journals()
    check_screen(f'applied_{host}', text)

    assert machine.install('--yes') == machine.install('--dry-run')
    code, text = machine.install()
    assert code == 0 and 'Nothing to do' in text

    code, text = machine.install('--back-to-v7', '--yes')

    assert code == 0 and 'Done. Version 7 is back.' in text
    assert loaded(machine) == (V7, None)
    assert machine.snapshot() == before


def test_new_user_then_remove(make_machine):
    machine = make_machine(v7=None)
    before = machine.snapshot()

    assert machine.install('--yes')[0] == 0
    assert loaded(machine) == (None, '8.0.0')
    assert 'klipper started' not in ''.join(machine.events()[2:])

    code, text = machine.install('--remove', '--yes')

    assert code == 0 and 'Done. Shake&Tune 8 is removed.' in text
    assert machine.snapshot() == before and loaded(machine) == (None, None)


def test_the_section_removed_from_printer_cfg_then_remove(machine):
    assert machine.install('--yes')[0] == 0
    write(machine.printer_cfg, machine.printer_cfg.read_text().replace('[shaketune]\nresult_folder: ~/results\n', ''))

    assert machine.install('--yes')[0] == 0
    assert not os.path.lexists(machine.klippy / 'extras/shaketune')
    assert machine.install('--remove', '--yes')[0] == 0
    assert not (machine.home / 'shaketune').exists() and not os.path.lexists(machine.components / 'shaketune')
    # The update section of version 7 stays turned off: version 7 was not asked back
    assert install.read_conf(machine.conf.read_bytes(), machine.home)['v7'] == []


def test_without_a_terminal_and_without_yes_nothing_is_changed(machine):
    before = machine.snapshot()

    result = machine.install_as_program()

    assert result.returncode == 1 and machine.snapshot() == before
    assert result.stdout.endswith(
        'There is no terminal to ask the question. Use --yes to apply without it.\n\nNothing was changed.\n'
    )


def test_as_a_program_read_from_a_pipe(machine):
    """The line that users paste gives the file to Python on its standard input"""
    script = (REPOSITORY / 'install.py').read_bytes()

    result = subprocess.run([sys.executable, '-', '--yes'], input=script, cwd=machine.root, start_new_session=True)

    assert result.returncode == 0
    assert loaded(machine) == (STUB, '8.0.0')
    cut = subprocess.run(
        [sys.executable, '-', '--yes'], input=script[: len(script) - 30], cwd=machine.root, stderr=subprocess.PIPE
    )
    assert cut.returncode == 0 or b'SyntaxError' in cut.stderr


@pytest.mark.parametrize('when', ['before', 'after'])
@pytest.mark.parametrize('number', range(len(STEPS)), ids=STEPS)
def test_a_failure_at_each_step_leaves_the_printer_as_before(machine, monkeypatch, number, when):
    before = machine.snapshot()
    fail(monkeypatch, number, when)

    code, text = machine.install('--yes')

    assert code == 1 and 'This did not work: as the test asked' in text
    assert 'Everything is back as it was before.' in text
    assert machine.snapshot() == before
    assert loaded(machine) == (V7, None) and not machine.open_journals()


@pytest.mark.parametrize(
    'number', range(6), ids=['edit', 'link', 'restart moonraker', 'link', 'restart klipper', 'drop']
)
def test_a_failure_at_each_step_of_the_return_to_version_7_leaves_version_8(machine, monkeypatch, number):
    assert machine.install('--yes')[0] == 0
    before = machine.snapshot()
    fail(monkeypatch, number, 'after')

    assert machine.install('--back-to-v7', '--yes')[0] == 1
    assert machine.snapshot() == before
    assert loaded(machine) == (STUB, '8.0.0') and not machine.open_journals()


def test_an_error_that_nobody_expected_is_undone_too(machine, monkeypatch):
    before = machine.snapshot()
    fail(monkeypatch, 4, 'after', KeyError('surprise'))

    code, text = machine.install('--yes')

    assert code == 1 and "This did not work: KeyError('surprise')" in text
    assert machine.snapshot() == before


def test_the_check_at_the_end_undoes_everything_when_something_is_left(machine, monkeypatch):
    before = machine.snapshot()
    monkeypatch.setattr(
        install, 'check_nothing_left', lambda *arguments: install.ACTIONS['link'](None, None, None, None)
    )

    assert machine.install('--yes')[0] == 1
    assert machine.snapshot() == before and loaded(machine) == (V7, None)


@pytest.mark.parametrize('count', range(len(JOURNAL)), ids=JOURNAL)
def test_killed_after_each_line_of_the_journal_then_repaired_by_the_next_run(machine, count):
    before = machine.snapshot()

    assert run_killed(machine, 'write_journal', count).returncode == -signal.SIGKILL
    assert len(machine.open_journals()) == 1

    machine.wait_for_moonraker()
    repair = machine.install_as_program('--yes')

    assert repair.returncode == 0, repair.stdout
    assert 'An earlier run of this program did not finish' in repair.stdout
    assert 'Everything is back as it was before the run that did not finish. Run this again now.' in repair.stdout
    assert machine.snapshot() == before
    assert loaded(machine) == (V7, None) and not machine.open_journals()
    assert machine.install_as_program('--yes').returncode == 0 and loaded(machine) == (STUB, '8.0.0')


def test_killed_after_the_last_step_there_is_nothing_to_repair(machine):
    assert run_killed(machine, 'write_journal', len(JOURNAL)).returncode == -signal.SIGKILL

    assert not machine.open_journals() and loaded(machine) == (STUB, '8.0.0')
    assert 'Nothing to do' in machine.install_as_program('--yes').stdout


def test_killed_again_during_the_repair(machine):
    before = machine.snapshot()
    assert run_killed(machine, 'write_journal', len(JOURNAL) - 1).returncode == -signal.SIGKILL
    machine.wait_for_moonraker()

    # The second run dies after it restarted Moonraker, with Klipper still to restart
    assert run_killed(machine, 'restart', 0).returncode == -signal.SIGKILL
    assert len(machine.open_journals()) == 1
    machine.wait_for_moonraker()

    assert machine.install_as_program('--yes').returncode == 0
    assert machine.snapshot() == before and loaded(machine) == (V7, None)


def test_a_journal_line_cut_by_a_power_cut_is_ignored(machine):
    assert run_killed(machine, 'write_journal', 2).returncode == -signal.SIGKILL
    before_repair = machine.open_journals()[0] / 'journal'
    with open(before_repair, 'ab') as journal:
        journal.write(b'{"undo": ["link", "/somewhere')

    assert machine.install_as_program('--yes').returncode == 0 and not machine.open_journals()


def test_started_a_second_time_while_it_runs_it_changes_nothing(machine):
    machine.world(klipper_start_time=3)
    first = subprocess.Popen(
        [sys.executable, REPOSITORY / 'install.py', '--yes'], stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    while 'klipper started: ready ' + str(machine.home / STUB) not in machine.events():
        time.sleep(0.05)
    before = machine.snapshot()

    second = machine.install_as_program('--yes')

    assert second.returncode == 1 and 'already running on this machine' in second.stdout
    assert machine.snapshot() == before
    assert first.wait(timeout=120) == 0 and loaded(machine) == (STUB, '8.0.0')


@pytest.mark.parametrize('stop', [signal.SIGINT, signal.SIGTERM])
def test_stopped_by_the_user_everything_is_put_back(machine, stop):
    before = machine.snapshot()
    machine.world(klipper_start_time=3)
    process = subprocess.Popen(
        [sys.executable, REPOSITORY / 'install.py', '--yes'], stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    while 'klipper started: ready ' + str(machine.home / STUB) not in machine.events():
        time.sleep(0.05)
    process.send_signal(stop)
    # A second one during the return changes nothing
    time.sleep(0.5)
    process.send_signal(stop)
    output = process.communicate(timeout=60)[0]

    assert process.returncode == 1 and 'It was stopped.' in output and 'Everything is back as it was before.' in output
    assert machine.snapshot() == before and loaded(machine) == (V7, None)


def test_a_closed_session_does_not_stop_the_work(machine):
    machine.world(klipper_start_time=2)
    reader, writer = os.pipe()
    process = subprocess.Popen(
        [sys.executable, REPOSITORY / 'install.py', '--yes'], stdout=writer, start_new_session=True
    )
    os.close(writer)
    while 'klipper started: ready ' + str(machine.home / STUB) not in machine.events():
        time.sleep(0.05)
    # The terminal goes away: nobody reads what the program says any more
    os.close(reader)
    process.send_signal(signal.SIGHUP)

    assert process.wait(timeout=60) == 0
    assert loaded(machine) == (STUB, '8.0.0')
    log = next((machine.home / '.shaketune-install').glob('*/log.txt')).read_text()
    assert 'Restart Klipper (its heaters are turned off)...' in log


def test_a_host_that_takes_time_to_start_is_waited_for(machine):
    machine.world(klipper_start_time=2)

    assert machine.install('--yes')[0] == 0


def test_a_host_that_does_not_start_with_the_new_module_gets_the_old_one_back(machine, monkeypatch):
    before = machine.snapshot()
    restart = install.restart

    def restart_with_an_error_once(found, service):
        machine.world(klipper_error='Internal error' if service == 'klipper' and loaded(machine)[0] == V7 else '')
        restart(found, service)

    monkeypatch.setattr(install, 'restart', restart_with_an_error_once)
    code, text = machine.install('--yes')

    assert code == 1 and 'Klipper is not ready after the restart of Klipper (Internal error)' in text
    assert machine.snapshot() == before and loaded(machine) == (V7, None)


def test_a_host_that_stays_broken_keeps_the_journal_open_until_it_works(machine):
    before = machine.snapshot()
    machine.world(klipper_error='mcu: lost communication')

    code, text = machine.install('--yes')

    assert code == 1 and 'Not everything could be put back: Klipper is not ready' in text
    assert 'Run this program again: it finishes putting things back before anything else.' in text
    # The files are back already; only the restart could not be checked
    assert machine.snapshot() == before and len(machine.open_journals()) == 1

    machine.world(klipper_error='')
    assert machine.install('--yes')[0] == 0 and loaded(machine) == (V7, None)
    assert not machine.open_journals() and machine.snapshot() == before


def test_a_component_that_moonraker_does_not_load_never_touches_the_host(machine):
    git(machine.origin, 'mv', 'moonraker_component/shaketune/__init__.py', 'moonraker_component/shaketune/other.py')
    git(machine.origin, 'commit', '--quiet', '--message', 'A component that cannot be loaded')
    before = machine.snapshot()

    code, text = machine.install('--yes')

    assert code == 1 and 'Moonraker runs Shake&Tune None, and 8.0.0 was expected.' in text
    assert machine.snapshot() == before and loaded(machine) == (V7, None)
    assert [event for event in machine.events() if event.startswith('klipper started')] == [
        f'klipper started: ready {machine.home / V7}'
    ]


@pytest.mark.parametrize('broken', ['a built file changed', 'no manifest', 'a program that does not run'])
def test_a_download_that_is_not_what_was_released_changes_nothing(machine, broken):
    if broken == 'a built file changed':
        write(machine.origin / 'dist/bin/aarch64/shaketune', 'something else', 0o755)
    elif broken == 'no manifest':
        (machine.origin / 'dist/manifest.json').unlink()
    else:
        for processor in ('aarch64', 'armv7', 'x86_64'):
            write(machine.origin / 'dist/bin' / processor / 'shaketune', '#!/bin/sh\nexit 1\n', 0o755)
        import dist

        dist.write_manifest(machine.origin / 'dist', '8.0.0', {})
    git(machine.origin, 'add', '--all')
    git(machine.origin, 'commit', '--quiet', '--message', 'Broken')
    before, events = machine.snapshot(), machine.events()

    code, text = machine.install('--yes')

    assert code == 1 and '~/shaketune.new is not complete, or its program does not run on this machine' in text
    assert machine.snapshot() == before and machine.events() == events


def test_a_print_that_starts_during_the_run_stops_it_before_the_restart(machine, monkeypatch):
    before = machine.snapshot()
    edit = install.ACTIONS['edit']
    monkeypatch.setitem(install.ACTIONS, 'edit', lambda *arguments: (edit(*arguments), machine.world(print='printing')))

    code, text = machine.install('--yes')

    assert code == 1 and 'A print started, so Moonraker is not restarted' in text
    assert machine.snapshot() == before and machine.events()[2:] == []


def test_a_file_that_somebody_changed_during_the_run_is_not_overwritten(machine, monkeypatch):
    fail(monkeypatch, 3, 'before')
    edit = install.ACTIONS['edit']

    def edit_then_somebody_else_too(*arguments):
        edit(*arguments)
        write(machine.conf, machine.conf.read_text() + '# my note\n')

    monkeypatch.setitem(install.ACTIONS, 'edit', edit_then_somebody_else_too)
    code, text = machine.install('--yes')

    assert (
        code == 1 and '~/printer_data/config/moonraker.conf was changed by somebody else: it is left as it is.' in text
    )
    assert machine.conf.read_text().endswith('[shaketune]\n# my note\n')
    assert 'Its copy is ~/.shaketune-install/<date>/0-moonraker.conf' in text


def test_a_file_that_changed_between_the_question_and_the_changes_stops_the_run(machine, monkeypatch):
    detect = install.detect
    calls = []

    def detect_then_change(*arguments):
        calls.append(1)
        if len(calls) == 2:
            write(machine.conf, machine.conf.read_text() + '\n[power lights]\ntype: gpio\n')
        return detect(*arguments)

    monkeypatch.setattr(install, 'detect', detect_then_change)
    code, text = machine.install('--yes')

    assert code == 1 and 'Something changed on this machine while this program was waiting.' in text
    assert not (machine.home / '.shaketune-install').exists()


def test_an_update_replaces_the_folder_and_a_failure_brings_the_old_one_back(machine, monkeypatch):
    assert machine.install('--yes')[0] == 0
    release(machine.origin, '8.0.1')
    before = machine.snapshot()

    with monkeypatch.context() as context:
        fail(context, 1, 'after')
        assert machine.install('--yes')[0] == 1
    assert machine.snapshot() == before and loaded(machine) == (STUB, '8.0.0')

    assert machine.install('--yes')[0] == 0
    assert loaded(machine) == (STUB, '8.0.1')
    assert not list((machine.home / '.shaketune-install').glob('*/shaketune.*'))


def test_to_the_beta_branch_and_back_to_stable(machine):
    assert machine.install('--yes')[0] == 0

    assert machine.install('--beta', '--yes')[0] == 0
    assert loaded(machine) == (STUB, '8.1.0-beta1')
    assert b'primary_branch: beta' in machine.conf.read_bytes()
    # Without an option, the branch that is followed stays
    assert 'Nothing to do' in machine.install('--yes')[1]
    assert machine.install('--branch', 'stable', '--yes')[0] == 0 and loaded(machine) == (STUB, '8.0.0')


def test_a_folder_of_version_8_changed_by_hand_is_replaced_and_kept(machine):
    assert machine.install('--yes')[0] == 0
    write(machine.home / 'shaketune/klipper_stub/shaketune.py', '# my change\n')

    code, text = machine.install('--yes')

    assert code == 0 and '~/shaketune is not complete, or was changed by hand: a copy of it is kept.' in text
    kept = list((machine.home / '.shaketune-install').glob('*/shaketune.old/klipper_stub/shaketune.py'))
    assert [path.read_text() for path in kept] == ['# my change\n']
    assert git(machine.home / 'shaketune', 'status', '--porcelain') == ''


def test_nothing_outside_of_the_home_is_written(machine):
    def state(folder):
        return {path: path.lstat().st_mtime_ns for path in folder.rglob('*')}

    outside = state(machine.origin), sorted(machine.root.iterdir())

    assert machine.install('--yes')[0] == 0
    assert machine.install('--back-to-v7', '--yes')[0] == 0
    assert (state(machine.origin), sorted(machine.root.iterdir())) == outside
