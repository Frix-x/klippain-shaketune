"""What the installer finds, shows and plans, on each kind of home. Nothing is applied here: every test also checks
that the home is the same after it."""

import json
import os
import platform
import shutil

import pytest
from conftest import V7_UPDATE, git, release, write

import install


@pytest.fixture
def show(check_screen):
    """Compare the screen of the installer, and its exit code, for a printer that it must leave as it is"""

    def check(machine, name, *arguments, code=0):
        before = machine.snapshot(), sorted((machine.home / '.shaketune-install').glob('*'))
        result = machine.install('--dry-run', *arguments)
        check_screen(name, result[1])
        assert result[0] == code
        assert (machine.snapshot(), sorted((machine.home / '.shaketune-install').glob('*'))) == before

    return check


def plan_of(machine, mode='install'):
    return [step[0] for step in install.plan(install.detect(machine.home), mode)]


def test_version_7_on_klipper(machine, show):
    show(machine, 'v7')


def test_version_7_on_kalico_with_its_link_in_plugins(make_machine, show):
    machine = make_machine(v7='plugins', kalico=True)

    show(machine, 'v7_kalico_plugins')
    assert ('link', machine.klippy / 'plugins/shaketune', machine.home / 'shaketune/klipper_stub') in install.plan(
        install.detect(machine.home), 'install'
    )


def test_version_7_on_kalico_with_its_link_in_extras_keeps_one_link(make_machine):
    machine = make_machine(kalico=True)

    links = [step[1] for step in install.plan(install.detect(machine.home), 'install') if step[0] == 'link']
    assert machine.klippy / 'extras/shaketune' in links and machine.klippy / 'plugins/shaketune' not in links


def test_a_folder_of_version_7_on_develop_modified_and_pinned_changes_nothing_to_the_plan(machine):
    expected = plan_of(machine)
    git(machine.home / 'klippain_shaketune', 'checkout', '--quiet', '-b', 'develop')
    write(machine.home / 'klippain_shaketune/shaketune/__init__.py', '# changed by hand\n')
    write(machine.conf, machine.conf.read_text() + 'pinned_commit: 0123456789\n')
    machine.install('--dry-run')

    assert plan_of(machine) == expected == ['clone', 'link', 'edit', 'restart', 'link', 'restart']


def test_new_user(make_machine, show):
    show(make_machine(v7=None), 'new_user')


def test_version_7_without_its_section_keeps_its_link(make_machine, show):
    machine = make_machine(section=False)

    show(machine, 'v7_without_section')
    assert plan_of(machine) == ['clone', 'link', 'edit', 'restart']


def test_beta_and_another_branch(machine, show):
    git(machine.origin, 'branch', 'try/x')

    show(machine, 'v7_beta', '--beta')
    assert install.plan(install.detect(machine.home, branch='try/x'), 'install')[0] == ('clone', 'try/x')


def test_a_branch_that_does_not_exist(machine, show):
    show(machine, 'no_branch', '--branch', 'nothing', code=1)


def test_without_network(machine, show):
    shutil.rmtree(machine.origin)

    show(machine, 'no_network', code=1)


def test_several_printers(make_machine, show):
    machine = make_machine(printers=2)

    show(machine, 'several_printers', code=1)
    show(machine, 'several_printers_one_chosen', str(machine.data))


def test_a_file_included_by_moonraker_conf_with_windows_line_endings(make_machine, show):
    machine = make_machine()
    write(machine.conf, machine.conf.read_text().replace(V7_UPDATE, '\n[include updates/*.conf]\n'))
    (machine.data / 'config/updates').mkdir()
    (machine.data / 'config/updates/shaketune.conf').write_bytes(V7_UPDATE.replace('\n', '\r\n').encode())
    machine.stop()
    machine.start()

    show(machine, 'included_file')


def test_moonraker_conf_that_is_a_link(make_machine):
    machine = make_machine()
    real = machine.home / 'my_config/moonraker.conf'
    real.parent.mkdir()
    machine.conf.rename(real)
    machine.conf.symlink_to(real)

    assert machine.install('--yes')[0] == 0
    assert machine.conf.is_symlink() and b'[update_manager shaketune]' in real.read_bytes()


def test_a_macro_that_replaces_a_command_of_version_7(machine, show):
    macro = '\n[gcode_macro AXES_SHAPER_CALIBRATION]\nrename_existing: _AXES_SHAPER\ngcode:\n    _AXES_SHAPER\n'
    write(machine.printer_cfg, machine.printer_cfg.read_text() + macro)

    show(machine, 'renamed_command', code=1)


def test_older_than_version_5(make_machine, show):
    machine = make_machine(v7=None)
    write(machine.conf, machine.conf.read_text() + V7_UPDATE)
    (machine.home / 'klippain_shaketune').mkdir()

    show(machine, 'older_than_5', code=1)


def test_a_module_of_version_7_that_is_a_real_folder(machine, show):
    link = machine.klippy / 'extras/shaketune'
    link.unlink()
    shutil.copytree(machine.home / 'klippain_shaketune/shaketune', link)

    show(machine, 'module_not_a_link', code=1)


@pytest.mark.parametrize('state', ['printing', 'paused'])
def test_during_a_print(machine, show, state):
    machine.world(print=state)

    show(machine, 'printing', code=1)
    show(machine, 'printing', '--back-to-v7', code=1)


def test_klipper_with_an_error(make_machine, show):
    machine = make_machine()
    machine.world(klipper_error='mcu: Unable to connect')
    install.call(machine.sock, 'machine.services.restart', service='klipper')

    show(machine, 'klipper_error', code=1)


def test_a_host_that_does_not_give_its_configuration(machine, show):
    machine.world(configuration=False)

    show(machine, 'no_configuration', code=1)
    show(machine, 'no_configuration', '--remove', code=1)


def test_moonraker_started_with_its_configuration_file_elsewhere(make_machine):
    machine = make_machine(start=False)
    conf = machine.home / 'klipper_config/moonraker.conf'
    conf.parent.mkdir()
    machine.conf.rename(conf)
    machine.start('-c', '~/klipper_config/moonraker.conf')

    found = install.detect(machine.home)

    assert found['main_conf'] == conf and list(found['conf']) == [conf]
    assert found['components'] == machine.components


def test_moonraker_stopped(machine, show):
    machine.stop()

    show(machine, 'no_moonraker', code=1)


def test_old_moonraker(machine, show):
    machine.world(moonraker_version='v0.8.0-368-g1234567')

    show(machine, 'old_moonraker', code=1)


def test_moonraker_with_a_version_that_cannot_be_read_is_accepted(machine):
    machine.world(moonraker_version='?')

    assert machine.install('--dry-run')[0] == 0


def test_a_system_where_moonraker_cannot_restart_the_services(machine, show):
    machine.world(services=False)

    show(machine, 'no_services', code=1)


def test_a_processor_without_a_program(machine, show, monkeypatch):
    monkeypatch.setattr(platform, 'machine', lambda: 'mips')

    show(machine, 'no_program', code=1)


def test_a_full_disk(machine, show, monkeypatch):
    monkeypatch.setattr(shutil, 'disk_usage', lambda path: shutil._ntuple_diskusage(10**10, 10**10, 10**7))

    show(machine, 'disk_full', code=1)


def test_as_root(machine, show, monkeypatch):
    monkeypatch.setattr(os, 'geteuid', lambda: 0)

    show(machine, 'root', code=1)


def test_as_another_user_than_the_one_of_moonraker(machine, show, monkeypatch):
    monkeypatch.setattr(os, 'geteuid', lambda: os.getuid() + 1)

    show(machine, 'other_user', code=1)


def test_version_8_installed(machine, show):
    assert machine.install('--yes')[0] == 0

    show(machine, 'v8_nothing_to_do')
    show(machine, 'v8_back_to_v7', '--back-to-v7')
    show(machine, 'v8_remove_with_the_section', '--remove', code=1)
    show(machine, 'v8_to_beta', '--beta')


def test_version_8_installed_and_the_section_removed_from_printer_cfg(machine, show):
    assert machine.install('--yes')[0] == 0
    write(machine.printer_cfg, machine.printer_cfg.read_text().replace('[shaketune]\nresult_folder: ~/results\n', ''))

    show(machine, 'v8_section_removed')
    show(machine, 'v8_remove', '--remove')


def test_a_new_release(machine, show):
    assert machine.install('--yes')[0] == 0
    release(machine.origin, '8.0.1')

    show(machine, 'v8_update')


def test_version_8_broken_or_changed_by_hand_is_downloaded_again(machine, show):
    assert machine.install('--yes')[0] == 0
    write(machine.home / 'shaketune/dist/bin/x86_64/shaketune', 'broken', 0o755)
    write(machine.home / 'shaketune/dist/bin/aarch64/shaketune', 'broken', 0o755)
    write(machine.home / 'shaketune/dist/bin/armv7/shaketune', 'broken', 0o755)

    show(machine, 'v8_broken')


def test_moonraker_not_restarted_after_the_files_changed(machine):
    assert machine.install('--yes')[0] == 0
    machine.world(klipper_error='')
    manifest = machine.home / 'shaketune/dist/manifest.json'
    write(manifest, json.dumps({**json.loads(manifest.read_text()), 'version': '8.0.5'}))
    git(machine.home / 'shaketune', 'commit', '--quiet', '--all', '--message', 'as an update of Moonraker')
    git(machine.origin, 'pull', '--quiet', machine.home / 'shaketune', 'stable')

    assert plan_of(machine) == ['restart']


def test_back_to_version_7_after_the_section_and_the_link_were_removed(machine, show):
    assert machine.install('--yes')[0] == 0
    write(machine.printer_cfg, machine.printer_cfg.read_text().replace('[shaketune]\nresult_folder: ~/results\n', ''))
    assert machine.install('--yes')[0] == 0

    show(machine, 'v8_back_to_v7_without_section', '--back-to-v7')
    code, text = machine.install('--back-to-v7', '--yes')

    assert code == 0 and text.endswith('add it again to your printer.cfg, and restart Klipper.\n')
    assert os.readlink(machine.klippy / 'extras/shaketune') == '../../../klippain_shaketune/shaketune'


def test_a_folder_named_as_ours_that_this_program_did_not_make_is_kept(make_machine):
    machine = make_machine(v7=None)
    write(machine.home / 'shaketune/my_work.txt', 'important\n')

    code, text = machine.install('--yes')

    assert code == 0 and '~/shaketune is not complete, or was changed by hand: a copy of it is kept.' in text
    assert 'The folder that was in ~/shaketune is now ~/.shaketune-install/<date>/shaketune.old' in text
    assert list((machine.home / '.shaketune-install').glob('*/shaketune.old/my_work.txt'))


def test_back_to_version_7_when_its_folder_is_gone(machine, show):
    assert machine.install('--yes')[0] == 0
    shutil.rmtree(machine.home / 'klippain_shaketune')

    show(machine, 'v8_back_without_v7_folder', '--back-to-v7', code=1)


def test_remove_keeps_what_another_printer_uses(make_machine):
    machine = make_machine(v7=None, printers=2)
    assert machine.install('--yes', str(machine.data))[0] == 0
    shutil.copy(machine.conf, machine.home / 'printer_2_data/config/moonraker.conf')

    assert [step[0] for step in install.plan(install.detect(machine.home, machine.data), 'remove')] == [
        'edit',
        'restart',
    ]


def test_nothing_of_version_8_to_remove(machine, show):
    show(machine, 'nothing_to_remove', '--remove')
    show(machine, 'nothing_to_go_back_from', '--back-to-v7')


def test_an_earlier_run_that_did_not_finish(machine, show):
    run = machine.home / '.shaketune-install/2027-01-01_10-00-00'
    run.mkdir(parents=True)
    install.write_journal(run, {'undo': ['delete', str(machine.home / 'shaketune.new')]})
    before = machine.snapshot()

    code, text = machine.install('--dry-run')

    assert code == 0 and machine.snapshot() == before
    assert 'An earlier run of this program did not finish (<date>).' in text
    assert install.plan(install.detect(machine.home), 'install') == [('undo', run)]
