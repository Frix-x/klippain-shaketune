from changed_parts import find_parts


def changed(*files):
    return {part for part, is_changed in find_parts(files).items() if is_changed}


def test_a_text_only_needs_the_check_of_the_documents():
    assert changed('README.md', 'docs/is_tuning_generalities.md', 'docs/images/generalities/ghosting.png') == {
        'documents'
    }


def test_the_core_is_checked_with_the_pages_of_its_detectors():
    assert changed('core/crates/core/src/dsp/welch.rs') == {'core'}
    assert changed('docs/issues/resonance_at_range_end.md') == {'core', 'documents'}


def test_the_moves_of_the_runner_are_checked_in_the_planners_of_the_hosts():
    assert changed('core/crates/runner/src/moves/sweep.rs') == {'core', 'host'}
    assert changed('tests/host/test_moves.py') == {'host', 'tools'}


def test_the_files_that_decide_a_build_need_the_build():
    assert changed('core/Cargo.lock') == {'core', 'dist', 'dependencies'}
    assert changed('core/crates/wasm/tests/page.mjs') == {'core', 'dist'}
    assert changed('tools/dist.py') == {'tools', 'dist', 'installer'}
    assert changed('core/crates/core/tests/references/cases.json') == {'core', 'references'}


def test_the_installer_is_checked_with_the_module_that_it_links_in_the_hosts():
    assert changed('install.py') == {'installer', 'tools'}
    assert changed('tests/installer/screens/v7.txt') == {'installer'}
    assert changed('klipper_stub/shaketune.py') == {'installer', 'host', 'tools'}
    assert changed('tests/host/test_stub.py') == {'host', 'tools'}


def test_a_change_of_the_checks_needs_all_of_them():
    everything = set(find_parts(None))
    assert changed('.github/workflows/checks.yml') == everything
    assert changed('tools/changed_parts.py') == everything
    assert changed() == set()
