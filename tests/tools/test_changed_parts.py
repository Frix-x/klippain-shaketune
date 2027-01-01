from changed_parts import find_parts


def changed(*files):
    return {part for part, is_changed in find_parts(files).items() if is_changed}


def test_a_text_only_needs_the_check_of_the_documents():
    assert changed('README.md', 'CONTRIBUTING.md') == {'documents'}


def test_the_core_is_checked_with_the_pages_of_its_detectors():
    assert changed('core/crates/core/src/dsp/welch.rs') == {'core', 'page'}
    assert changed('docs/issues/resonance_at_range_end.md') == {'core', 'documents', 'page'}


def test_the_moves_of_the_runner_are_checked_in_the_planners_of_the_hosts():
    assert changed('core/crates/runner/src/moves/sweep.rs') == {'core', 'host', 'component', 'page'}
    assert changed('tests/host/test_moves.py') == {'host', 'tools'}


def test_the_files_that_decide_a_build_need_the_build():
    assert changed('core/Cargo.lock') == {'core', 'dist', 'dependencies', 'page'}
    assert changed('core/crates/wasm/tests/page.mjs') == {'core', 'dist', 'page'}
    assert changed('tools/dist.py') == {'tools', 'dist', 'installer', 'component', 'page'}
    assert changed('core/crates/core/tests/references/cases.json') == {'core', 'references', 'page'}


def test_the_page_is_checked_with_what_it_shows_and_with_the_core_that_it_calls():
    assert changed('web/screens/rail.js') == {'page'}
    assert changed('web/locales/en.json') == {'page'}
    assert changed('docs/tests/belts.md', 'docs/images/generalities/ghosting.png') == {'documents', 'page'}
    assert changed('core/crates/runner/src/error.rs') == {'core', 'host', 'component', 'page'}
    assert changed('tools/result_types.py') == {'tools', 'page'}


def test_the_installer_is_checked_with_the_module_that_it_links_in_the_hosts():
    assert changed('install.py') == {'installer', 'tools', 'component'}
    assert changed('tests/installer/screens/v7.txt') == {'installer'}
    assert changed('klipper_stub/shaketune.py') == {'installer', 'host', 'tools'}
    assert changed('tests/host/test_stub.py') == {'host', 'tools'}


def test_the_component_is_checked_with_the_program_that_it_starts_and_by_the_installer_that_links_it():
    assert changed('moonraker_component/shaketune/runs.py') == {'component', 'installer', 'tools'}
    assert changed('tests/component/fake_program.py') == {'component', 'tools'}
    assert changed('core/crates/cli/src/main.rs') == {'core', 'host', 'component', 'page'}
    assert changed('core/crates/core/src/live.rs') == {'core', 'page'}


def test_a_change_of_the_checks_needs_all_of_them():
    everything = set(find_parts(None))
    assert changed('.github/workflows/checks.yml') == everything
    assert changed('tools/changed_parts.py') == everything
    assert changed() == set()
