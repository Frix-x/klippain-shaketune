import notices
import pytest


def package(name, source='registry', kind='lib', licence='MIT'):
    return {
        'id': name,
        'name': name,
        'version': '1.0.0',
        'source': source,
        'license': licence,
        'repository': f'https://example.org/{name}',
        'targets': [{'kind': [kind]}],
    }


def node(name, **dependencies):
    deps = [{'pkg': dependency, 'dep_kinds': [{'kind': kind}]} for dependency, kind in dependencies.items()]
    return {'id': name, 'deps': deps}


def test_only_what_the_program_contains_is_listed():
    metadata = {
        'packages': [
            package('shaketune-cli', source=None),
            package('shaketune-core', source=None),
            package('fft'),
            package('numbers'),
            package('derive', kind='proc-macro'),
            package('parser'),
            package('test-helper'),
            package('build-helper'),
            package('unused'),
        ],
        'resolve': {
            'nodes': [
                node('shaketune-cli', **{'shaketune-core': None, 'test-helper': 'dev', 'build-helper': 'build'}),
                node('shaketune-core', fft=None, derive=None),
                node('fft', numbers=None),
                node('numbers'),
                node('derive', parser=None),
                node('parser'),
                node('test-helper'),
                node('build-helper'),
                node('unused'),
            ]
        },
    }

    assert sorted(package['name'] for package in notices.find_shipped(metadata, 'shaketune-cli')) == ['fft', 'numbers']


def test_a_licence_shared_by_several_crates_is_written_once():
    packages = [package('fft', licence='MIT OR Apache-2.0'), package('numbers')]
    licences = {'fft': {'LICENSE-MIT': 'MIT text', 'LICENSE-APACHE': 'Apache text'}, 'numbers': {'LICENSE': 'MIT text'}}

    text = notices.render(packages, licences)

    assert '| fft | 1.0.0 | MIT OR Apache-2.0 | https://example.org/fft |' in text
    assert '## fft (LICENSE-MIT), numbers (LICENSE)\n\n```text\nMIT text\n```' in text
    assert text.count('MIT text') == 1 and text.count('Apache text') == 1


def test_a_crate_without_a_licence_stops_the_build():
    with pytest.raises(SystemExit, match='numbers 1.0.0 has no licence'):
        notices.render([package('numbers')], {'numbers': {}})
