"""moonraker.conf is edited as bytes: what the installer does not own stays as it is, to the byte."""

from pathlib import Path

import pytest
from conftest import MOONRAKER_CONF, V7_UPDATE

import install

HOME = Path('/home/pi')
CONF = (MOONRAKER_CONF + V7_UPDATE).encode()


def install_v8(conf, branch='stable'):
    return install.rewrite_conf(conf, HOME, branch, 'off')[0]


def back_to_v7(conf):
    return install.rewrite_conf(conf, HOME, None, 'on')[0]


def names(conf, kind):
    return [section['name'] for section in install.read_conf(conf, HOME)[kind]]


def test_version_7_is_turned_off_and_version_8_is_added():
    conf = install_v8(CONF)

    assert names(conf, 'v7') == []
    assert names(conf, 'v7_off') == ['update_manager Klippain-ShakeTune']
    assert names(conf, 'v8') == ['update_manager shaketune', 'shaketune']
    assert conf.startswith(MOONRAKER_CONF.encode())
    assert b'\n#~ primary_branch: main\n' in conf and b'\nprimary_branch: stable\n' in conf


@pytest.mark.parametrize(
    'conf',
    [
        CONF,
        CONF.replace(b'\n', b'\r\n'),
        'host: 0.0.0.0  # caf\xe9\n'.encode('latin-1') + CONF,
        CONF + b'\n# a note of the user\n[power printer]\ntype: gpio\n\n\n',
        CONF + V7_UPDATE.replace('Klippain-ShakeTune', 'old').replace('klippain_shaketune', 'old').encode(),
        MOONRAKER_CONF.encode(),
        b'',
    ],
    ids=['unix', 'windows', 'latin-1', 'sections after', 'two of version 7', 'no version 7', 'empty'],
)
def test_going_back_gives_the_same_bytes(conf):
    installed = install_v8(conf)

    assert back_to_v7(installed) == conf
    assert install_v8(installed) == installed
    assert install_v8(install_v8(installed, 'beta')) == installed
    removed = install.rewrite_conf(installed, HOME)[0]
    assert names(removed, 'v8') == [] and names(removed, 'v7_off') == names(installed, 'v7_off')
    assert back_to_v7(removed) == conf


def test_windows_line_endings_are_kept():
    conf = install_v8(CONF.replace(b'\n', b'\r\n'))

    assert conf.count(b'\r\n') == conf.count(b'\n')
    assert names(conf, 'v8') == ['update_manager shaketune', 'shaketune']


def test_a_file_without_a_last_line_ending_gets_one_before_the_new_lines():
    conf = install_v8(b'[server]\nport: 7125')

    assert conf.startswith(b'[server]\nport: 7125\n\n# Shake&Tune 8')


def test_comments_that_follow_a_section_are_not_turned_off():
    conf = install_v8(CONF + b'\n# My lights\n[power lights]\ntype: gpio\n')

    assert b'\n#~ managed_services: klipper\n\n# My lights\n[power lights]\ntype: gpio\n' in conf


def test_sections_of_version_8_changed_by_hand_are_found_again():
    by_hand = (
        install_v8(CONF)
        .replace(install.NOTE_V8 + b'\n', b'')
        .replace(b'[update_manager shaketune]', b'[update_manager st8]')
    )

    assert names(by_hand, 'v8') == ['update_manager st8', 'shaketune']
    assert names(install_v8(by_hand), 'v8') == ['update_manager shaketune', 'shaketune']
    assert back_to_v7(by_hand).rstrip() == CONF.rstrip()


def test_the_update_section_of_version_7_is_known_by_its_origin_whatever_its_name():
    conf = CONF.replace(b'Klippain-ShakeTune', b'K-ShakeTune').replace(b'origin: https', b'origin = HTTPS')

    assert names(install_v8(conf), 'v7_off') == ['update_manager K-ShakeTune']


def test_each_change_is_described_with_its_lines():
    changes = install.rewrite_conf(CONF, HOME, 'stable', 'off')[1]

    assert [title for title, lines in changes] == [
        'Turn off the updates of version 7, with "#~ " in front of these lines:',
        'Add these lines at the end:',
    ]
    assert changes[0][1][0] == '[update_manager Klippain-ShakeTune]' and len(changes[0][1]) == 9
