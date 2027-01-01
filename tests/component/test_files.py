"""The files of the page: which ones are sent, how a browser is told what they are and when they change, and what is
never sent."""

import gzip
import json
import os

import pytest
from real_moonraker import SECRET

PAGE = '/server/shaketune/'


@pytest.mark.parametrize(
    'path, file, content_type',
    [
        ('', 'web/index.html', 'text/html; charset=utf-8'),
        ('index.html', 'web/index.html', 'text/html; charset=utf-8'),
        ('main.js', 'web/main.js', 'text/javascript; charset=utf-8'),
        ('app/store.mjs', 'web/app/store.mjs', 'text/javascript; charset=utf-8'),
        ('style/tokens.css', 'web/style/tokens.css', 'text/css; charset=utf-8'),
        ('inside.js', 'web/main.js', 'text/javascript; charset=utf-8'),
        ('core/shaketune_wasm.js', 'dist/wasm/shaketune_wasm.js', 'text/javascript; charset=utf-8'),
        ('core/shaketune_wasm_bg.wasm', 'dist/wasm/shaketune_wasm_bg.wasm', 'application/wasm'),
        ('docs/issues/two_peaks.md', 'docs/issues/two_peaks.md', 'text/markdown; charset=utf-8'),
        ('docs/images/banner.png', 'docs/images/banner.png', 'image/png'),
        ('manifest.json', 'dist/manifest.json', 'application/json'),
    ],
)
def test_the_page_the_core_and_the_documentation_are_served(printer, path, file, content_type):
    status, headers, body = printer.get(PAGE + path)

    assert status == 200 and body == (printer.release / file).read_bytes()
    assert headers['Content-Type'] == content_type
    assert headers['Content-Length'] == str(len(body)) and 'Content-Encoding' not in headers
    assert headers['Cache-Control'] == 'no-cache'


def test_the_address_without_its_last_slash_leads_to_the_page(printer):
    status, headers, _ = printer.get('/server/shaketune')

    assert status in (301, 302) and headers['Location'] == PAGE


def test_the_page_is_under_the_prefix_that_moonraker_was_given(make_printer):
    printer = make_printer(route_prefix='voron').start()

    assert printer.get('/voron/server/shaketune/main.js')[0] == 200
    status, headers, _ = printer.get('/voron/server/shaketune')
    assert status in (301, 302) and headers['Location'] == '/voron/server/shaketune/'
    assert printer.get('/server/shaketune/')[0] != 200


def test_the_core_is_sent_compressed_to_who_accepts_it(printer):
    module = (printer.release / 'dist/wasm/shaketune_wasm_bg.wasm').read_bytes()

    status, headers, body = printer.get(PAGE + 'core/shaketune_wasm_bg.wasm', Accept_Encoding='gzip, deflate, br')

    assert status == 200 and gzip.decompress(body) == module and len(body) > 256 * 1024
    assert headers['Content-Encoding'] == 'gzip' and headers['Content-Type'] == 'application/wasm'
    assert headers['Content-Length'] == str(len(body)) and 'Accept-Encoding' in headers['Vary']
    # A file without a compressed copy is sent as it is
    status, headers, body = printer.get(PAGE + 'main.js', Accept_Encoding='gzip')
    assert status == 200 and 'Content-Encoding' not in headers and body == b'import "./app/store.mjs";\n'
    # The two forms of a file are not taken for each other
    plain = printer.get(PAGE + 'core/shaketune_wasm_bg.wasm')[1]
    assert plain['Etag'] != headers['Etag']


def test_a_file_that_did_not_change_is_not_sent_again_and_a_changed_one_is(printer):
    script = printer.release / 'web/main.js'
    before = script.read_bytes()
    status, headers, _ = printer.get(PAGE + 'main.js')
    etag = headers['Etag']

    status, headers, body = printer.get(PAGE + 'main.js', If_None_Match=etag)
    assert (status, body) == (304, b'') and headers['Etag'] == etag and headers['Cache-Control'] == 'no-cache'
    assert printer.get(PAGE + 'main.js', If_None_Match=f'W/{etag}, "other"')[0] == 304
    assert printer.get(PAGE + 'main.js', If_None_Match='"other"')[0] == 200

    # An update writes a new file, of the same size here, and Moonraker does not restart
    try:
        script.write_bytes(before.replace(b'store', b'stare'))
        os.utime(script, ns=(script.stat().st_atime_ns, script.stat().st_mtime_ns + 1_000_000))
        status, headers, body = printer.get(PAGE + 'main.js', If_None_Match=etag)
        assert (status, body) == (200, b'import "./app/stare.mjs";\n') and headers['Etag'] != etag
    finally:
        script.write_bytes(before)


@pytest.mark.parametrize(
    'path',
    [
        'outside.txt',
        '../secret.txt',
        '../../secret.txt',
        '%2e%2e/%2e%2e/secret.txt',
        '..%2f..%2fsecret.txt',
        '%252e%252e/%252e%252e/secret.txt',
        'app/../../../secret.txt',
        'core/../../../secret.txt',
        'docs/../../secret.txt',
        'docs/%2e%2e/%2e%2e/secret.txt',
        '{root}/secret.txt',
        '/{root}/secret.txt',
        '%2f{root}/secret.txt',
        'core/{root}/secret.txt',
        '../moonraker_component/shaketune/__init__.py',
        'core/../manifest.json',
        'manifest.json/',
        'manifest.json/../bin/x86_64/shaketune',
        'manifest.jsonl',
        'manifest.json.gz',
        'main.js%00.txt',
        'app',
        'app/',
        'core/',
        'docs',
        'missing.js',
    ],
)
def test_nothing_is_sent_from_outside_the_folders(printer, path):
    status, _, body = printer.get(PAGE + path.format(root=printer.root))

    assert status in (400, 404) and SECRET.encode() not in body


def test_the_manifest_changes_with_an_update_and_the_version_of_propose_does_not(printer, client):
    manifest = printer.release / 'dist/manifest.json'
    before = manifest.read_bytes()
    etag = printer.get(PAGE + 'manifest.json')[1]['Etag']
    assert printer.get(PAGE + 'manifest.json', If_None_Match=etag)[0] == 304
    try:
        manifest.write_bytes(before.replace(b'"8.0.0"', b'"8.1.0"'))
        status, headers, body = printer.get(PAGE + 'manifest.json', If_None_Match=etag)
        assert status == 200 and json.loads(body)['version'] == '8.1.0' and headers['Cache-Control'] == 'no-cache'
        # Moonraker was not restarted: the component is still the one of the version before
        assert client.call('server.shaketune.propose')['version'] == '8.0.0'
    finally:
        manifest.write_bytes(before)


def test_the_page_asks_for_no_login_and_the_api_does(printer):
    assert printer.get(PAGE)[0] == 200
    assert printer.get(PAGE + 'propose')[0] == 401
    assert printer.get('/server/info')[0] == 401
    # The files of the recordings are the ones of Moonraker, with its login
    assert printer.get('/server/files/shaketune_recordings/any.stdata')[0] == 401
