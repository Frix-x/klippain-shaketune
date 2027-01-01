import threading
import urllib.error
import urllib.request

import pytest
import serve_page


@pytest.fixture
def repository(tmp_path):
    for name, content in (
        ('web/index.html', 'page'),
        ('web/app/store.js', 'store'),
        ('dist/wasm/shaketune_wasm.js', 'core'),
        ('docs/tests/belts.md', 'belts'),
        ('install.py', 'secret'),
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content)
    return tmp_path


def test_each_address_of_the_component_has_its_folder(repository):
    find = lambda address: serve_page.find_file(address, repository)  # noqa: E731
    assert find('/server/shaketune/') == repository / 'web/index.html'
    assert find('/server/shaketune/app/store.js?x=1') == repository / 'web/app/store.js'
    assert find('/server/shaketune/core/shaketune_wasm.js') == repository / 'dist/wasm/shaketune_wasm.js'
    assert find('/server/shaketune/docs/tests/belts.md') == repository / 'docs/tests/belts.md'


def test_nothing_outside_of_these_folders_is_served(repository):
    find = lambda address: serve_page.find_file(address, repository)  # noqa: E731
    assert find('/install.py') is None
    assert find('/server/shaketune/../../install.py') is None
    assert find('/server/shaketune/%2e%2e/install.py') is None
    assert find('/server/shaketune/docs/../../install.py') is None


def test_the_server_answers_as_a_browser_expects(repository):
    server = serve_page.create_server(0, repository)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f'http://127.0.0.1:{server.server_port}/server/shaketune/'
    try:
        with urllib.request.urlopen(address + 'core/shaketune_wasm.js', timeout=5) as answer:
            assert answer.read() == b'core'
            assert answer.headers['Content-Type'] == 'text/javascript'
            assert answer.headers['Cache-Control'] == 'no-cache'
        with pytest.raises(urllib.error.HTTPError, match='404'):
            urllib.request.urlopen(address + '../../install.py', timeout=5)
    finally:
        server.shutdown()
        server.server_close()
