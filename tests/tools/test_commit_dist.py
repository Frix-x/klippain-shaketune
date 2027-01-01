import subprocess

import pytest
from commit_dist import commit_dist


class Repository:
    def __init__(self, path):
        self.path = path
        self.git('init', '-q', '-b', 'next')

    def git(self, *arguments):
        command = ['git', '-C', self.path, *arguments]
        return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()

    def commit(self, files, message):
        for name, content in files.items():
            (self.path / name).parent.mkdir(parents=True, exist_ok=True)
            (self.path / name).write_text(content)
        self.git('add', '-f', '.')
        self.git('commit', '-q', '-m', message)
        return self.git('rev-parse', 'HEAD')


@pytest.fixture
def repository(tmp_path, monkeypatch):
    for name in ('GIT_AUTHOR_NAME', 'GIT_COMMITTER_NAME'):
        monkeypatch.setenv(name, 'Test')
    for name in ('GIT_AUTHOR_EMAIL', 'GIT_COMMITTER_EMAIL'):
        monkeypatch.setenv(name, 'test@example.org')
    (tmp_path / 'repository').mkdir()
    return Repository(tmp_path / 'repository')


@pytest.fixture
def dist(tmp_path):
    folder = tmp_path / 'dist'
    (folder / 'bin/x86_64').mkdir(parents=True)
    (folder / 'bin/x86_64/shaketune').write_text('program')
    (folder / 'bin/x86_64/shaketune').chmod(0o755)
    (folder / 'manifest.json').write_text('{}')
    return folder


def test_the_commit_has_the_sources_and_the_built_files(repository, dist):
    source = repository.commit({'README.md': 'text', '.gitignore': 'dist/\n'}, 'Sources')

    created = commit_dist(repository.path, dist, 'Trial build')

    files = repository.git('ls-tree', '-r', created).splitlines()
    assert [line.split()[0] + ' ' + line.split('\t')[1] for line in files] == [
        '100644 .gitignore',
        '100644 README.md',
        '100755 dist/bin/x86_64/shaketune',
        '100644 dist/manifest.json',
    ]
    assert repository.git('show', f'{created}:dist/bin/x86_64/shaketune') == 'program'
    assert repository.git('log', '-1', '--format=%P|%s', created) == f'{source}|Trial build'
    # Neither the branch nor the files of the user have changed
    assert repository.git('rev-parse', 'HEAD') == source
    assert repository.git('status', '--porcelain') == ''


def test_a_release_follows_the_previous_one_and_replaces_its_built_files(repository, dist):
    repository.commit({'README.md': 'old', 'dist/bin/mips/shaketune': 'old program'}, 'Release 1')
    previous = repository.git('rev-parse', 'HEAD')
    repository.git('checkout', '-q', '--orphan', 'work')
    repository.git('rm', '-r', '-q', '-f', '--cached', '.')
    (repository.path / 'dist/bin/mips/shaketune').unlink()
    source = repository.commit({'README.md': 'new'}, 'Sources')

    created = commit_dist(repository.path, dist, 'Release 2', source=source, onto=previous)

    names = repository.git('ls-tree', '-r', '--name-only', created).splitlines()
    assert names == ['README.md', 'dist/bin/x86_64/shaketune', 'dist/manifest.json']
    assert repository.git('show', f'{created}:README.md') == 'new'
    assert repository.git('log', '-1', '--format=%P', created) == f'{previous} {source}'


def test_the_first_release_of_a_branch_only_follows_the_sources(repository, dist):
    source = repository.commit({'README.md': 'text'}, 'Sources')

    created = commit_dist(repository.path, dist, 'Release 1', onto=source)

    assert repository.git('log', '-1', '--format=%P', created) == source
