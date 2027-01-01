"""Makes the commit that a branch of built files gets: the files of a source commit, with a dist folder added.

    python3 tools/commit_dist.py <dist folder> --message <text> [--source <commit>] [--onto <commit>]

It prints the identifier of the new commit, and changes neither the files nor the current branch: the caller pushes it
where it wants. Its parent is the source commit. With --onto, the previous commit of the release branch comes first,
so that the new commit can be merged into this branch without any conflict.
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def commit_dist(repository, dist, message, source='HEAD', onto=None):
    with tempfile.TemporaryDirectory() as folder:
        # The index of the repository is not used, so that nothing changes for the user
        environment = {**os.environ, 'GIT_INDEX_FILE': str(Path(folder) / 'index')}

        def git(*arguments):
            command = ['git', '-C', repository, *arguments]
            return subprocess.run(
                command, env=environment, check=True, stdout=subprocess.PIPE, text=True
            ).stdout.strip()

        source = git('rev-parse', '--verify', f'{source}^{{commit}}')
        git('read-tree', source)
        git('rm', '-r', '-q', '--cached', '--ignore-unmatch', '--', 'dist')
        for path in sorted(path for path in dist.rglob('*') if path.is_file()):
            mode = '100755' if os.access(path, os.X_OK) else '100644'
            blob = git('hash-object', '-w', '--', path.resolve())
            git('update-index', '--add', '--cacheinfo', f'{mode},{blob},dist/{path.relative_to(dist).as_posix()}')
        onto = git('rev-parse', '--verify', f'{onto}^{{commit}}') if onto else source
        parents = [source] if onto == source else [onto, source]
        parent_arguments = [argument for parent in parents for argument in ('-p', parent)]
        return git('commit-tree', git('write-tree'), *parent_arguments, '-m', message)


def main():
    parser = argparse.ArgumentParser(description='Make a commit with the sources and their built files')
    parser.add_argument('dist', type=Path, help='Folder made by dist.py')
    parser.add_argument('--message', required=True)
    parser.add_argument('--source', default='HEAD', help='Commit of the sources')
    parser.add_argument('--onto', help='Commit of the release branch that the new commit follows')
    args = parser.parse_args()
    print(commit_dist(Path.cwd(), args.dist, args.message, args.source, args.onto))


if __name__ == '__main__':
    main()
