"""Checks the links of the Markdown documents of the repository: the files and the titles that they point to exist.

    python3 tools/check_links.py

Links to other sites are not followed.
"""

import re
import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
LINK = re.compile(r'!?\[[^\]]*\]\(([^)\s]+)[^)]*\)|<img[^>]*\bsrc="([^"]+)"')
BLOCK = re.compile(r'^(```|~~~).*?^\1[^\n]*$', re.MULTILINE | re.DOTALL)
INLINE_CODE = re.compile(r'`[^`\n]*`')
TITLE = re.compile(r'^#+\s+(.*?)\s*$', re.MULTILINE)


# The name that GitHub gives to a title, to link to it
def anchor(title):
    title = re.sub(r'[`*_]|\[([^\]]*)\]\([^)]*\)', r'\1', title).lower()
    return re.sub(r'[^\w\- ]', '', title).replace(' ', '-')


def read_anchors(path):
    return {anchor(title) for title in TITLE.findall(BLOCK.sub('', path.read_text()))}


def check_file(path, root=REPOSITORY):
    problems = []
    for match in LINK.finditer(INLINE_CODE.sub('', BLOCK.sub('', path.read_text()))):
        link = match.group(1) or match.group(2)
        if re.match(r'[a-z][a-z0-9+.-]*:', link):
            continue
        target, _, fragment = link.partition('#')
        file = (root / target.lstrip('/') if target.startswith('/') else path.parent / target) if target else path
        if not file.exists():
            problems.append(f'{path.relative_to(root)}: {link} does not exist')
        elif fragment and file.suffix == '.md' and fragment not in read_anchors(file):
            problems.append(f'{path.relative_to(root)}: {link} has no such title')
    return problems


def main():
    names = subprocess.run(
        ['git', '-C', REPOSITORY, 'ls-files', '--cached', '--others', '--exclude-standard', '*.md'],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.splitlines()
    problems = [problem for name in names if (REPOSITORY / name).exists() for problem in check_file(REPOSITORY / name)]
    print('\n'.join(problems) or f'{len(names)} documents checked')
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
