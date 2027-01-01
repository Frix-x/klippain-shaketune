from check_links import check_file

GUIDE = """# The guide

## How it `works`, in short

```text
[not a link](missing.md)
```
"""


def check(tmp_path, text):
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs/guide.md').write_text(GUIDE)
    (tmp_path / 'docs/picture.png').write_bytes(b'')
    page = tmp_path / 'README.md'
    page.write_text(text)
    return check_file(page, tmp_path)


def test_links_to_existing_files_and_titles_are_accepted(tmp_path):
    text = """# Title
[guide](docs/guide.md) [part](./docs/guide.md#how-it-works-in-short) [here](#title) [root](/docs/guide.md)
![picture](docs/picture.png) <img src="docs/picture.png"> [site](https://example.org/missing) `[code](missing.md)`
"""
    assert check(tmp_path, text) == []


def test_a_missing_file_and_a_missing_title_are_reported(tmp_path):
    text = '[guide](docs/missing.md) [part](docs/guide.md#missing) [here](#missing) ![picture](picture.png)'
    assert check(tmp_path, text) == [
        'README.md: docs/missing.md does not exist',
        'README.md: docs/guide.md#missing has no such title',
        'README.md: #missing has no such title',
        'README.md: picture.png does not exist',
    ]
