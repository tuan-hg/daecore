from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.ci


@pytest.fixture(autouse=True)
def repository_metadata(tmp_path):
    (tmp_path / 'pyproject.toml').write_bytes(
        b'[project.urls]\nRepository = "https://example.invalid/project/repo/"\n',
    )


def _load_checker():
    spec = importlib.util.spec_from_file_location('check_doc_links', ROOT / 'scripts/check_doc_links.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_tracked_markdown_links_and_anchors_exist():
    checker = _load_checker()
    assert checker.check_links(ROOT, checker.markdown_files(ROOT)) == []


def test_relative_files_references_and_heading_anchors(tmp_path):
    checker = _load_checker()
    guide = tmp_path / 'a guide.md'
    guide.write_bytes('''# Café `--flag`
## Repeat
## Repeat
Setext title
------------
<a id="custom"></a>
```md
## Code heading
```
'''.encode())
    page = tmp_path / 'README.md'
    page.write_bytes(b'''# Start
[same page](#start)
[encoded](a%20guide.md#caf%C3%A9---flag)
[angle](<a guide.md#repeat-1> "title")
[title](a%20guide.md#setext-title)
[html](a%20guide.md#custom)
[reference][guide]
[guide]
[guide]: a%20guide.md#repeat
[remote](https://example.invalid/missing#heading)
`[inline example](missing.md)`
~~~md
[fenced example](missing.md)
~~~
    [indented example](missing.md)
[missing](absent.md)
[wrong anchor](a%20guide.md#absent)
[code heading](a%20guide.md#code-heading)
''')
    findings = checker.check_links(tmp_path, [page])
    assert findings == [
        'README.md:16: absent.md: missing file',
        'README.md:17: a%20guide.md#absent: missing heading anchor',
        'README.md:18: a%20guide.md#code-heading: missing heading anchor',
    ]


def test_private_trees_are_never_traversed_or_read_even_as_link_targets(tmp_path, monkeypatch):
    checker = _load_checker()
    page = tmp_path / 'README.md'
    page.write_bytes(b'''[private](docs/master-design/missing.md)
[private](eval/private/missing.md)
[private](https://example.invalid/project/repo/blob/main/docs/master-design/missing.md)
[private](https://example.invalid/project/repo/tree/main/eval/private/missing.md)
''')
    private = [tmp_path / prefix for prefix in checker.PRIVATE]
    original = Path.read_text

    def read_text(path, *args, **kwargs):
        assert not any(path.resolve().is_relative_to(root) for root in private)
        return original(path, *args, **kwargs)

    def no_walk(*args, **kwargs):
        pytest.fail('The file list must come from the index, without a directory walk')

    monkeypatch.setattr(Path, 'read_text', read_text)
    monkeypatch.setattr(Path, 'rglob', no_walk)
    monkeypatch.setattr(Path, 'iterdir', no_walk)
    monkeypatch.setattr(checker.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(
        stdout=b'README.md\0docs/master-design/missing.md\0eval/private/missing.md\0',
    ))
    paths = checker.markdown_files(tmp_path)
    assert paths == [page]
    assert checker.check_links(tmp_path, paths) == [
        'README.md:1: docs/master-design/missing.md: target is outside public repository files',
        'README.md:2: eval/private/missing.md: target is outside public repository files',
        'README.md:3: https://example.invalid/project/repo/blob/main/docs/master-design/missing.md: '
        'target is outside public repository files',
        'README.md:4: https://example.invalid/project/repo/tree/main/eval/private/missing.md: '
        'target is outside public repository files',
    ]


def test_repository_urls_use_metadata_and_check_local_files_and_anchors(tmp_path):
    checker = _load_checker()
    guide = tmp_path / 'docs'
    guide.mkdir()
    (guide / 'README.md').write_bytes(b'# Guide\n')
    (guide / 'a page.md').write_bytes(b'# Details\n')
    page = tmp_path / 'README.md'
    page.write_bytes(b'''[file](https://example.invalid/project/repo/blob/main/docs/a%20page.md#details)
[directory](https://example.invalid/project/repo/tree/main/docs#guide)
[missing](https://example.invalid/project/repo/blob/main/missing.md)
[anchor](https://example.invalid/project/repo/blob/main/docs/a%20page.md#missing)
[external](https://elsewhere.invalid/project/repo/blob/main/missing.md#missing)
[other repo](https://example.invalid/project/repo-other/blob/main/missing.md#missing)
[other revision](https://example.invalid/project/repo/blob/other/missing.md#missing)
''')
    assert checker.check_links(tmp_path, [page]) == [
        'README.md:3: https://example.invalid/project/repo/blob/main/missing.md: missing file',
        'README.md:4: https://example.invalid/project/repo/blob/main/docs/a%20page.md#missing: '
        'missing heading anchor',
    ]


@pytest.mark.parametrize('target_path', ['docs/master-design', 'eval/private', '../outside'])
@pytest.mark.parametrize('fragment', ['', '#secret'])
def test_directory_readme_cannot_read_a_private_or_external_symlink(
    tmp_path, monkeypatch, target_path, fragment,
):
    checker = _load_checker()
    forbidden = (tmp_path / target_path / 'hidden.md').resolve()
    forbidden.parent.mkdir(parents=True, exist_ok=True)
    forbidden.write_bytes(b'# Secret\n')
    directory = tmp_path / 'public'
    directory.mkdir()
    try:
        (directory / 'README.md').symlink_to(forbidden)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f'Cannot create a symlink on this platform: {exc}')
    page = tmp_path / 'README.md'
    page.write_bytes(f'[directory](public/{fragment})\n'.encode())
    original = Path.read_text

    def read_text(path, *args, **kwargs):
        assert path.resolve() != forbidden, 'A forbidden symlink target must not be read'
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', read_text)
    assert checker.check_links(tmp_path, [page]) == [
        f'README.md:1: public/{fragment}: target is outside public repository files',
    ]


def test_new_pages_can_be_checked_before_staging(tmp_path, monkeypatch, capsys):
    checker = _load_checker()
    page = tmp_path / 'new.md'
    page.write_bytes(b'[broken](missing.md)\n')
    monkeypatch.setattr(checker, 'ROOT', tmp_path)
    monkeypatch.setattr(checker, 'markdown_files', lambda root: [])
    assert checker.main(['new.md']) == 1
    assert 'new.md:1: missing.md: missing file' in capsys.readouterr().out


def test_nested_list_links_are_checked_but_their_code_examples_are_not(tmp_path):
    checker = _load_checker()
    page = tmp_path / 'README.md'
    page.write_bytes(b'''- Guides:
    - [nested](missing.md)
      [continuation](also-missing.md)

          [indented code](example.md)
    - ```md
      [fenced code](example.md)
      ```

Outside the list.

    - [indented code](example.md)
''')
    assert checker.check_links(tmp_path, [page]) == [
        'README.md:2: missing.md: missing file',
        'README.md:3: also-missing.md: missing file',
    ]


def test_inline_html_example_does_not_create_an_anchor(tmp_path):
    checker = _load_checker()
    page = tmp_path / 'README.md'
    page.write_bytes(b'Example: `<a id="example"></a>`\n[anchor](#example)\n')
    assert checker.check_links(tmp_path, [page]) == ['README.md:2: #example: missing heading anchor']


def test_blockquote_headings_share_duplicate_suffixes_with_plain_and_list_headings(tmp_path):
    checker = _load_checker()
    page = tmp_path / 'README.md'
    page.write_bytes(b'''> ## Status
[quoted](#status)
## Status
[plain](#status-1)
> - ## Status
[quoted list](#status-2)
- > ## Nested
  > [list quote](#nested)
  > > Setext
  > > ------
[nested quote](#setext)
''')
    assert checker.check_links(tmp_path, [page]) == []


@pytest.mark.parametrize(('opening', 'continuation'), [
    ('> ', '> '),
    ('> > ', '> > '),
    ('- > ', '  > '),
    ('> - ', '>   '),
    ('> - > ', '>   > '),
    ('- > - ', '  >   '),
])
@pytest.mark.parametrize('fence', ['```', '~~~'])
def test_quoted_fences_exclude_example_links_and_headings(tmp_path, opening, continuation, fence):
    checker = _load_checker()
    page = tmp_path / 'README.md'
    page.write_bytes((
        f'{opening}{fence}md\n'
        f'{continuation}[example](missing.md)\n'
        f'{continuation}## Example\n'
        f'{continuation}{fence}\n'
        '# Actual\n'
        '[actual](#actual)\n'
        '[not a heading](#example)\n'
    ).encode())
    assert checker.check_links(tmp_path, [page]) == [
        'README.md:7: #example: missing heading anchor',
    ]


def test_unclosed_quote_fence_ends_with_its_container(tmp_path):
    checker = _load_checker()
    page = tmp_path / 'README.md'
    page.write_bytes(b'''> ```md
> [example](missing.md)
# Actual
[actual](#actual)
[broken](missing.md)
''')
    assert checker.check_links(tmp_path, [page]) == ['README.md:5: missing.md: missing file']


@pytest.mark.parametrize(('body', 'anchor', 'is_heading'), [
    ('> Note\n> ---\n', 'note', True),
    ('> Note\n---\n', 'note', False),
    ('Note\n> ---\n', 'note', False),
    ('- Note\n- ---\n', 'note', False),
    ('> foo\nbar\n===\n\n', 'bar', False),
    ('- foo\nbar\n===\n\n', 'bar', False),
    ('> > foo\n> bar\n> ===\n\n', 'bar', False),
    ('- > foo\nbar\n===\n\n', 'bar', False),
    ('> foo\n\nbar\n===\n', 'bar', True),
    ('- foo\n\nbar\n===\n', 'bar', True),
    ('> # foo\nbar\n===\n', 'bar', True),
    ('- # foo\nbar\n===\n', 'bar', True),
])
def test_setext_headings_cannot_cross_quote_or_list_item_boundaries(tmp_path, body, anchor, is_heading):
    checker = _load_checker()
    page = tmp_path / 'README.md'
    page.write_bytes((body + f'[link](#{anchor})\n').encode())
    link_line = body.count('\n') + 1
    assert checker.check_links(tmp_path, [page]) == (
        [] if is_heading else [f'README.md:{link_line}: #{anchor}: missing heading anchor']
    )
