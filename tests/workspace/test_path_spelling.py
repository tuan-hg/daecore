"""The spelling a path has on disk, on volumes that ignore letter case and on those that do not."""
import unicodedata

import pytest

from daecore.workspace.path_spelling import listed_names, stored_spelling


def test_a_path_is_spelled_as_its_folders_list_it(tmp_path) -> None:
    (tmp_path / 'Src' / 'API').mkdir(parents=True)
    (tmp_path / 'Src' / 'API' / 'client.py').write_text('', encoding='utf-8')
    assert stored_spelling('Src/API/client.py', tmp_path) == 'Src/API/client.py'
    if not (tmp_path / 'sRC').exists():
        pytest.skip('this volume tells the spellings apart')
    assert stored_spelling('SRC/api/Client.PY', tmp_path) == 'Src/API/client.py'


def test_a_folder_is_listed_once_for_a_caller_that_keeps_its_listings(tmp_path) -> None:
    from functools import cache

    (tmp_path / 'src').mkdir()
    for name in ('one.py', 'two.py'):
        (tmp_path / 'src' / name).write_text('', encoding='utf-8')
    read = []
    listed = cache(lambda folder: read.append(folder.name) or listed_names(folder))
    assert [stored_spelling(f'src/{name}', tmp_path, listed=listed) for name in ('one.py', 'two.py')] == ['src/one.py', 'src/two.py']
    assert len(read) == len(set(read))


@pytest.mark.parametrize(('listing', 'written', 'spelled'), [
    (['README.md', 'readme.md'], 'readme.md', 'readme.md'),
    (['README.md'], 'readme.md', 'README.md'),
    ([unicodedata.normalize('NFD', 'Café.py')], unicodedata.normalize('NFC', 'café.py'), unicodedata.normalize('NFD', 'Café.py')),
    ([], 'readme.md', 'readme.md'),
], ids=['both-spellings', 'other-case', 'other-accent-form', 'not-listed'])
def test_the_listed_name_wins_unless_the_written_one_is_listed_too(tmp_path, monkeypatch, listing, written, spelled) -> None:
    from daecore.workspace import path_spelling

    monkeypatch.setattr(path_spelling.os.path, 'lexists', lambda _path: True)
    names: dict[str, list[str]] = {}
    for name in listing:
        names.setdefault(unicodedata.normalize('NFC', name).casefold(), []).append(name)
    assert stored_spelling(written, tmp_path, listed=lambda _folder: names) == spelled
