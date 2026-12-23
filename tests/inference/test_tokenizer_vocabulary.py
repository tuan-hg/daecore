"""One reader for each tokenizer file, shared by everyone who holds the same bytes."""
import ctypes
import gc
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from daecore import freed_memory
from daecore.tokenizer_assets import SearchTokenizer, load_untruncated_tokenizer, search_tokenizer
from tests._helpers.search_vocabulary import SPACE, word_merges, write_vocabulary


def _search_file(folder):
    path = folder / 'tokenizer.json'
    write_vocabulary(path, word_merges('ab', f'{SPACE}ab'), letters=f'abc{SPACE}', added=['<sep>'])
    return path


def _other_file(folder):
    path = folder / 'tokenizer.json'
    tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0, 'ab': 1}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.enable_truncation(max_length=3)
    tokenizer.enable_padding(length=3)
    tokenizer.save(str(path))
    return path


def test_the_search_model_is_read_by_core_exactly_as_the_library_would(tmp_path):
    path = _search_file(tmp_path)
    ours, library = search_tokenizer(path), Tokenizer.from_file(str(path))
    library.no_padding()
    assert type(ours) is SearchTokenizer
    for text in ('', 'ab ab<sep> c', '\u00e9 ab<eos>', 'x' * 70):
        for special in (True, False):
            mine, theirs = (reader.encode(text, add_special_tokens=special) for reader in (ours, library))
            assert (mine.ids, mine.offsets, len(mine)) == (theirs.ids, theirs.offsets, len(theirs))
            assert (mine.special_tokens_mask, mine.attention_mask) == (theirs.special_tokens_mask, theirs.attention_mask)
    assert [len(row) for row in ours.encode_batch(['ab', 'ab ab'])] == [3, 5]
    assert ours.num_special_tokens_to_add(False) == library.num_special_tokens_to_add(False)


def test_a_file_with_other_rules_goes_to_the_library_without_its_limits(tmp_path):
    path = _other_file(tmp_path)
    tokenizer, _digest = load_untruncated_tokenizer(path)
    assert type(tokenizer) is Tokenizer
    assert tokenizer.encode('ab ab ab ab').ids == [1] * 4 and len(tokenizer.encode('ab')) == 1
    with pytest.raises(ValueError, match='not the vocabulary of a search model'):
        search_tokenizer(path)


@pytest.mark.parametrize('write', [_search_file, _other_file])
def test_everyone_with_the_same_bytes_shares_one_reader_until_the_last_lets_go(tmp_path, write):
    path = write(tmp_path)
    other = tmp_path / 'staged'
    other.mkdir()
    (other / path.name).write_bytes(path.read_bytes())
    with ThreadPoolExecutor(max_workers=6) as pool:
        loaded = list(pool.map(load_untruncated_tokenizer, [path, other / path.name] * 6))
    readers = {id(reader) for reader, _digest in loaded}
    assert len(readers) == 1 and len({digest for _reader, digest in loaded}) == 1
    held = weakref.ref(loaded[0][0])
    path.write_bytes(path.read_bytes() + b'\n')
    changed, digest = load_untruncated_tokenizer(path)
    assert changed is not held() and digest != loaded[0][1]
    del loaded
    gc.collect()
    assert held() is None


@pytest.mark.parametrize('platform,library,returned', [
    ('linux', 'glibc', [0]), ('linux', 'musl', []), ('win32', 'glibc', []), ('darwin', 'glibc', []),
])
def test_reading_a_file_returns_freed_memory_once_and_on_linux_only(tmp_path, monkeypatch, platform, library, returned):
    path, calls = _search_file(tmp_path), []
    system = SimpleNamespace(**({'malloc_trim': lambda pad: calls.append(pad)} if library == 'glibc' else {}))
    monkeypatch.setattr(freed_memory, 'sys', SimpleNamespace(platform=platform))
    monkeypatch.setattr(freed_memory, 'ctypes', SimpleNamespace(CDLL=lambda _name: system, c_size_t=ctypes.c_size_t))
    first = load_untruncated_tokenizer(path)
    assert load_untruncated_tokenizer(path)[0] is first[0]
    assert calls == returned


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='only the C library on Linux keeps freed memory')
def test_a_large_file_leaves_no_freed_memory_in_the_process(tmp_path):
    import psutil

    letters, merges = 'abcdefghijklmnopqrstuvwxyz', []
    known = list(letters)
    for left in known:  # grows while it is read
        if len(merges) > 100_000:
            break
        merges += [(left, right) for right in letters]
        known += [left + right for right in letters]
    path = tmp_path / 'tokenizer.json'
    Tokenizer(models.BPE({word: number for number, word in enumerate(known)}, merges)).save(str(path))
    own, trim = psutil.Process(), ctypes.CDLL(None).malloc_trim

    def still_held():
        before = own.memory_full_info().uss
        trim(0)
        return before - own.memory_full_info().uss

    plain = Tokenizer.from_file(str(path))
    left_by_a_plain_read = still_held()
    ours, _digest = load_untruncated_tokenizer(path)
    assert left_by_a_plain_read > 16 << 20
    assert still_held() < left_by_a_plain_read / 4
    assert ours.encode('abcz').ids == plain.encode('abcz').ids
