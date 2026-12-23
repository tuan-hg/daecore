"""Consumers receive only a companion with the supported shared contracts."""
import random
from types import ModuleType

import numpy as np
import pytest

from daecore.storage import native
from tests._helpers.search_vocabulary import SPACE, random_merges, write_vocabulary


def test_load_returns_the_companion_without_wrapping_its_interface():
    module = native.load()
    assert isinstance(module, ModuleType)
    assert native.load() is module


@pytest.mark.parametrize(('attribute', 'value', 'message'), [
    ('BLOCK_ROWS', 32768, 'keyword block geometry'),
    ('SWEEP_THREADS_MAX', 32, 'sign-code kernel'),
    ('SWEEP_THREADS_MAX', None, 'sign-code kernel'),
])
def test_load_refuses_incompatible_or_incomplete_companions(monkeypatch, attribute, value, message):
    # Exercise the published loader against altered public companion exports.
    module = native.load()
    if value is None:
        monkeypatch.delattr(module, attribute)
    else:
        monkeypatch.setattr(module, attribute, value)
    with pytest.raises(RuntimeError, match=message):
        native.load()


@pytest.mark.parametrize('seed', range(8))
def test_the_vocabulary_splits_every_text_as_the_library_does(tmp_path, seed):
    from tokenizers import Tokenizer

    if not hasattr(native.load(), 'Vocabulary'):
        pytest.skip('the published Core cannot read a vocabulary yet')
    draw, letters, path = random.Random(seed), f'abc\u00e9\n{SPACE}', tmp_path / 'tokenizer.json'
    added = ('\n\n', '\n\n\n', '<ab>', '<abc>', f'{SPACE}{SPACE}')
    ids = write_vocabulary(path, random_merges(draw, letters, 150), letters=letters, added=added)
    ours, library = native.load().Vocabulary(path.read_bytes()), Tokenizer.from_file(str(path))
    library.no_padding()
    assert ours.template == (ids['<bos>'], ids['<eos>'], ids['<pad>'])
    unknown = ('x', '\u4e2d', '\U0001f600', '\u0301', '\x00')
    for _ in range(300):
        parts = draw.choices([*letters, ' ', *unknown, *added, '<eos>'], [*[9] * (len(letters) + 1), *[1] * 11], k=draw.randrange(60))
        text = ''.join(parts)
        expected = library.encode(text, add_special_tokens=False)
        pieces, spans = (np.frombuffer(part, np.uint32) for part in ours.split(text))
        assert pieces.tolist() == expected.ids, ascii(text)
        assert [tuple(span) for span in spans.reshape(-1, 2).tolist()] == expected.offsets, ascii(text)
