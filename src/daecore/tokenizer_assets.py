"""Read-only tokenizers shared by text counting and model inputs."""
from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterable
from pathlib import Path
from weakref import WeakValueDictionary, ref

_loaded = WeakValueDictionary()
_lock = threading.Lock()


class Encoding:
    """One text in pieces, as Core returns it. Only what a caller asks for becomes Python objects."""

    __slots__ = ('_after', '_before', '_ids', '_spans')

    def __init__(self, ids: bytes, spans: bytes, before: list[int], after: list[int]):
        self._ids, self._spans, self._before, self._after = ids, spans, before, after

    def __len__(self) -> int:
        return len(self._before) + len(self._ids) // 4 + len(self._after)

    @property
    def ids(self) -> list[int]:
        return [*self._before, *memoryview(self._ids).cast('I'), *self._after]

    @property
    def offsets(self) -> list[tuple[int, int]]:
        """The characters each piece covers. The template's pieces cover none."""
        numbers = memoryview(self._spans).cast('I')
        return [*[(0, 0)] * len(self._before), *zip(numbers[::2], numbers[1::2], strict=True),
                *[(0, 0)] * len(self._after)]

    @property
    def special_tokens_mask(self) -> list[int]:
        return [1] * len(self._before) + [0] * (len(self._ids) // 4) + [1] * len(self._after)

    @property
    def attention_mask(self) -> list[int]:
        return [1] * len(self)


class SearchTokenizer:
    """The search model's tokenizer, in Core. It answers what Daecore asks of a tokenizer from the library.

    It knows no window and fills no rows, because each caller has its own.
    """

    padding = truncation = None

    def __init__(self, tokenizer_json: bytes):
        """Raises ValueError for a file whose rules Core does not follow."""
        from daecore_core import _native

        self._vocabulary = _native.Vocabulary(tokenizer_json)
        start, end, self.fill = self._vocabulary.template
        self._template = [start], [end]

    def num_special_tokens_to_add(self, _is_pair: bool) -> int:
        return 2

    def encode(self, text: str, *, add_special_tokens: bool = True) -> Encoding:
        return Encoding(*self._vocabulary.split(text), *(self._template if add_special_tokens else ([], [])))

    def encode_batch(self, texts: Iterable[str], *, add_special_tokens: bool = True) -> list[Encoding]:
        return [self.encode(text, add_special_tokens=add_special_tokens) for text in texts]

    encode_batch_fast = encode_batch


def load_untruncated_tokenizer(path: Path):
    """The tokenizer of a file and the digest of its bytes. All who hold the same file share one."""
    from daecore import freed_memory

    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with _lock:
        tokenizer = _loaded.get(digest)
        if tokenizer is None:
            tokenizer = _loaded[digest] = _read(raw)
            # Reading a file frees more memory than it keeps.
            freed_memory.give_back()
    return tokenizer, digest


def search_tokenizer(path: Path) -> SearchTokenizer:
    tokenizer, _digest = load_untruncated_tokenizer(path)
    if not isinstance(tokenizer, SearchTokenizer):
        raise ValueError(f'{path} is not the vocabulary of a search model')
    return tokenizer


def _read(raw: bytes):
    try:
        return SearchTokenizer(raw)
    except ValueError:
        pass  # Core follows the rules of the search model alone. The library follows those of every model.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_buffer(raw)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    try:
        ref(tokenizer)
    except TypeError:
        # The 0.22 evaluation binding cannot be weakly referenced. Share its Python owner without copying the vocabulary.
        from tokenizers.implementations import BaseTokenizer

        return BaseTokenizer(tokenizer)
    return tokenizer
