"""Read-only tokenizer vocabularies shared by text counting and model inputs."""
from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import sys
import threading
from pathlib import Path
from weakref import WeakValueDictionary, ref

_untruncated_tokenizers = WeakValueDictionary()
_tokenizer_lock = threading.Lock()


def _return_freed_memory() -> None:
    """Give Linux back what this process has freed. Its C library would keep that memory for the process."""
    if not sys.platform.startswith('linux'):
        return
    with contextlib.suppress(OSError, AttributeError):  # another C library, such as musl, has no such call
        trim = ctypes.CDLL(None).malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim(0)


def _reads_whole_file(read):
    """Reading a tokenizer file frees more memory than it keeps, over 200 MiB for the search model."""
    @functools.wraps(read)
    def reader(*args, **kwargs):
        result = read(*args, **kwargs)
        _return_freed_memory()
        return result
    return reader


@_reads_whole_file
def load_untruncated_tokenizer(path: Path):
    """Reuse an unpadded encoder while a consumer holds these exact artifact bytes."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with _tokenizer_lock:
        return _from_artifact(raw, digest), digest


def _remember(tokenizer, digest):
    try:
        ref(tokenizer)
    except TypeError:
        # The 0.22 evaluation binding cannot be weakly referenced.
        # Share its Python owner without copying the native vocabulary.
        from tokenizers.implementations import BaseTokenizer

        tokenizer = BaseTokenizer(tokenizer)
    _untruncated_tokenizers[digest] = tokenizer
    return tokenizer


def _from_artifact(raw, digest):
    from tokenizers import Tokenizer

    tokenizer = _untruncated_tokenizers.get(digest)
    if tokenizer is not None:
        return tokenizer
    tokenizer = Tokenizer.from_buffer(raw)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return _remember(tokenizer, digest)


def _query_view(configured, expected_digest):
    """Keep the native vocabulary, giving queries their own length and padding policy."""
    from tokenizers import Tokenizer

    # The native serialization omits this run-time switch. A freshly loaded
    # artifact treats special tokens as such, so do not copy a changed switch.
    if getattr(configured, 'encode_special_tokens', None) is not False:
        return None
    try:
        view = Tokenizer(configured.model)
        for field in ('normalizer', 'pre_tokenizer', 'post_processor', 'decoder'):
            value = getattr(configured, field)
            if value is not None:
                setattr(view, field, value)
        view.add_tokens([token for _, token in sorted(configured.get_added_tokens_decoder().items())])
    except (AttributeError, TypeError, ValueError):
        return None
    # Check the complete pipeline, including token IDs, special-token flags and
    # post-processing, before letting this view supply counts for the disk file.
    if hashlib.sha256(view.to_str().encode('utf-8')).hexdigest() == expected_digest:
        return view
    return None


@_reads_whole_file
def query_tokenizer_for_bundle(bundle: Path, configured, *, verified_view: tuple[str, str] | None = None):
    """The vocabulary for queries, shared with every counter of the same file, and never the caller's own reader."""
    raw = (bundle / "tokenizer.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if verified_view is not None and digest == verified_view[0]:
        view = _query_view(configured, verified_view[1])
        if view is not None:
            with _tokenizer_lock:
                existing = _untruncated_tokenizers.get(digest)
                if existing is None:
                    return _remember(view, digest)
                # A counter or another session loaded first. Only the private,
                # not-yet-published passage encoder may change its model handle.
                configured.model = existing.model
                return existing

    with _tokenizer_lock:
        return _from_artifact(raw, digest)
