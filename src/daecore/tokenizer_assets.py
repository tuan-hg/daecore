"""Read-only tokenizer vocabularies shared by text counting and model inputs."""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from weakref import WeakValueDictionary, ref

_untruncated_tokenizers = WeakValueDictionary()
_tokenizer_lock = threading.Lock()


def load_untruncated_tokenizer(path: Path):
    """Reuse an unpadded encoder while a consumer holds these exact artifact bytes."""
    from tokenizers import Tokenizer

    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with _tokenizer_lock:
        tokenizer = _untruncated_tokenizers.get(digest)
        if tokenizer is None:
            tokenizer = Tokenizer.from_buffer(raw)
            tokenizer.no_padding()
            tokenizer.no_truncation()
            try:
                ref(tokenizer)
            except TypeError:
                # The 0.22 evaluation binding cannot be weakly referenced.
                # Share its Python owner without copying the native vocabulary.
                from tokenizers.implementations import BaseTokenizer

                tokenizer = BaseTokenizer(tokenizer)
            _untruncated_tokenizers[digest] = tokenizer
    return tokenizer, digest


def query_tokenizer_for_bundle(bundle: Path, configured):
    """Share the artifact encoder unless FastEmbed added or reconfigured special tokens."""
    from tokenizers import Tokenizer

    tokenizer, _ = load_untruncated_tokenizer(bundle / "tokenizer.json")
    if tokenizer.get_added_tokens_decoder() == configured.get_added_tokens_decoder():
        return tokenizer
    tokenizer = Tokenizer.from_str(configured.to_str())
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer
