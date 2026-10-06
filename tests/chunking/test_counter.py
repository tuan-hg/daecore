from __future__ import annotations

import hashlib

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from daecore.chunking.counter import CompositeTotalTokenCounter


def test_counter_counts_complete_single_passage_and_binds_tokenizer_bytes(tmp_path):
    tokenizer = Tokenizer(
        WordLevel(
            vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    counter = CompositeTotalTokenCounter.from_files({"dense": path})

    assert counter.count_total("hello hello") == 4
    assert counter.count_each("hello") == {"dense": 3}
    assert counter.artifact_sha256 == {"dense": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_counter_identity_ignores_consumer_labels_for_shared_tokenizer(tmp_path):
    tokenizer = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    first = CompositeTotalTokenCounter.from_files({"dense": path})
    second = CompositeTotalTokenCounter.from_files({"dense": path, "reranker": path})

    assert second.count_each("hello") == {"dense": 1, "reranker": 1}
    assert first.identity == second.identity
