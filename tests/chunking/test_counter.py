from __future__ import annotations

import hashlib

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel, WordPiece
from tokenizers.pre_tokenizers import ByteLevel, Whitespace, WhitespaceSplit
from tokenizers.processors import ByteLevel as TrimByteOffsets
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
    artifact = hashlib.sha256(path.read_bytes()).hexdigest()
    # Stored geometry uses this exact identity material for either set of labels.
    stored_material = f'{{"tokenizer_artifacts":["{artifact}"]}}'.encode()
    assert first.identity == hashlib.sha256(stored_material).hexdigest()


def _word_tokenizer(splitter, *, framed=False):
    tok = Tokenizer(WordLevel(vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = splitter
    if framed:
        tok.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    return tok


def test_batch_totals_count_each_complete_text_with_every_tokenizer(tmp_path):
    paths = {}
    for name, tok in (
        ("words", _word_tokenizer(WhitespaceSplit(), framed=True)),
        ("punctuation", _word_tokenizer(Whitespace())),
    ):
        paths[name] = tmp_path / f"{name}.json"
        tok.save(str(paths[name]))
    counter = CompositeTotalTokenCounter.from_files(paths)
    texts = ["", "a,b,c,d", " café 👩🏽‍🚀 水 ", "  \r\n", "a,b,c,d", "界 " * 20_000]

    measured = counter.measure_batch(texts)

    # Template tokens win for the empty/long inputs; punctuation wins for the comma-separated one.
    assert measured.totals[:2] == (2, 7)
    assert measured.totals[-1] == 20_002
    assert measured.totals == tuple(counter.count_total(text) for text in texts)
    assert measured.offsets is None
    assert counter.measure_batch([]).totals == ()


@pytest.mark.parametrize("length", [None, 5])
def test_batch_padding_keeps_the_length_each_text_would_have_alone(length):
    tok = _word_tokenizer(WhitespaceSplit())
    tok.enable_padding(length=length, pad_to_multiple_of=4, direction="left")
    counter = CompositeTotalTokenCounter(encoders={"words": tok}, artifact_sha256={"words": "digest"})
    texts = ["", "a", "a b c d e f g h i"]
    measured = counter.measure_batch(texts, offset_tokenizer="words")
    assert measured.totals == tuple(counter.count_total(text) for text in texts)
    assert measured.offsets[1].spans == ((0, 1),)
    assert measured.offsets[1].special_tokens == 0


def test_proposals_reuse_the_named_encoders_original_character_offsets():
    class ObservedTokenizer:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer
            self.calls = []

        def encode_batch(self, texts, *, add_special_tokens):
            self.calls.append((tuple(texts), add_special_tokens))
            return self.tokenizer.encode_batch(texts, add_special_tokens=add_special_tokens)

    words = ObservedTokenizer(_word_tokenizer(WhitespaceSplit(), framed=True))
    punctuation = ObservedTokenizer(_word_tokenizer(Whitespace()))
    counter = CompositeTotalTokenCounter(
        encoders={"first": punctuation, "words": words, "alias": words},
        artifact_sha256={"first": "p", "words": "w", "alias": "w"},
    )
    texts = ["  café 猫 🦊  ", "", "  ", "a,b,c"]
    batch = counter.measure_batch(texts, offset_tokenizer="alias")
    placed, empty, spaces, comma = batch.offsets
    assert batch.totals == (5, 2, 2, 5)
    assert placed.tokenizer == "alias" and placed.special_tokens == 2
    assert placed.spans == ((2, 6), (7, 8), (9, 10))
    assert comma.spans == ((0, 5),)
    assert placed.propose_prefix(2) is None
    assert placed.propose_prefix(3) == 6
    assert placed.propose_prefix(3, start=6) == 8
    assert placed.propose_prefix(3, start=8) == len(texts[0])
    assert placed.propose_prefix(5) == len(texts[0])
    assert placed.propose_prefix(5, start=len(texts[0])) is None
    assert empty.propose_prefix(5) is None
    assert spaces.propose_prefix(1) is None and spaces.propose_prefix(2) == 2
    assert counter.measure_batch([], offset_tokenizer="words").offsets == ()
    assert punctuation.calls == words.calls == [(tuple(texts), True)]
    with pytest.raises(ValueError, match="tokenizer"):
        counter.measure_batch(texts, offset_tokenizer="missing")


def test_cut_proposals_keep_a_character_whose_bytes_span_several_tokens():
    vocab = {piece: i for i, piece in enumerate(ByteLevel.alphabet())}
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    counter = CompositeTotalTokenCounter(encoders={"bytes": tok}, artifact_sha256={"bytes": "b"})
    text = "🦊a"
    offsets, = counter.measure_batch([text], offset_tokenizer="bytes").offsets
    assert offsets.spans == ((0, 1), (0, 1), (0, 1), (0, 1), (1, 2))
    cut = offsets.propose_prefix(1)
    assert cut == 1 and offsets.propose_prefix(1, start=cut) == 2
    assert counter.measure_batch([text[:cut], text[cut:]]).totals == (4, 1)


def test_first_trimmed_byte_token_can_end_at_character_zero():
    tok = Tokenizer(BPE(vocab={p: i for i, p in enumerate(ByteLevel.alphabet())}, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.post_processor = TrimByteOffsets(trim_offsets=True)
    counter = CompositeTotalTokenCounter(encoders={'bytes': tok}, artifact_sha256={'bytes': 'b'})
    offsets, = counter.measure_batch([' x'], offset_tokenizer='bytes').offsets
    assert offsets.spans == ((0, 0), (1, 2))
    assert offsets.propose_prefix(1) is None
    assert offsets.propose_prefix(2) == 2


def test_a_rejected_offset_proposal_can_have_a_longer_prefix_that_fits():
    # In the complete word the proposer sees abc|de. In isolation abc uses
    # three content tokens for the verifier, while abcd uses only one.
    encoders = {}
    for name, pieces in (("proposer", ["abc", "##de"]), ("verifier", ["a", "##b", "##c", "abcd", "##e"])):
        vocab = {piece: i for i, piece in enumerate(["[UNK]", "[CLS]", "[SEP]", *pieces])}
        tok = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = WhitespaceSplit()
        tok.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
        encoders[name] = tok
    counter = CompositeTotalTokenCounter(encoders=encoders, artifact_sha256={"proposer": "p", "verifier": "v"})
    text = "abcde"
    batch = counter.measure_batch([text], offset_tokenizer="proposer")
    cut = batch.offsets[0].propose_prefix(3)
    assert cut == 3
    assert counter.count_each(text[:cut]) == {"proposer": 3, "verifier": 5}
    # Adding a heading makes even the longer, otherwise admissible piece overflow.
    candidates = [text[:cut], text[:cut + 1], "abc\n" + text[:cut + 1]]
    verified = counter.measure_batch(candidates)
    assert verified.totals == (5, 3, 6)
    assert [piece for piece, total in zip(candidates, verified.totals, strict=True) if total <= 3] == ["abcd"]
