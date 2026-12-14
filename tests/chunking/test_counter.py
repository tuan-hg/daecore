from __future__ import annotations

import gc
import hashlib
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel, WordPiece
from tokenizers.pre_tokenizers import ByteLevel, Whitespace, WhitespaceSplit
from tokenizers.processors import ByteLevel as TrimByteOffsets
from tokenizers.processors import TemplateProcessing

from daecore.chunking.counter import CompositeTotalTokenCounter
from daecore.tokenizer_assets import load_untruncated_tokenizer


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


@pytest.mark.parametrize('legacy', [False, True], ids=['native', 'without-weakrefs'])
def test_consumers_share_one_parse_until_the_bytes_change_or_the_last_owner_leaves(tmp_path, monkeypatch, legacy):
    if legacy:
        import tokenizers

        # Exercise the 0.22 binding's lifetime on CI's newer wheel. Keep the
        # real parser, vocabulary and encoding methods behind a slotted owner.
        class LegacyTokenizer:
            __slots__ = ('native',)

            @classmethod
            def from_buffer(cls, raw):
                instance = cls()
                instance.native = Tokenizer.from_buffer(raw)
                return instance

            def __getattr__(self, name):
                return getattr(self.native, name)

        monkeypatch.setattr(tokenizers, 'Tokenizer', LegacyTokenizer)

    path = tmp_path / 'tokenizer.json'
    _word_tokenizer(Whitespace()).save(str(path))
    with ThreadPoolExecutor(max_workers=4) as pool:
        parsed = list(pool.map(load_untruncated_tokenizer, [path] * 4))
    encoder, digest = parsed.pop()
    assert all(other is encoder and identity == digest for other, identity in parsed)
    reference = weakref.ref(encoder)
    counter = CompositeTotalTokenCounter.from_files({'retrieval': path})
    del encoder, parsed
    assert reference() is not None
    assert counter.count_total('a,b') == 3
    texts = ['a,b', 'café 水', '']
    parallel = counter.measure_batch(texts, offset_tokenizer='retrieval')
    assert parallel.totals == (3, 2, 0)
    assert counter.measure_batch(texts, offset_tokenizer='retrieval', parallel=False) == parallel
    _word_tokenizer(WhitespaceSplit()).save(str(path))
    new, new_digest = load_untruncated_tokenizer(path)
    assert new_digest != digest and new is not reference()
    assert len(new.encode('a,b')) == 1
    del counter
    gc.collect()
    assert reference() is None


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
    assert counter.measure_batch(texts, offset_tokenizer="words", parallel=False) == measured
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
    punctuation.calls.clear()
    words.calls.clear()
    assert counter.measure_batch(texts, offset_tokenizer="alias", parallel=False) == batch
    assert punctuation.calls == words.calls == [((text,), True) for text in texts]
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


def test_counter_names_offset_tokenizer_by_smallest_artifact_digest(tmp_path):
    first = _word_tokenizer(WhitespaceSplit())
    second = _word_tokenizer(Whitespace())
    counter = CompositeTotalTokenCounter(
        encoders={"retrieval": first, "reranker": second},
        artifact_sha256={"retrieval": "b", "reranker": "a"},
    )
    swapped = CompositeTotalTokenCounter(
        encoders={"retrieval": first, "reranker": second},
        artifact_sha256={"retrieval": "a", "reranker": "b"},
    )
    assert counter.offset_tokenizer == "reranker"
    assert swapped.offset_tokenizer == "retrieval"

    tied_one = CompositeTotalTokenCounter(
        encoders={"z": first, "a": first},
        artifact_sha256={"z": "same", "a": "same"},
    )
    tied_two = CompositeTotalTokenCounter(
        encoders={"a": first, "z": first},
        artifact_sha256={"a": "same", "z": "same"},
    )
    assert tied_one.offset_tokenizer == tied_two.offset_tokenizer == "a"

    paths = {}
    for name, tok in (("retrieval", first), ("reranker", second)):
        path = tmp_path / f"{name}.json"
        tok.save(str(path))
        paths[name] = path
    from_disk = CompositeTotalTokenCounter.from_files(paths)
    expected = min(from_disk.artifact_sha256, key=lambda n: (from_disk.artifact_sha256[n], n))
    assert from_disk.offset_tokenizer == expected


def test_every_packer_uses_the_counters_offset_tokenizer():
    from tokenizers.pre_tokenizers import Split

    from daecore.chunking.import_packer import pack_import
    from daecore.chunking.packer import pack_text
    from daecore.chunking.record_packer import pack_records
    from daecore.documents.import_markdown import read_import_markdown
    from daecore.documents.json_reader import read_json
    from daecore.documents.markdown_reader import read_markdown
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES

    chars = Tokenizer(WordLevel(vocab={"?": 0}, unk_token="?"))
    chars.pre_tokenizer = Split("", behavior="isolated")
    words = _word_tokenizer(Whitespace())
    encoders = {"alpha": chars, "beta": words}

    class RecordingCounter(CompositeTotalTokenCounter):
        def __init__(self, *, artifact_sha256, forced_offset=None):
            super().__init__(encoders=encoders, artifact_sha256=artifact_sha256)
            self._forced_offset = forced_offset
            self.offset_calls = []

        @property
        def offset_tokenizer(self) -> str:
            if self._forced_offset is not None:
                return self._forced_offset
            return super().offset_tokenizer

        def measure_batch(self, texts, *, offset_tokenizer=None, parallel=True):
            if offset_tokenizer is not None:
                self.offset_calls.append(offset_tokenizer)
            return super().measure_batch(texts, offset_tokenizer=offset_tokenizer, parallel=parallel)

    prose_body = b"# Heading\n\n" + b"alpha beta gamma " * 12
    markdown_reader = read_markdown(prose_body, "guide.md")
    json_reader = read_json(b'{"body":"' + b"alpha beta gamma " * 12 + b'"}', "rows.jsonl")
    import_doc = read_import_markdown(prose_body, "MEMORY.md")

    def run_all(counter):
        observed = {}
        for label, action in (
            ("text", lambda: pack_text(
                markdown_reader, counter=counter, max_total_tokens=24,
                workspace_id="ws", source_path="guide.md",
            )),
            ("records", lambda: pack_records(
                json_reader, counter=counter, max_total_tokens=24,
                workspace_id="ws", source_path="rows.jsonl",
            )),
            ("import", lambda: pack_import(
                import_doc, counter=counter, max_total_tokens=24,
                member_byte_limit=MAX_MEMORY_CONTENT_BYTES,
            )),
        ):
            counter.offset_calls.clear()
            action()
            assert counter.offset_calls, f"{label} did not request offsets"
            observed[label] = set(counter.offset_calls)
        return observed

    first = RecordingCounter(artifact_sha256={"alpha": "111", "beta": "222"})
    assert first.offset_tokenizer == "alpha"
    assert run_all(first) == {
        "text": {"alpha"},
        "records": {"alpha"},
        "import": {"alpha"},
    }

    second = RecordingCounter(artifact_sha256={"alpha": "222", "beta": "111"})
    assert second.offset_tokenizer == "beta"
    assert run_all(second) == {
        "text": {"beta"},
        "records": {"beta"},
        "import": {"beta"},
    }

    # Prove every packer reads counter.offset_tokenizer rather than recomputing from digests.
    overridden = RecordingCounter(artifact_sha256={"alpha": "111", "beta": "222"}, forced_offset="beta")
    assert run_all(overridden) == {
        "text": {"beta"},
        "records": {"beta"},
        "import": {"beta"},
    }

    # The packers no longer accept a caller-supplied offset_tokenizer argument.
    with pytest.raises(TypeError):
        pack_text(markdown_reader, counter=first, offset_tokenizer="alpha", max_total_tokens=24,
                  workspace_id="ws", source_path="guide.md")
    with pytest.raises(TypeError):
        pack_records(json_reader, counter=first, offset_tokenizer="alpha", max_total_tokens=24,
                     workspace_id="ws", source_path="rows.jsonl")
    with pytest.raises(TypeError):
        pack_import(import_doc, counter=first, offset_tokenizer="alpha", max_total_tokens=24,
                    member_byte_limit=MAX_MEMORY_CONTENT_BYTES)
