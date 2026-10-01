from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

from daecore.inference.admission_teacher import AdmissionTeacherEmbedder
from daecore.retrieval import embedders


@dataclass(frozen=True)
class _Encoding:
    ids: list[int]


class _Tokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = True):
        ids = [int(part) for part in text.split() if part.isdigit()]
        if add_special_tokens:
            ids = [900] + ids + [901]
        return _Encoding(ids)

    def decode(self, ids, *, skip_special_tokens: bool = True):
        return " ".join(str(value) for value in ids)

    def num_special_tokens_to_add(self, _is_pair: bool) -> int:
        return 2


class _Inner:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int]] = []

    def embed(self, texts, *, batch_size: int, parallel=None):
        materialized = list(texts)
        self.calls.append((materialized, batch_size))
        for text in materialized:
            yield [float(len(text.split()))]


def test_teacher_compacts_the_full_sample_inside_the_model_window():
    inner = _Inner()
    teacher = AdmissionTeacherEmbedder(
        inner,
        tokenizer=_Tokenizer(),
        max_tokens=12,
        separator_text="",
    )

    vectors = list(teacher.embed([" ".join(str(value) for value in range(30))]))

    prepared = inner.calls[0][0][0]
    prepared_ids = [int(value) for value in prepared.split()]
    assert vectors == [[10.0]]
    assert len(prepared_ids) == 10
    assert prepared_ids[:5] == [0, 1, 2, 3, 4]
    assert any(value in prepared_ids for value in range(13, 18))
    assert prepared_ids[-3:] == [27, 28, 29]


def test_teacher_forces_one_sample_per_forward_pass():
    inner = _Inner()
    teacher = AdmissionTeacherEmbedder(
        inner,
        tokenizer=_Tokenizer(),
        max_tokens=12,
        separator_text="",
    )

    list(teacher.embed(["1 2", "3 4", "5 6"], batch_size=99))

    assert inner.calls == [(["1 2", "3 4", "5 6"], 1)]


def test_prefix_free_admission_scans_the_full_sample_once():
    original = ' '.join(str(value) for value in range(10_000))
    calls = []

    class CountingTokenizer(_Tokenizer):
        def encode(self, text, *, add_special_tokens=True):
            calls.append(text)
            return super().encode(text, add_special_tokens=add_special_tokens)

    teacher = AdmissionTeacherEmbedder(_Inner(), tokenizer=CountingTokenizer(), max_tokens=12, separator_text='')
    prepared = teacher._prepare(original)
    assert calls.count(original) == 1
    assert len(_Tokenizer().encode(prepared).ids) == 12
    assert prepared.split()[:5] == ['0', '1', '2', '3', '4']
    assert prepared.split()[-3:] == ['9997', '9998', '9999']


class _ExpandingTokenizer(_Tokenizer):
    def encode(self, text: str, *, add_special_tokens: bool = True):
        ids = list(range(len(text.split())))
        if add_special_tokens:
            ids = [900] + ids + [901]
        return _Encoding(ids)

    def decode(self, ids, *, skip_special_tokens: bool = True):
        return " ".join(f"v{value} extra" for value in ids)


def test_teacher_verifies_decode_reencode_stays_inside_the_budget():
    inner = _Inner()
    tokenizer = _ExpandingTokenizer()
    teacher = AdmissionTeacherEmbedder(
        inner,
        tokenizer=tokenizer,
        max_tokens=12,
        separator_text="",
    )

    list(teacher.embed([" ".join(str(value) for value in range(30))]))

    prepared = inner.calls[0][0][0]
    assert len(tokenizer.encode(prepared).ids) <= 12
    assert "v29" in prepared


class _CloneableTokenizer(_Tokenizer):
    def __init__(self, max_length: int | None = None) -> None:
        self.max_length = max_length

    @property
    def truncation(self):
        return (
            None
            if self.max_length is None
            else {"max_length": self.max_length}
        )

    def encode(self, text: str, *, add_special_tokens: bool = True):
        ids = [int(part) for part in text.split() if part.isdigit()]
        if add_special_tokens:
            ids = [900] + ids + [901]
        if self.max_length is not None:
            ids = ids[:self.max_length]
        return _Encoding(ids)

    def enable_truncation(self, *, max_length: int) -> None:
        self.max_length = max_length

    def no_truncation(self) -> None:
        self.max_length = None

    def no_padding(self) -> None:
        pass

    def to_str(self) -> str:
        return json.dumps({"max_length": self.max_length})

    @classmethod
    def from_str(cls, payload: str):
        return cls(json.loads(payload)["max_length"])


def test_admission_factory_compacts_with_an_uncapped_tokenizer(monkeypatch):
    tokenizer = _CloneableTokenizer()
    inner = _Inner()
    inner.model = SimpleNamespace(tokenizer=tokenizer)
    monkeypatch.setattr(embedders, "make_embedder", lambda **_kwargs: inner)

    teacher = embedders.make_admission_embedder(model_id="test/model")
    list(teacher.embed([
        " ".join(str(value) for value in range(1_000))
    ]))

    prepared = inner.calls[0][0][0]
    assert teacher._tokenizer is not tokenizer
    assert teacher._tokenizer.truncation is None
    assert tokenizer.truncation == {"max_length": 512}
    assert "999" in prepared.split()
