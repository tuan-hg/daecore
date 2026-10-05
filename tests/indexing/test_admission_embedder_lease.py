from types import SimpleNamespace

import pytest

from daecore.retrieval import embedders


class _FakeTokenizer:
    def __init__(self):
        self.truncation = None

    def enable_truncation(self, *, max_length):
        self.truncation = {"max_length": max_length}

    def to_str(self):
        return "{}"

    @classmethod
    def from_str(cls, _payload):
        return cls()

    def no_truncation(self):
        self.truncation = None

    def no_padding(self):
        return None

    @staticmethod
    def encode(text, *, add_special_tokens=False):
        token_ids = list(range(1, len(str(text).split()) + 1))
        if add_special_tokens:
            token_ids = [101, *token_ids, 102]
        return SimpleNamespace(ids=token_ids)

    @staticmethod
    def num_special_tokens_to_add(_is_pair):
        return 2


class _FakeSession:
    def __init__(self, model_id, providers, **options):
        self.model_id = model_id
        self.providers = providers
        self.options = options
        self.model = SimpleNamespace(tokenizer=_FakeTokenizer())
        self.closed = False

    def embed(self, texts, batch_size=None, parallel=None):
        assert not self.closed
        return [("vec", text) for text in texts]

    def close(self):
        self.closed = True


def _lease(monkeypatch):
    made = []

    def _fake_make(providers=None, model_id=None, **options):
        session = _FakeSession(model_id, providers, **options)
        made.append(session)
        return session

    monkeypatch.setattr(embedders, "make_embedder", _fake_make)
    return embedders._BuildEmbedderLease(
        model_id="daecore/embed",
        providers=("WebGpuExecutionProvider",),
    ), made


def test_admission_uses_a_distinct_bounded_cpu_session(monkeypatch) -> None:
    lease, made = _lease(monkeypatch)

    assert list(lease.embed_admission(["a"])) == [("vec", "a")]
    assert lease.admission_live is True
    assert lease.live is False
    assert lease.admission_constructions == 1
    assert made[0].providers == ["CPUExecutionProvider"]
    assert made[0].options["cpu_batch_cap"] == 1
    assert made[0].options["intra_op_threads"] > 0
    assert made[0].model.tokenizer.truncation == {"max_length": 512}

    dense = lease.session()
    assert dense is made[1]
    assert made[1].providers == ["WebGpuExecutionProvider"]
    assert made[1].model.tokenizer.truncation is None


def test_release_admission_does_not_drop_dense_session(monkeypatch) -> None:
    lease, made = _lease(monkeypatch)
    lease.embed_admission(["a"])
    dense = lease.session()

    lease.release_admission()

    assert lease.admission_live is False
    assert lease.session() is dense
    assert made[0].closed and not dense.closed


def test_full_release_drops_both_sessions(monkeypatch) -> None:
    lease, made = _lease(monkeypatch)
    lease.session()
    lease.embed_admission(["a"])

    lease.release()

    assert lease.live is False
    assert lease.admission_live is False
    assert all(session.closed for session in made)
    lease.session()
    assert lease.constructions == 2
    assert len(made) == 3


def test_admission_embedder_refuses_an_unbounded_tokenizer(monkeypatch) -> None:
    monkeypatch.setattr(embedders, "make_embedder", lambda **_kwargs: object())

    with pytest.raises(RuntimeError, match="cloneable tokenizer"):
        embedders.make_admission_embedder(model_id="daecore/embed")
