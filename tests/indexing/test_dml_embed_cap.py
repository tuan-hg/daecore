"""Regression: the DirectML embed batch cap must scale DOWN with sequence length.

Root cause of a ~1hr/13k-chunk ingest: the embed window went 512->1024
(`DENSE_SEQUENCE_BUDGET`) but the 8GB DirectML batch cap stayed at its
seq-512-calibrated value of 16. Attention memory (batch x seq x seq) grows with
seq, so batch-16 at seq-1024 overflows 8GB VRAM and DirectML spills nodes back
to CPU (~3-8x slower, measured slower than pure CPU). The measured-safe/fast cap
at seq-1024 on 8GB is ~8. These tests pin the seq-aware scaling.
"""
import pytest

import daecore.retrieval.indexer as ix


def test_seq_512_is_the_calibration_base():
    # At the calibration seq the VRAM tiers are the measured-safe values, unscaled.
    assert ix._auto_dml_embed_cap(8.0, seq_len=512) == 16   # 8GB / floor
    assert ix._auto_dml_embed_cap(12.0, seq_len=512) == 24
    assert ix._auto_dml_embed_cap(16.0, seq_len=512) == 32
    assert ix._auto_dml_embed_cap(24.0, seq_len=512) == 48


def test_scales_down_at_seq_1024_the_regression():
    # THE bug: 8GB @ 1024 must NOT stay 16 (spills). Linear scale -> validated 8.
    assert ix._auto_dml_embed_cap(8.0, seq_len=1024) == 8
    assert ix._auto_dml_embed_cap(12.0, seq_len=1024) == 12
    assert ix._auto_dml_embed_cap(16.0, seq_len=1024) == 16
    assert ix._auto_dml_embed_cap(24.0, seq_len=1024) == 24


def test_monotonic_non_increasing_in_seq_and_never_zero():
    caps = [ix._auto_dml_embed_cap(8.0, seq_len=s) for s in (512, 768, 1024, 1536, 2048)]
    assert caps == sorted(caps, reverse=True)
    assert all(c >= 1 for c in caps)  # a 0 cap would silently DISABLE the guard


def test_never_inflates_above_base_for_short_seq():
    # A shorter window keeps the measured-safe ceiling — never scale UP past base.
    assert ix._auto_dml_embed_cap(8.0, seq_len=256) == 16
    assert ix._auto_dml_embed_cap(8.0, seq_len=128) == 16


def test_backcompat_no_seq_and_unknown_vram():
    assert ix._auto_dml_embed_cap(8.0) == 16              # no seq_len -> base (back-compat)
    assert ix._auto_dml_embed_cap(None, seq_len=1024) == 8   # unknown VRAM -> floor, then scaled
    assert ix._auto_dml_embed_cap(None, seq_len=512) == 16


def test_maybe_cap_threads_embedder_seq_len(monkeypatch):
    """The cap must be resolved with the EMBEDDER's real sequence window, and the
    DML wrapper only applied on DML providers."""
    captured = {}

    def fake_resolve(seq_len=None):
        captured['seq_len'] = seq_len
        return 8

    monkeypatch.setattr(ix, '_resolve_dml_embed_cap', fake_resolve)

    class _Dummy:
        def embed(self, *a, **k):
            return iter(())

    wrapped = ix._maybe_cap_dml_batch(
        _Dummy(), ['DmlExecutionProvider', 'CPUExecutionProvider'],
        model_id='Alibaba-NLP/gte-modernbert-base',
    )
    # gte-modernbert runs at DENSE_SEQUENCE_BUDGET (1024) -> that seq drives the cap.
    assert captured['seq_len'] == 1024
    assert isinstance(wrapped, ix._DmlBatchCapEmbedder)
    assert wrapped._cap == 8

    # CPU-only path is never wrapped and never probes the cap.
    captured.clear()
    same = ix._maybe_cap_dml_batch(
        _Dummy(), ['CPUExecutionProvider'],
        model_id='Alibaba-NLP/gte-modernbert-base',
    )
    assert same.__class__ is _Dummy
    assert 'seq_len' not in captured


def test_cpu_embedder_is_capped_before_the_first_forward_pass():
    """A CPU-only bulk embed must not inherit the accelerator-sized batch.

    The 1024-token default model exhausted a 16 GiB host when its first CPU
    forward received the normal batch of 64.  The wrapper must lower the batch
    before delegating, while preserving the result order.
    """
    inner = _RecordingInner()
    wrapped = ix._maybe_cap_cpu_batch(
        inner,
        ['CPUExecutionProvider'],
        model_id='Alibaba-NLP/gte-modernbert-base',
    )
    texts = [f'row-{index}' for index in range(12)]

    assert list(wrapped.embed(texts, batch_size=64)) == texts
    assert inner.calls == [(texts, 4)]
    assert inner.input_roles == ['passage']


def test_cpu_cap_is_sequence_aware_and_does_not_touch_accelerators():
    assert ix._auto_cpu_embed_cap(seq_len=512) == 8
    assert ix._auto_cpu_embed_cap(seq_len=1024) == 4
    assert ix._auto_cpu_embed_cap(seq_len=2048) == 2

    inner = _RecordingInner()
    same = ix._maybe_cap_cpu_batch(
        inner,
        ['DmlExecutionProvider', 'CPUExecutionProvider'],
        model_id='Alibaba-NLP/gte-modernbert-base',
    )
    assert same is inner


def test_explicit_env_override_is_absolute_not_seq_scaled(monkeypatch):
    # A power user's DAECORE_DML_EMBED_BATCH pin wins unconditionally (no VRAM probe,
    # no seq scaling). Disabled (<0) yields 0 = "no cap".
    monkeypatch.setattr(ix.envconf, 'get', lambda k: '20' if k == 'DAECORE_DML_EMBED_BATCH' else '')
    assert ix._resolve_dml_embed_cap(seq_len=1024) == 20
    monkeypatch.setattr(ix.envconf, 'get', lambda k: '-1' if k == 'DAECORE_DML_EMBED_BATCH' else '')
    assert ix._resolve_dml_embed_cap(seq_len=1024) == 0


# ---- adaptive mode: length-grouped batching with per-group caps ----

class _RecordingInner:
    """Fake embedder: records every inner call, 'embeds' each text as itself
    so order restoration is a plain equality check."""

    def __init__(self):
        self.calls = []
        self.input_roles = []

    def embed(self, texts, batch_size=64, parallel=None, *, input_role='passage'):
        self.calls.append((list(texts), batch_size))
        self.input_roles.append(input_role)
        return iter(list(texts))


def _adaptive(inner, vram=8.0, seq_len=1024):
    return ix._DmlBatchCapEmbedder(
        inner, ix._auto_dml_embed_cap(vram, seq_len=seq_len), seq_len=seq_len,
        cap_for_seq=lambda s: ix._auto_dml_embed_cap(vram, seq_len=s),
    )


def _mixed_texts(n=24):
    # Every 6th text is long (3300+ chars -> est clamps to the 1024 window);
    # the rest are short (~85 chars -> est well under seq-512). All unique so
    # order restoration is a true permutation check.
    return [
        f'L{i} ' + 'more ' * 660 if i % 6 == 5 else f's{i} ' + 'and ' * 20
        for i in range(n)
    ]


@pytest.mark.parametrize('input_role', ['query', 'passage'])
def test_adaptive_scatters_results_back_to_input_order(input_role):
    inner = _RecordingInner()
    out = list(_adaptive(inner).embed(_mixed_texts(), batch_size=64, input_role=input_role))
    assert out == _mixed_texts()
    assert inner.input_roles == [input_role] * len(inner.calls)


def test_adaptive_sizes_each_group_for_its_own_longest_text():
    inner = _RecordingInner()
    list(_adaptive(inner).embed(_mixed_texts(), batch_size=64))
    sizes = [len(c) for c, _ in inner.calls]
    # Length-descending: the 4 long texts (cap 8 at seq-1024 on 8GB) lead the
    # first group, which back-fills with shorts; the remaining 16 shorts run
    # at the seq-512 base cap of 16.
    assert sizes == [8, 16]
    assert all(bs == len(c) for c, bs in inner.calls)  # one forward per group
    assert sum(len(t) > 1000 for t in inner.calls[0][0]) == 4


def test_adaptive_windows_bound_reordering_and_preserve_order(monkeypatch):
    monkeypatch.setattr(ix, '_DML_ADAPT_WINDOW', 32)
    inner = _RecordingInner()
    texts = [f's{i} ' + 'and ' * 20 for i in range(80)]
    out = list(_adaptive(inner).embed(texts, batch_size=64))
    assert out == texts
    sizes = [len(c) for c, _ in inner.calls]
    assert sum(sizes) == 80
    assert max(sizes) <= 16  # groups never exceed the base cap


def test_adaptive_respects_caller_batch_size_ceiling():
    inner = _RecordingInner()
    list(_adaptive(inner).embed(_mixed_texts(), batch_size=5))
    assert all(len(c) <= 5 for c, _ in inner.calls)


def test_adaptive_empty_input_yields_nothing():
    inner = _RecordingInner()
    assert list(_adaptive(inner).embed([])) == []
    assert inner.calls == []


def test_fixed_mode_delegates_once_without_reordering():
    inner = _RecordingInner()
    wrapped = ix._DmlBatchCapEmbedder(inner, 8)  # no cap_for_seq -> fixed
    texts = ['bb' * 50, 'a', 'ccc' * 400]
    out = list(wrapped.embed(texts, batch_size=64))
    assert out == texts
    assert inner.calls == [(texts, 8)]


# ---- padding quantization gate for the adaptive mode ----

class _FakeTokenizer:
    def __init__(self, padding):
        self.padding = padding
        self.enabled = None

    def enable_padding(self, **kw):
        self.enabled = kw


class _TokBearer:
    """Mimics fastembed's TextEmbedding -> OnnxTextModel.tokenizer path."""

    def __init__(self, tok):
        self.model = type('M', (), {'tokenizer': tok})()


def test_quantize_padding_snaps_longest_in_batch_to_multiple():
    tok = _FakeTokenizer({
        'direction': 'right', 'pad_id': 7, 'pad_type_id': 0,
        'pad_token': '<pad>', 'length': None, 'pad_to_multiple_of': None,
    })
    assert ix._quantize_embedder_padding(_TokBearer(tok)) is True
    assert tok.enabled['pad_to_multiple_of'] == 64
    assert tok.enabled['pad_id'] == 7
    assert tok.enabled['pad_token'] == '<pad>'


def test_quantize_padding_refuses_fixed_length_padding():
    # Fixed-length padding means every batch is already seq_max: grouping by
    # content length would size batches too big for their true (padded) cost.
    tok = _FakeTokenizer({'pad_id': 0, 'pad_token': '[PAD]', 'length': 512})
    assert ix._quantize_embedder_padding(_TokBearer(tok)) is False
    assert tok.enabled is None


def test_quantize_padding_refuses_disabled_or_missing_tokenizer():
    assert ix._quantize_embedder_padding(_TokBearer(_FakeTokenizer(None))) is False

    class Bare:
        pass

    assert ix._quantize_embedder_padding(Bare()) is False


# ---- _maybe_cap_dml_batch mode selection ----

def _quantizable_inner():
    return _TokBearer(_FakeTokenizer(
        {'direction': 'right', 'pad_id': 0, 'pad_type_id': 0,
         'pad_token': '[PAD]', 'length': None, 'pad_to_multiple_of': None},
    ))


def test_maybe_cap_auto_goes_adaptive_when_padding_quantizable(monkeypatch):
    real_get = ix.envconf.get
    monkeypatch.setattr(ix, '_resolve_dml_embed_cap', lambda seq_len=None: 8)
    monkeypatch.setattr(
        ix.envconf, 'get',
        lambda k: '0' if k == 'DAECORE_DML_EMBED_BATCH' else real_get(k),
    )
    inner = _quantizable_inner()
    wrapped = ix._maybe_cap_dml_batch(
        inner, ['DmlExecutionProvider', 'CPUExecutionProvider'],
        model_id='Alibaba-NLP/gte-modernbert-base',
    )
    assert isinstance(wrapped, ix._DmlBatchCapEmbedder)
    assert wrapped._cap == 8
    assert wrapped._cap_for_seq is not None
    assert inner.model.tokenizer.enabled['pad_to_multiple_of'] == 64


def test_maybe_cap_auto_falls_back_to_fixed_when_not_quantizable(monkeypatch):
    real_get = ix.envconf.get
    monkeypatch.setattr(ix, '_resolve_dml_embed_cap', lambda seq_len=None: 8)
    monkeypatch.setattr(
        ix.envconf, 'get',
        lambda k: '0' if k == 'DAECORE_DML_EMBED_BATCH' else real_get(k),
    )

    class Bare:
        pass

    wrapped = ix._maybe_cap_dml_batch(
        Bare(), ['DmlExecutionProvider'],
        model_id='Alibaba-NLP/gte-modernbert-base',
    )
    assert isinstance(wrapped, ix._DmlBatchCapEmbedder)
    assert wrapped._cap_for_seq is None  # fixed clamp: no reordering possible


def test_maybe_cap_explicit_pin_stays_fixed_and_skips_quantization(monkeypatch):
    real_get = ix.envconf.get
    monkeypatch.setattr(
        ix.envconf, 'get',
        lambda k: '20' if k == 'DAECORE_DML_EMBED_BATCH' else real_get(k),
    )
    inner = _quantizable_inner()
    wrapped = ix._maybe_cap_dml_batch(
        inner, ['DmlExecutionProvider'],
        model_id='Alibaba-NLP/gte-modernbert-base',
    )
    assert wrapped._cap == 20
    assert wrapped._cap_for_seq is None
    assert inner.model.tokenizer.enabled is None  # pin short-circuits the probe
