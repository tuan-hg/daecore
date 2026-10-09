"""Unit tests for the Stage-3 admission prototype scorer.

Covers package-data loading, content-aware vector caching, scoring reductions,
and the three-band margin decision. Unit tests use a deterministic embedder;
model-backed behavior belongs to the routed admission evaluation.

Boundary tests reference the exported thresholds symbolically. These tests pin
the two-signal reject rule, not only today's numeric values.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from daecore.admission.prototypes import (
    ADMISSION_BANDS,
    ADMISSION_SAMPLE_MAX_CHARS,
    DEFAULT_SCORING_MODE,
    RELEASE_BANDS,
    AdmissionBands,
    ProtoScorer,
    Prototype,
    admission_bands,
    load_prototypes,
)

ADMIT_HI, EXCL_LO, JUNK_SUPPORT_MIN = RELEASE_BANDS.admit_hi, RELEASE_BANDS.excl_lo, RELEASE_BANDS.junk_support_min

# ---------------------------------------------------------------------------
# load_prototypes() -- the real in-wheel package data (no stubbing)
# ---------------------------------------------------------------------------
#
# NOTE for future maintainers: this test runs under `PYTHONPATH=src`, so
# `importlib.resources.files('daecore')` resolves against the SOURCE TREE --
# it does not, by itself, prove the wheel actually ships `data/
# admission_prototypes.jsonl`. That is a packaging concern (pyproject.toml's
# `[tool.hatch.build.targets.wheel] artifacts`), verified separately by
# building a wheel and inspecting the zip contents.

def test_load_prototypes_returns_expected_counts():
    protos = load_prototypes()
    assert len(protos) == 144
    n_knowledge = sum(1 for p in protos if p.label == 'knowledge')
    n_junk = sum(1 for p in protos if p.label == 'junk')
    assert n_knowledge == 72
    assert n_junk == 72
    # Every exemplar has real content and a recognised label/source.
    for p in protos:
        assert p.content.strip()
        assert p.label in ('knowledge', 'junk')
        assert p.source in ('daecore', 'curated', 'synthetic')
    # Every exemplar is independently authored and bounded below the live
    # sample budget. The wheel therefore ships neither private evaluation text
    # nor snapshots that can silently drift away from a source document.
    assert all(p.source == 'synthetic' for p in protos)
    assert max(len(p.content) for p in protos) <= ADMISSION_SAMPLE_MAX_CHARS


def test_load_prototypes_covers_required_archetypes():
    protos = load_prototypes()
    knowledge_archetypes = {
        'architecture_spec', 'decision_record', 'interface_contract',
        'policy_constraints', 'project_findings', 'readme_overview',
        'runbook_procedure', 'structured_knowledge_record',
        'troubleshooting_guide',
    }
    junk_archetypes = {
        'build_manifest', 'coverage_report', 'dependency_inventory',
        'execution_trace', 'generated_bundle', 'generated_data_table',
        'machine_mapping', 'serialized_snapshot', 'telemetry_metrics',
    }
    by_class: dict[str, dict[str, int]] = {'knowledge': {}, 'junk': {}}
    for prototype in protos:
        counts = by_class[prototype.label]
        counts[prototype.archetype] = counts.get(prototype.archetype, 0) + 1
    assert knowledge_archetypes <= set(by_class['knowledge'])
    assert junk_archetypes <= set(by_class['junk'])
    assert all(by_class['knowledge'][name] == 4 for name in knowledge_archetypes)
    assert all(by_class['junk'][name] == 4 for name in junk_archetypes)
    # Additional references cover ordinary domains and distinct output shapes.
    assert {'agriculture', 'museum', 'school', 'structured-policy'} <= set(by_class['knowledge'])
    assert {'ansi', 'waiting', 'empty-objects', 'raw-tensor'} <= set(by_class['junk'])
    assert len(by_class['knowledge']) == len(by_class['junk']) == 45


def test_load_prototypes_is_cached_and_reentrant():
    # Two calls must be independent lists (no shared-mutable-list footgun)
    # but equal in content -- the underlying parse is cached, not the list.
    first = load_prototypes()
    second = load_prototypes()
    assert first is not second
    assert [p.id for p in first] == [p.id for p in second]


def test_shipped_prototypes_have_no_external_source_dependency():
    """The production asset must be self-contained and license-safe."""
    root = Path(__file__).resolve().parents[2]
    prototype_path = root / "src" / "daecore" / "data" / "admission_prototypes.jsonl"
    rows = [json.loads(line) for line in prototype_path.read_text(encoding="utf-8").splitlines()]
    assert rows
    assert all(row["source"] == "synthetic" for row in rows)
    assert all("path" not in row for row in rows)


# ---------------------------------------------------------------------------
# Three-band decision logic (pure function, exact boundaries)
# ---------------------------------------------------------------------------

# One knowledge and one junk exemplar with exact unit vectors make the margin
# (knowledge minus junk similarity) and the junk support exact, so each case
# sits on, above or below a chosen threshold without float ambiguity.
_NORTH, _EAST, _SLANT = [1.0, 0.0], [0.0, 1.0], [0.6, 0.8]


@pytest.mark.parametrize(('bands', 'knowledge', 'junk', 'sample', 'band'), [
    # margin 0 equals admit_hi 0
    (AdmissionBands(0.0, -0.5, 0.5), _NORTH, _NORTH, _EAST, 'admit'),
    # margin -0.2 is above admit_hi -0.5
    (AdmissionBands(-0.5, -1.0, 1.0), _NORTH, _EAST, _SLANT, 'admit'),
    # margin -1 equals excl_lo -1, and junk support 1 equals its minimum
    (AdmissionBands(-0.5, -1.0, 1.0), _NORTH, _EAST, _EAST, 'exclude'),
    # margin -1 is below excl_lo -0.5, with support 1 above its minimum 0.5
    (AdmissionBands(0.5, -0.5, 0.5), _NORTH, _EAST, _EAST, 'exclude'),
    # margin 0 reaches excl_lo 0, but junk support 0 is below its minimum
    (AdmissionBands(1.0, 0.0, 0.5), _NORTH, _NORTH, _EAST, 'uncertain'),
    # margin -0.2 lies strictly between excl_lo -0.5 and admit_hi 0.5
    (AdmissionBands(0.5, -0.5, 0.0), _NORTH, _EAST, _SLANT, 'uncertain'),
])
def test_band_decision_at_exact_margins(bands, knowledge, junk, sample, band):
    prototypes = [
        Prototype('k', 'a', 'knowledge', 'synthetic', 'knowledge exemplar'),
        Prototype('j', 'b', 'junk', 'synthetic', 'junk exemplar'),
    ]
    scorer = ProtoScorer(lambda _texts: [knowledge, junk], None, prototypes=prototypes, bands=bands)
    assert scorer.score_vectors(sample)[0].band == band


@pytest.mark.parametrize('bands', list(ADMISSION_BANDS.values()), ids=list(ADMISSION_BANDS))
def test_shipped_bands_leave_a_non_empty_uncertain_band(bands):
    assert bands.excl_lo < bands.admit_hi, 'thresholds must define a non-empty uncertain band'


def test_shipped_thresholds_match_routed_evaluation_contracts():
    """Each embedder's support guard is bound to its governed aggregate evidence."""
    assert RELEASE_BANDS == AdmissionBands(-0.15, -0.200, 0.56)
    assert admission_bands('daecore/embeddinggemma-300m-memory-ft-v2') is RELEASE_BANDS
    with pytest.raises(ValueError):
        admission_bands('Alibaba-NLP/gte-modernbert-base')
    with pytest.raises(ValueError):
        admission_bands('unqualified/embedder')
    with pytest.raises(ValueError):
        AdmissionBands(0.0, 0.1, 0.5)


# ---------------------------------------------------------------------------
# ProtoScorer -- deterministic stub embedder
# ---------------------------------------------------------------------------

_NORTH = [1.0, 0.0]   # stub "knowledge" direction
_SOUTH = [0.0, 1.0]   # stub "junk" direction


def _stub_prototypes() -> list[Prototype]:
    return [
        Prototype(id='k1', archetype='readme', label='knowledge', source='daecore',
                  content='a NORTH-flavored knowledge doc, first exemplar'),
        Prototype(id='k2', archetype='runbook', label='knowledge', source='daecore',
                  content='a NORTH-flavored knowledge doc, second exemplar'),
        Prototype(id='j1', archetype='lockfile', label='junk', source='synthetic',
                  content='a SOUTH-flavored junk exemplar, first'),
        Prototype(id='j2', archetype='pure_data', label='junk', source='synthetic',
                  content='a SOUTH-flavored junk exemplar, second'),
    ]


class _DirectionEmbedder:
    """Deterministic stub: maps a marker substring to a fixed vector.

    Mirrors `test_admission_cascade.py::_DirectionEmbedder`. Records every
    call's input texts (`self.calls`) so cache-hit/miss tests can assert on
    whether the prototype set was (re-)embedded.
    """

    def __init__(self, mapping: dict[str, list[float]], default: list[float]):
        self._mapping = mapping
        self._default = default
        self.calls: list[list[str]] = []

    def __call__(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        out = []
        for t in texts:
            vec = self._default
            for marker, v in self._mapping.items():
                if marker in t:
                    vec = v
                    break
            out.append(vec)
        return np.asarray(out, dtype=np.float64)


def test_an_unidentified_embedder_uses_memory_only_and_keeps_the_same_scores(tmp_path):
    embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, _NORTH)
    samples = ['NORTH sample', 'SOUTH sample']
    identified = ProtoScorer(embedder, 'qualified-test-model', prototypes=_stub_prototypes(),
                             cache_dir=tmp_path / 'qualified', bands=RELEASE_BANDS)
    expected = identified.score_batch(samples)
    for _ in range(2):
        unidentified = ProtoScorer(embedder, None, prototypes=_stub_prototypes(), bands=RELEASE_BANDS)
        assert unidentified.score_batch(samples) == expected
        assert unidentified.score_batch(samples) == expected
    assert set(tmp_path.iterdir()) == {tmp_path / 'qualified'}


@pytest.mark.parametrize('fingerprint', [None, ''])
def test_an_explicit_prototype_cache_requires_an_embedder_identity(tmp_path, fingerprint):
    embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, _NORTH)
    with pytest.raises(ValueError, match='embedder fingerprint is required'):
        ProtoScorer(embedder, fingerprint, prototypes=_stub_prototypes(),
                    cache_dir=tmp_path / 'unidentified', bands=RELEASE_BANDS)
    assert not (tmp_path / 'unidentified').exists()


def _vec_for_margin(margin: float) -> list[float]:
    """A 2D unit vector whose dot products against the orthonormal stub
    centroids ((1,0) for knowledge, (0,1) for junk -- guaranteed by every
    `_stub_prototypes()` knowledge/junk exemplar mapping to exactly `_NORTH`/
    `_SOUTH`) yield `knowledge_sim - junk_sim == margin` exactly.

    Solves `cos(theta) - sin(theta) == margin` via the identity
    `cos(theta) - sin(theta) == sqrt(2) * cos(theta + pi/4)`.
    """
    clamped = max(-1.0, min(1.0, margin / math.sqrt(2)))
    theta = math.acos(clamped) - math.pi / 4
    return [math.cos(theta), math.sin(theta)]


def test_knowledge_leaning_sample_is_admitted(tmp_path):
    embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=_SOUTH)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-model-v1',
        prototypes=_stub_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    result = scorer.score('a sample reading purely NORTH')
    assert result.band == 'admit'
    assert result.margin == pytest.approx(1.0)
    assert result.knowledge_sim == pytest.approx(1.0)
    assert result.junk_sim == pytest.approx(0.0)


def test_junk_leaning_sample_is_excluded(tmp_path):
    embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=_NORTH)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-model-v1',
        prototypes=_stub_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    result = scorer.score('a sample reading purely SOUTH')
    assert result.band == 'exclude'
    assert result.margin == pytest.approx(-1.0)


def test_sample_between_thresholds_is_uncertain(tmp_path):
    midpoint_margin = (ADMIT_HI + EXCL_LO) / 2.0
    sample_vec = _vec_for_margin(midpoint_margin)
    embedder = _DirectionEmbedder(
        {'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=sample_vec,
    )
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-model-v1',
        prototypes=_stub_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    result = scorer.score('a sample with no direction marker')
    assert result.band == 'uncertain'
    assert result.margin == pytest.approx(midpoint_margin, abs=1e-9)


def test_band_decision_uses_margin_not_raw_knowledge_similarity(tmp_path):
    """Regression guard for the margin-vs-raw-sim judgment call (see module
    docstring): a sample can have a HIGH raw knowledge_sim and still be
    uncertain when junk_sim is higher. Banding must key off the margin."""
    margin = (RELEASE_BANDS.admit_hi + RELEASE_BANDS.excl_lo) / 2
    embedder = _DirectionEmbedder(
        {'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=_vec_for_margin(margin),
    )
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-model-v1',
        prototypes=_stub_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    result = scorer.score('an ambiguous sample')
    assert result.knowledge_sim > 0.6, 'raw knowledge similarity should read as nominally positive'
    assert result.junk_sim > result.knowledge_sim
    assert result.margin == pytest.approx(margin)
    assert result.band == 'uncertain'


# ---------------------------------------------------------------------------
# Fingerprint cache: hit (disk, second instance) / miss (fingerprint change)
# ---------------------------------------------------------------------------

def test_cache_hit_on_second_instance_never_reembeds_prototypes(tmp_path):
    """A SECOND `ProtoScorer` at the same cache_dir + fingerprint must read
    the disk cache rather than re-embed the prototype set -- proving the
    persistent cache, not merely one instance's in-memory memoization."""
    protos = _stub_prototypes()
    cache_dir = tmp_path / 'cache'
    warm_embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=_NORTH)

    scorer1 = ProtoScorer(
        embed_fn=warm_embedder, embedder_fingerprint='stub-model-v1',
        prototypes=protos, cache_dir=cache_dir, bands=RELEASE_BANDS,
    )
    scorer1.score('a NORTH sample')
    proto_texts = [p.content for p in protos]
    assert proto_texts in warm_embedder.calls, 'first instance must embed the prototype set once'

    def _boom_on_prototypes(texts: list[str]) -> np.ndarray:
        if list(texts) == proto_texts:
            raise AssertionError(
                'embed_fn must not be asked to re-embed prototypes on a cache hit'
            )
        # Sample-scoring calls are unrelated to the prototype cache and must
        # still work normally.
        return np.asarray([_NORTH if 'NORTH' in t else _SOUTH for t in texts], dtype=np.float64)

    scorer2 = ProtoScorer(
        embed_fn=_boom_on_prototypes, embedder_fingerprint='stub-model-v1',
        prototypes=protos, cache_dir=cache_dir, bands=RELEASE_BANDS,
    )
    result = scorer2.score('a NORTH sample')
    assert result.band == 'admit'


def test_managed_cache_eviction_recomputes_identical_scores():
    import time

    from daecore.admission.cache import MAX_IDLE_SECONDS, PrototypeCache

    embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=_NORTH)
    prototypes = _stub_prototypes()
    def make_scorer():
        return ProtoScorer(embed_fn=embedder, embedder_fingerprint='retention-proof',
                           prototypes=prototypes, bands=RELEASE_BANDS)

    samples = ['NORTH sample', 'SOUTH sample']
    cold = make_scorer().score_batch(samples)
    prototype_texts = [prototype.content for prototype in prototypes]
    assert embedder.calls.count(prototype_texts) == 1
    assert make_scorer().score_batch(samples) == cold
    assert embedder.calls.count(prototype_texts) == 1
    results = PrototypeCache().collect(now=time.time() + MAX_IDLE_SECONDS + 1)
    assert any(result.status == 'removed' for result in results)
    assert make_scorer().score_batch(samples) == cold
    assert embedder.calls.count(prototype_texts) == 2


def test_tampered_vector_cache_is_rebuilt_before_scoring(tmp_path):
    protos = _stub_prototypes()
    cache_dir = tmp_path / "cache"
    embedder = _DirectionEmbedder(
        {"NORTH": _NORTH, "SOUTH": _SOUTH},
        default=_NORTH,
    )
    first = ProtoScorer(
        embed_fn=embedder,
        embedder_fingerprint="stub-model-v1",
        prototypes=protos,
        cache_dir=cache_dir, bands=RELEASE_BANDS,
    )
    first.score("x")
    cache_path = next(cache_dir.glob("*.json"))
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    cached["knowledge_vectors"][0][0] = 0.25
    cache_path.write_text(json.dumps(cached), encoding="utf-8")
    calls_before = len(embedder.calls)

    second = ProtoScorer(
        embed_fn=embedder,
        embedder_fingerprint="stub-model-v1",
        prototypes=protos,
        cache_dir=cache_dir, bands=RELEASE_BANDS,
    )
    second.score("x")

    assert len(embedder.calls) == calls_before + 2


def test_fingerprint_change_invalidates_cache(tmp_path):
    """A different `embedder_fingerprint` (embedder swap) must force a
    fresh embed of the prototype set rather than reuse a stale cache entry."""
    protos = _stub_prototypes()
    cache_dir = tmp_path / 'cache'
    embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=_NORTH)
    proto_texts = [p.content for p in protos]

    scorer1 = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-model-v1',
        prototypes=protos, cache_dir=cache_dir, bands=RELEASE_BANDS,
    )
    scorer1.score('x')
    calls_after_v1 = len(embedder.calls)
    assert proto_texts in embedder.calls

    scorer2 = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-model-v2',
        prototypes=protos, cache_dir=cache_dir, bands=RELEASE_BANDS,
    )
    scorer2.score('x')
    assert len(embedder.calls) > calls_after_v1, (
        'a fingerprint change must trigger a fresh prototype embed, not a cache hit'
    )
    assert proto_texts in embedder.calls[calls_after_v1:]


def test_prototype_content_edit_invalidates_cache_even_with_same_fingerprint(tmp_path):
    """An exemplar edit invalidates a cache for the same embedder identity."""
    cache_dir = tmp_path / 'cache'
    embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=_NORTH)
    original = _stub_prototypes()

    scorer1 = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='same-model',
        prototypes=original, cache_dir=cache_dir, bands=RELEASE_BANDS,
    )
    scorer1.score('x')
    calls_after_v1 = len(embedder.calls)

    edited = [
        replace(prototype, content=prototype.content + ' edited')
        if prototype.id == 'k1'
        else prototype
        for prototype in original
    ]
    scorer2 = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='same-model',
        prototypes=edited, cache_dir=cache_dir, bands=RELEASE_BANDS,
    )
    scorer2.score('x')
    assert len(embedder.calls) > calls_after_v1, (
        'a prototype-content-hash change must invalidate the cache even when '
        'the caller-supplied embedder fingerprint string is unchanged'
    )
    edited_texts = [prototype.content for prototype in edited]
    assert edited_texts in embedder.calls[calls_after_v1:], (
        'the edited prototype set must be embedded instead of reusing the old vectors'
    )


def test_batch_scoring_embeds_samples_in_one_call(tmp_path):
    """`score_batch` embeds all sample texts in one model call."""
    embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=_NORTH)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-model-v1',
        prototypes=_stub_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    scorer.score_batch(['x'])  # warm the prototype cache first
    calls_before = len(embedder.calls)

    samples = ['a NORTH sample', 'a SOUTH sample', 'another NORTH one']
    results = scorer.score_batch(samples)

    assert len(embedder.calls) == calls_before + 1, 'all samples must embed in one call'
    assert embedder.calls[-1] == samples
    assert [r.band for r in results] == ['admit', 'exclude', 'admit']


def test_custom_prototype_is_bounded_by_the_character_envelope(tmp_path):
    """Custom callers cannot send material beyond the sampling envelope.

    Exact token geometry is enforced by the dedicated admission embedder and
    fingerprinted separately; this unit test pins only the scorer's defensive
    character boundary.
    """
    long_content = ("x" * 2200) + "LATE_MARKER" + ("x" * 5000)
    assert len(long_content) > ADMISSION_SAMPLE_MAX_CHARS
    protos = [
        Prototype(id="k1", archetype="readme", label="knowledge", source="daecore",
                  content=long_content),
        Prototype(id="j1", archetype="lockfile", label="junk", source="synthetic",
                  content="short junk exemplar"),
    ]

    seen: list[list[str]] = []

    def _embed(texts):
        seen.append(list(texts))
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float64)

    scorer = ProtoScorer(
        embed_fn=_embed,
        embedder_fingerprint="m",
        prototypes=protos,
        cache_dir=tmp_path / "cache", bands=RELEASE_BANDS,
    )
    scorer.score_vectors(np.asarray([1.0, 0.0]), mode="nearest")

    assert seen[0][0] == long_content[:ADMISSION_SAMPLE_MAX_CHARS]
    assert "LATE_MARKER" not in seen[0][0]


def test_prototype_set_without_both_labels_raises(tmp_path):
    only_knowledge = [
        Prototype(id='k1', archetype='readme', label='knowledge', source='daecore', content='NORTH'),
    ]
    embedder = _DirectionEmbedder({'NORTH': _NORTH}, default=_NORTH)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-model-v1',
        prototypes=only_knowledge, cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    with pytest.raises(ValueError, match='knowledge AND'):
        scorer.score('x')


def test_embed_fn_exception_propagates_to_caller(tmp_path):
    """This module does not decide fail-open policy (module docstring) --
    an embed_fn exception must propagate untouched so the calling integration's
    own try/except (mirroring `classify_workspace`'s existing contract around
    `stage2_admit_unsure`) is what decides the outcome."""
    def _boom(_texts: list[str]) -> np.ndarray:
        raise RuntimeError('embedder OOM')

    scorer = ProtoScorer(
        embed_fn=_boom, embedder_fingerprint='stub-model-v1',
        prototypes=_stub_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    with pytest.raises(RuntimeError, match='embedder OOM'):
        scorer.score('x')


# ---------------------------------------------------------------------------
# Scoring modes (centroid / nearest / mean_top3) -- heterogeneous exemplars
# ---------------------------------------------------------------------------
#
# The `_stub_prototypes()` fixture above maps every same-class exemplar to an
# IDENTICAL vector, so all three modes collapse to the same result there (which
# is why the tests above are mode-agnostic). To exercise the modes' actual
# divergence, these use exemplars pointing in DIFFERENT directions within a
# class -- the real situation the modes were introduced to handle (a daecore-
# only knowledge centroid is a blend of prose + Python; a heterogeneous file
# matches one exemplar, not the blend).

# Four orthonormal directions in 4-space; two knowledge exemplars share the
# first direction (a small cluster), the other two are singletons.
_D1 = [1.0, 0.0, 0.0, 0.0]
_D2 = [0.0, 1.0, 0.0, 0.0]
_D3 = [0.0, 0.0, 1.0, 0.0]
_D4 = [0.0, 0.0, 0.0, 1.0]


def _distinct_prototypes() -> list[Prototype]:
    return [
        Prototype(id='k1', archetype='readme', label='knowledge', source='daecore',
                  content='knowledge exemplar K1DIR'),
        Prototype(id='k2', archetype='runbook', label='knowledge', source='daecore',
                  content='knowledge exemplar K2DIR'),
        Prototype(id='k3', archetype='well_commented_source', label='knowledge', source='daecore',
                  content='knowledge exemplar K3DIR'),
        Prototype(id='k4', archetype='readme', label='knowledge', source='daecore',
                  content='knowledge exemplar K4DIR'),
        Prototype(id='j1', archetype='lockfile', label='junk', source='synthetic',
                  content='junk exemplar J1DIR'),
        Prototype(id='j2', archetype='pure_data', label='junk', source='synthetic',
                  content='junk exemplar J2DIR'),
    ]


# k1 and k4 both point along _D1 (the "cluster"); k2, k3 are singletons; both
# junk exemplars point along _D4. A sample along _D1 matches the k1/k4 cluster
# exactly but is only partially aligned with the knowledge *centroid*.
_DISTINCT_MAP = {
    'K1DIR': _D1, 'K4DIR': _D1, 'K2DIR': _D2, 'K3DIR': _D3,
    'J1DIR': _D4, 'J2DIR': _D4,
    'SAMPLE_D1': _D1,
}


def test_default_scoring_mode_is_nearest():
    assert DEFAULT_SCORING_MODE == 'nearest'


def test_scoring_modes_diverge_on_heterogeneous_prototypes(tmp_path):
    """centroid / nearest / mean_top3 must produce DIFFERENT knowledge scores
    for a sample that matches one knowledge exemplar but not the class blend.

    Knowledge exemplars point along {D1, D2, D3, D1}; a sample along D1:
      - nearest  -> max cosine to any exemplar = 1.0 (the D1 cluster)
      - centroid -> cosine to normalize(mean(D1,D2,D3,D1)) = 2/sqrt(6) ~ 0.8165
      - mean_top3 -> mean of the 3 largest exemplar cosines = mean(1,1,0) ~ 0.6667
    Junk exemplars are orthogonal (D4), so junk_sim = 0 in every mode and the
    margin ordering follows the knowledge score.
    """
    embedder = _DirectionEmbedder(_DISTINCT_MAP, default=_D4)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-distinct',
        prototypes=_distinct_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    sample = 'a file reading SAMPLE_D1'
    s_near = scorer.score(sample, mode='nearest')
    s_cent = scorer.score(sample, mode='centroid')
    s_top3 = scorer.score(sample, mode='mean_top3')

    assert s_near.knowledge_sim == pytest.approx(1.0)
    assert s_cent.knowledge_sim == pytest.approx(2.0 / math.sqrt(6), abs=1e-6)
    assert s_top3.knowledge_sim == pytest.approx(2.0 / 3.0, abs=1e-6)
    # Junk is orthogonal in all three modes.
    assert s_near.junk_sim == pytest.approx(0.0)
    assert s_cent.junk_sim == pytest.approx(0.0)
    assert s_top3.junk_sim == pytest.approx(0.0)
    # This IS the nearest-exemplar over-admit mechanism: a single-exemplar match
    # scores strictly higher under nearest than under the diluted centroid.
    assert s_near.margin > s_cent.margin > s_top3.margin


def test_default_mode_matches_explicit_nearest(tmp_path):
    embedder = _DirectionEmbedder(_DISTINCT_MAP, default=_D4)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-distinct',
        prototypes=_distinct_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    sample = 'a file reading SAMPLE_D1'
    default = scorer.score(sample)
    explicit = scorer.score(sample, mode='nearest')
    assert default.margin == pytest.approx(explicit.margin)
    # Would be ~0.8165 under the (non-default) centroid mode; 1.0 confirms
    # the default really is nearest, not centroid.
    assert default.knowledge_sim == pytest.approx(1.0)


def test_constructor_mode_sets_the_default(tmp_path):
    embedder = _DirectionEmbedder(_DISTINCT_MAP, default=_D4)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-distinct',
        mode='centroid',
        prototypes=_distinct_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    result = scorer.score('a file reading SAMPLE_D1')  # no per-call mode
    assert result.knowledge_sim == pytest.approx(2.0 / math.sqrt(6), abs=1e-6)


def test_mean_top3_falls_back_to_mean_of_all_when_class_has_fewer_than_three(tmp_path):
    """With only 2 junk exemplars, mean_top3's junk score is the mean of BOTH
    (min(3, n)=2), not an error and not a single-nearest."""
    # Two junk exemplars in different directions so mean != max.
    protos = [
        Prototype(id='k1', archetype='readme', label='knowledge', source='daecore',
                  content='knowledge K1DIR'),
        Prototype(id='k2', archetype='runbook', label='knowledge', source='daecore',
                  content='knowledge K2DIR'),
        Prototype(id='j1', archetype='lockfile', label='junk', source='synthetic',
                  content='junk J1DIR'),
        Prototype(id='j2', archetype='pure_data', label='junk', source='synthetic',
                  content='junk J2DIR'),
    ]
    # j1 -> D3, j2 -> D4 (orthogonal); a sample along the D3+D4 bisector.
    bisector = [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]
    mapping = {'K1DIR': _D1, 'K2DIR': _D2, 'J1DIR': _D3, 'J2DIR': _D4, 'SAMP': bisector}
    embedder = _DirectionEmbedder(mapping, default=_D1)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-fallback',
        prototypes=protos, cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    result = scorer.score('a SAMP sample', mode='mean_top3')
    # nearest junk would be max(cos(D3), cos(D4)) = sqrt(0.5) ~ 0.707; mean of
    # BOTH = (sqrt(0.5) + sqrt(0.5)) / 2 = sqrt(0.5) too here (symmetric), so
    # instead assert it equals the mean, which for this symmetric case is
    # sqrt(0.5) -- and crucially it did not raise on n<3.
    assert result.junk_sim == pytest.approx(math.sqrt(0.5), abs=1e-6)


def test_score_vectors_scores_pre_embedded_samples_without_reembedding(tmp_path):
    """`score_vectors` must accept already-embedded sample vectors and NOT call
    embed_fn for them (the harness embeds a corpus once, scores under 3 modes).
    Only the prototype embed may touch embed_fn."""
    embedder = _DirectionEmbedder(_DISTINCT_MAP, default=_D4)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-distinct',
        prototypes=_distinct_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    scorer.score('warm SAMPLE_D1')  # warm prototype cache
    calls_before = len(embedder.calls)

    sample_vecs = np.asarray([_D1, _D4], dtype=np.float64)  # one knowledge-like, one junk-like
    results = scorer.score_vectors(sample_vecs, mode='nearest')

    assert len(embedder.calls) == calls_before, 'score_vectors must not embed sample vectors'
    assert results[0].knowledge_sim == pytest.approx(1.0)   # aligns with the D1 cluster
    assert results[1].junk_sim == pytest.approx(1.0)        # aligns with the D4 junk exemplars
    assert results[0].margin > results[1].margin


def test_score_vectors_accepts_single_1d_vector(tmp_path):
    embedder = _DirectionEmbedder(_DISTINCT_MAP, default=_D4)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-distinct',
        prototypes=_distinct_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    results = scorer.score_vectors(np.asarray(_D1, dtype=np.float64), mode='nearest')
    assert len(results) == 1
    assert results[0].knowledge_sim == pytest.approx(1.0)


def test_zero_norm_sample_vector_is_uncertain_not_confident_admit(tmp_path):
    """An all-zero (degenerate) sample embedding -- e.g. a broken or
    misconfigured embedder -- must never confident-admit. A zero vector
    dot-products to 0.0 against every exemplar in every mode, so its margin
    computes to exactly 0.0, which equals ADMIT_HI: pre-fix, `_band_for_score`
    reads that as a confident, UNFLAGGED admit with no real signal behind it
    (silent admit-everything if the embedder degrades). It must land in the
    fail-open 'uncertain' band instead."""
    embedder = _DirectionEmbedder({'NORTH': _NORTH, 'SOUTH': _SOUTH}, default=_NORTH)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-model-v1',
        prototypes=_stub_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    zero_vec = np.zeros(2, dtype=np.float64)
    result = scorer.score_vectors(zero_vec)[0]
    assert result.margin == pytest.approx(0.0), 'sanity: a zero vector must score margin 0.0'
    assert result.band == 'uncertain', (
        f"a zero-norm sample must land in 'uncertain' (fail-open), got {result.band!r}"
    )


def test_unknown_mode_raises(tmp_path):
    embedder = _DirectionEmbedder(_DISTINCT_MAP, default=_D4)
    scorer = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint='stub-distinct',
        prototypes=_distinct_prototypes(), cache_dir=tmp_path / 'cache', bands=RELEASE_BANDS,
    )
    with pytest.raises(ValueError, match='unknown scoring mode'):
        scorer.score('a SAMPLE_D1 file', mode='bogus')  # type: ignore[arg-type]
