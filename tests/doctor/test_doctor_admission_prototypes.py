"""Unit coverage for the `admission-prototypes` doctor check.

Covers the two artifacts the check inspects: the in-wheel knowledge-vs-junk
prototype set (`admission.prototypes.load_prototypes()`) and its
fingerprint-keyed embedded-vector cache under
`<home>/admission/prototype_cache/`. Isolates `DAECORE_HOME` per test (same
fixture pattern as `test_absorb_command.py`) so a real developer machine's
warmed cache can never leak into a test's "missing" assertion.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.admission import prototypes as admission_prototypes  # noqa: E402
from daecore.doctor.checks import _check_admission_prototypes  # noqa: E402

_TEST_EMBEDDER_MODEL = 'test-embedder/does-not-load'


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    return tmp_path


def _config() -> SimpleNamespace:
    return SimpleNamespace(embedder_model=_TEST_EMBEDDER_MODEL)


def _expected_cache_path() -> Path:
    """Compute the SAME fingerprint-keyed path the check itself resolves,
    by constructing a real `ProtoScorer` exactly like the check does --
    exercises the production fingerprint/hash logic instead of duplicating
    it by hand."""
    from daecore.inference.model_registry import embed_model_fingerprint

    scorer = admission_prototypes.ProtoScorer(
        embed_fn=lambda texts: [],  # never called; path computation is pure
        embedder_fingerprint=embed_model_fingerprint(_TEST_EMBEDDER_MODEL),
        prototypes=admission_prototypes.load_prototypes(),
    )
    return scorer._cache_path()


def test_ok_when_prototypes_load_and_cache_present():
    cache_path = _expected_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({
            'fingerprint': 'irrelevant-to-this-check',
            'knowledge_vectors': [[0.1, 0.2, 0.3]],
            'junk_vectors': [[0.4, 0.5, 0.6]],
        }),
        encoding='utf-8',
    )

    finding = _check_admission_prototypes(_config())

    assert finding.status == 'OK'
    assert finding.name == 'admission-prototypes'
    assert 'knowledge' in finding.message and 'junk' in finding.message
    assert str(cache_path) in finding.message


def test_warn_when_cache_missing():
    # Fresh DAECORE_HOME, never warmed -- the natural "not yet created" state.
    finding = _check_admission_prototypes(_config())

    assert finding.status == 'WARN'
    assert 'not yet created' in finding.message
    assert 'daecore refresh' in finding.message or 'daecore discover' in finding.message


def test_warn_when_cache_corrupt():
    cache_path = _expected_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text('{not valid json', encoding='utf-8')

    finding = _check_admission_prototypes(_config())

    assert finding.status == 'WARN'
    assert 'corrupt' in finding.message or 'unparseable' in finding.message
    assert 'self-heals' in finding.message


def test_warn_when_cache_has_empty_vector_arrays():
    cache_path = _expected_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({
            'fingerprint': 'irrelevant-to-this-check',
            'knowledge_vectors': [],
            'junk_vectors': [],
        }),
        encoding='utf-8',
    )

    finding = _check_admission_prototypes(_config())

    assert finding.status == 'WARN'
    assert 'corrupt' in finding.message or 'unparseable' in finding.message


def test_fail_when_prototype_set_fails_to_load():
    with mock.patch.object(
        admission_prototypes, 'load_prototypes',
        side_effect=RuntimeError('package data missing'),
    ):
        finding = _check_admission_prototypes(_config())

    assert finding.status == 'FAIL'
    assert 'failed to load' in finding.message


def test_fail_when_a_class_is_empty():
    only_knowledge = [
        admission_prototypes.Prototype(
            id='k1', archetype='design_adr_spec', label='knowledge',
            source='daecore', content='some knowledge text',
        ),
    ]
    with mock.patch.object(
        admission_prototypes, 'load_prototypes', return_value=only_knowledge,
    ):
        finding = _check_admission_prototypes(_config())

    assert finding.status == 'FAIL'
    assert '0 junk' in finding.message


def test_warn_when_a_class_is_thin():
    # Fewer than _MEAN_TOP_K (3) junk exemplars, but not zero -- degrades
    # mean_top3 to mean-of-all without breaking ProtoScorer's hard invariant.
    thin_set = [
        admission_prototypes.Prototype(
            id=f'k{i}', archetype='design_adr_spec', label='knowledge',
            source='daecore', content=f'knowledge text {i}',
        )
        for i in range(5)
    ] + [
        admission_prototypes.Prototype(
            id='j1', archetype='lockfile', label='junk',
            source='synthetic', content='junk text',
        ),
    ]
    with mock.patch.object(
        admission_prototypes, 'load_prototypes', return_value=thin_set,
    ):
        finding = _check_admission_prototypes(_config())

    assert finding.status == 'WARN'
    assert 'thin' in finding.message


if __name__ == '__main__':  # pragma: no cover
    import pytest as _pytest
    raise SystemExit(_pytest.main([__file__, '-v']))
