"""Builders must never delete a generation the pointer may already name.

``commit_generation``'s rename is the commit point, but its post-replacement
verification can still fail: the readback hits a transient I/O error, or the
installed bytes do not match. Such a failure raises with ``committed=True`` —
the pointer already (or possibly) names the freshly built generation. A builder
that treats every commit exception as pre-commit and discards its target then
unlinks the very file the pointer serves: the pointer dangles, generations are
activated, legacy fallback is forbidden, and every read fails closed until a
full rebuild.

These tests drive the two incremental builders that clean up after a failed
commit (``reembed_index`` and ``build_workspace_index``) through a commit that
REALLY flips the pointer and then fails as a committed durability error, and
assert the served generation survives, the pointer resolves, and a reader can
open it. The paired pre-commit tests pin the other side: a provably pre-commit
failure must still discard the target, or every failed build leaks a
full-size generation file.

Killing mutation: revert either call site to an unconditional
``_discard_generation(target)`` — the survival assertions fail because the
generation the pointer names is gone and ``read_pointer`` raises
``GenerationActivationError`` (dangling).

The build cores are stubbed: the contract under test is the call-site
exception arm around ``commit_generation``, not parsing or embedding.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import storage
from daecore.config import load_config
from daecore.retrieval import indexer
from daecore.storage import index_generations as gens

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def _flip_then_fail_commit(monkeypatch):
    """A commit whose pointer replacement lands and whose verification fails.

    The real ``commit_generation`` runs to completion — marker, staged pointer,
    durable rename — and the injected failure then reports exactly what a
    post-replacement readback error reports: ``committed=True``.
    """
    real_commit = gens.commit_generation

    def _commit(base, built, **kwargs):
        real_commit(base, built, **kwargs)
        raise gens.PointerDurabilityError(
            'injected readback failure after the replacement', committed=True,
        )

    monkeypatch.setattr(gens, 'commit_generation', _commit)


def _fail_before_commit(monkeypatch):
    """A commit that fails before the replacement is ever attempted."""

    def _commit(base, built, **kwargs):
        raise gens.IndexIntegrityError('injected pre-commit verification failure')

    monkeypatch.setattr(gens, 'commit_generation', _commit)


# ---------------------------------------------------------------------------
# reembed_index
# ---------------------------------------------------------------------------

def _reembed_harness(tmp_path, monkeypatch):
    """A reembed that reaches ``commit_generation`` against a served base."""
    config = replace(
        load_config(repo_root=tmp_path),
        index_path=tmp_path / 'index.db',
    )
    base = Path(config.index_path)
    # Legacy bare layout the reembed snapshots — encrypted, like every index
    # artifact the current runtime will open.
    storage.open_db(str(base)).close()

    from daecore.retrieval.build import identity
    from tests._helpers.chunk_geometry import character_geometry

    monkeypatch.setattr(indexer, '_existing_index_is_populated', lambda _p: True)
    monkeypatch.setattr(indexer, '_reembed_layout_drift', lambda _p: None)
    monkeypatch.setattr(indexer, '_reembed_geometry_drift', lambda _p, _g: None)
    monkeypatch.setattr(indexer, '_reembed_content_drift', lambda _c: None)
    monkeypatch.setattr(storage, 'infer_embed_dim', lambda _m: 768)
    monkeypatch.setattr(identity, 'stage_embedder_bundle', lambda _m: tmp_path / 'bundle')
    monkeypatch.setattr(
        identity,
        'passage_geometry_for_config',
        lambda _config, embedder_bundle_path=None: character_geometry(),
    )
    monkeypatch.setattr(
        identity,
        'embedding_semantic_sha256_for_config',
        lambda _config, embedder_bundle_path=None: '0' * 64,
    )
    monkeypatch.setattr(indexer, '_reembed_core', lambda *_a, **_k: {})
    return config, base


def test_reembed_keeps_the_generation_when_commit_fails_after_the_replacement(
    tmp_path, monkeypatch,
):
    config, base = _reembed_harness(tmp_path, monkeypatch)
    _flip_then_fail_commit(monkeypatch)

    with pytest.raises(gens.PointerDurabilityError):
        indexer.reembed_index(config)

    built = gens.generation_path(base, 1)
    assert built.exists(), (
        'the generation the pointer now names must survive the failed commit'
    )
    assert gens.read_pointer(base).generation == 1
    assert gens.resolve_index_path(base) == built
    storage.open_db_readonly(str(built)).close()  # a reader can open the served index


def test_reembed_still_discards_the_target_on_a_pre_commit_failure(
    tmp_path, monkeypatch,
):
    # The other side of the boundary: a provably pre-commit failure leaves the
    # pointer untouched, so keeping the target would leak one full-size copy
    # per failed reembed.
    config, base = _reembed_harness(tmp_path, monkeypatch)
    _fail_before_commit(monkeypatch)

    with pytest.raises(gens.IndexIntegrityError):
        indexer.reembed_index(config)

    assert not gens.generation_path(base, 1).exists()
    assert gens.read_pointer(base) is None


# ---------------------------------------------------------------------------
# build_workspace_index
# ---------------------------------------------------------------------------

def _workspace_harness(tmp_path, monkeypatch):
    """A scoped workspace build that reaches ``commit_generation``."""
    ws_root = tmp_path / 'repo-a'
    ws_root.mkdir()
    other_root = tmp_path / 'repo-b'
    other_root.mkdir()
    config = replace(
        load_config(repo_root=ws_root),
        index_path=tmp_path / 'index.db',
        # This harness deliberately supplies an in-memory registry with no
        # authority pair. Mark the cloned config synthetic so build-entry
        # authority pinning stays outside the commit-containment boundary.
        authority_geometry_hash=None,
    )
    base = Path(config.index_path)
    conn = storage.open_db(str(base))
    try:
        storage.init_schema(conn, embed_dim=768)
        conn.commit()
    finally:
        conn.close()

    registry = SimpleNamespace(workspaces=[
        SimpleNamespace(workspace_id='ws-a', root_path=str(ws_root), disabled=False),
        SimpleNamespace(workspace_id='ws-b', root_path=str(other_root), disabled=False),
    ])

    monkeypatch.setattr(
        indexer, '_workspace_refresh_requires_global', lambda *_a, **_k: False,
    )
    monkeypatch.setattr(storage, 'infer_embed_dim', lambda _m: 768)
    monkeypatch.setattr(indexer, '_collect_chunks', lambda _cfg, **_kwargs: [])
    monkeypatch.setattr(
        indexer,
        '_enrich_chunks_after_parse',
        lambda _cfg, raw, full_corpus=False: raw,
    )
    monkeypatch.setattr(
        indexer, '_build_workspace_rows_into', lambda *_a, **_k: {'chunk_count': 1},
    )
    monkeypatch.setattr(indexer, '_publication_drift_notes', lambda *_a, **_k: [])
    # This harness owns only the exception boundary around pointer commit.
    # Authority-revision withholding has its own end-to-end suite; a synthetic
    # in-memory registry has no on-disk authority pair for that gate to prove.
    monkeypatch.setattr(indexer, '_config_revision_gate', lambda *_a, **_k: None)
    pcfg = replace(config, workspace_id='ws-a')
    return config, registry, base, pcfg


def test_workspace_build_keeps_the_generation_when_commit_fails_after_the_replacement(
    tmp_path, monkeypatch,
):
    config, registry, base, pcfg = _workspace_harness(tmp_path, monkeypatch)
    _flip_then_fail_commit(monkeypatch)

    with pytest.raises(gens.PointerDurabilityError):
        indexer.build_workspace_index(
            config, registry, 'ws-a', workspace_config_override=pcfg,
        )

    built = gens.generation_path(base, 1)
    assert built.exists(), (
        'the generation the pointer now names must survive the failed commit'
    )
    assert gens.read_pointer(base).generation == 1
    assert gens.resolve_index_path(base) == built
    storage.open_db_readonly(str(built)).close()


def test_workspace_build_still_discards_the_target_on_a_pre_commit_failure(
    tmp_path, monkeypatch,
):
    config, registry, base, pcfg = _workspace_harness(tmp_path, monkeypatch)
    _fail_before_commit(monkeypatch)

    with pytest.raises(gens.IndexIntegrityError):
        indexer.build_workspace_index(
            config, registry, 'ws-a', workspace_config_override=pcfg,
        )

    assert not gens.generation_path(base, 1).exists()
    assert gens.read_pointer(base) is None
