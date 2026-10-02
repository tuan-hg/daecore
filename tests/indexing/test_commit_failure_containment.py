"""Builders must never delete a generation the pointer may already name.

``commit_generation``'s rename is the commit point, but its post-replacement
verification can still fail: the readback hits a transient I/O error, or the
installed bytes do not match. Such a failure raises with ``committed=True`` —
the pointer already (or possibly) names the freshly built generation. A builder
that treats every commit exception as pre-commit and discards its target then
unlinks the very file the pointer serves: the pointer dangles, generations are
activated, legacy fallback is forbidden, and every read fails closed until a
full rebuild.

These tests drive the two incremental builders
(``reembed_index`` and ``build_workspace_index``) through a commit that
REALLY flips the pointer and then fails as a committed durability error, and
assert the served generation survives, the pointer resolves, and a reader can
open it. Before publication, re-embedding retains its resumable candidate;
the workspace builder discards its non-resumable target.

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

from daecore.config import load_config
from daecore.retrieval import freshness
from daecore.retrieval.build import discovery, global_build, reembed, workspace_build
from daecore.retrieval.build import ingest as build_ingest
from daecore.storage.index import chunk_projection, connections, model_policy, pointer
from daecore.storage.index import generations as gens
from daecore.storage.index import model_policy as _model_policy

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
    connection = connections.open_db(base)
    chunk_projection.init_schema(connection, embed_dim=768)
    connection.commit()
    connection.close()

    from daecore.retrieval.build import identity
    from tests._helpers.chunk_geometry import character_geometry

    monkeypatch.setattr(global_build, '_existing_index_is_populated', lambda _p: True)
    monkeypatch.setattr(freshness, '_reembed_layout_drift', lambda _p: None)
    monkeypatch.setattr(freshness, '_reembed_geometry_drift', lambda _p, _g: None)
    monkeypatch.setattr(freshness, '_reembed_content_drift', lambda _c: None)
    monkeypatch.setattr(_model_policy, 'infer_embed_dim', lambda _m: 768)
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
    monkeypatch.setattr(reembed, '_reembed_core', lambda *_a, **_k: {})
    return config, base


def test_reembed_keeps_the_generation_when_commit_fails_after_the_replacement(
    tmp_path, monkeypatch,
):
    config, base = _reembed_harness(tmp_path, monkeypatch)
    _flip_then_fail_commit(monkeypatch)

    with pytest.raises(gens.PointerDurabilityError):
        reembed.reembed_index(config)

    built = pointer.generation_path(base, 1)
    assert built.exists(), (
        'the generation the pointer now names must survive the failed commit'
    )
    assert pointer.read_pointer(base).generation == 1
    assert pointer.resolve_index_path(base) == built
    connections.open_db_readonly(str(built)).close()  # a reader can open the served index


def test_reembed_retains_progress_on_a_pre_commit_failure(
    tmp_path, monkeypatch,
):
    # The unchanged pointer leaves this one candidate available to resume.
    config, base = _reembed_harness(tmp_path, monkeypatch)
    _fail_before_commit(monkeypatch)

    with pytest.raises(gens.IndexIntegrityError):
        reembed.reembed_index(config)

    assert pointer.generation_path(base, 1).exists()
    assert pointer.read_pointer(base) is None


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
    conn = connections.open_db(str(base))
    try:
        chunk_projection.init_schema(conn, embed_dim=768)
        conn.commit()
    finally:
        conn.close()

    registry = SimpleNamespace(workspaces=[
        SimpleNamespace(workspace_id='ws-a', root_path=str(ws_root), disabled=False),
        SimpleNamespace(workspace_id='ws-b', root_path=str(other_root), disabled=False),
    ])

    monkeypatch.setattr(
        workspace_build, 'workspace_refresh_requires_global', lambda *_a, **_k: False,
    )
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _m: 768)
    monkeypatch.setattr(build_ingest, '_collect_chunks', lambda _cfg, **_kwargs: [])
    monkeypatch.setattr(
        workspace_build, '_build_workspace_rows_into', lambda *_a, **_k: {'chunk_count': 1},
    )
    monkeypatch.setattr(freshness, '_publication_drift_notes', lambda *_a, **_k: [])
    # This harness owns only the exception boundary around pointer commit.
    # Authority-revision withholding has its own end-to-end suite; a synthetic
    # in-memory registry has no on-disk authority pair for that gate to prove.
    monkeypatch.setattr(discovery, '_config_revision_gate', lambda *_a, **_k: None)
    from daecore.retrieval.build import identity
    from tests._helpers.chunk_geometry import character_geometry

    monkeypatch.setattr(identity, 'passage_geometry_for_config', lambda *_a, **_k: character_geometry())
    pcfg = replace(config, workspace_id='ws-a')
    return config, registry, base, pcfg


def test_workspace_build_keeps_the_generation_when_commit_fails_after_the_replacement(
    tmp_path, monkeypatch,
):
    config, registry, base, pcfg = _workspace_harness(tmp_path, monkeypatch)
    _flip_then_fail_commit(monkeypatch)

    with pytest.raises(gens.PointerDurabilityError):
        workspace_build.build_workspace_index(
            config, registry, 'ws-a', workspace_config_override=pcfg,
        )

    built = pointer.generation_path(base, 1)
    assert built.exists(), (
        'the generation the pointer now names must survive the failed commit'
    )
    assert pointer.read_pointer(base).generation == 1
    assert pointer.resolve_index_path(base) == built
    connections.open_db_readonly(str(built)).close()


def test_workspace_build_still_discards_the_target_on_a_pre_commit_failure(
    tmp_path, monkeypatch,
):
    config, registry, base, pcfg = _workspace_harness(tmp_path, monkeypatch)
    _fail_before_commit(monkeypatch)

    with pytest.raises(gens.IndexIntegrityError):
        workspace_build.build_workspace_index(
            config, registry, 'ws-a', workspace_config_override=pcfg,
        )

    assert not pointer.generation_path(base, 1).exists()
    assert pointer.read_pointer(base) is None
