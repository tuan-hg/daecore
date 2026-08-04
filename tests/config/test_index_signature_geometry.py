"""`index_signature()` folds embedding geometry, the discovery cascade kill
switch, and the workspace `.daecoreignore`.

Regression cover for two integration findings:

  * a dense clamp (`max_seq_len`) change must flip the index fingerprint
    even when the embedder model id + dim are unchanged, so the index reads
    stale instead of silently mixing two truncation geometries.
  * flipping `[discovery] cascade` or editing `.daecoreignore` must flip
    the fingerprint, so the kill switch / ignore edit reads the index stale
    promptly (the registry fold resolves per-workspace with
    `skip_discovery_lane=True`, so neither reaches the fold via `sources`).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from daecore.config import load_config
from daecore.config import schema as _schema

_BASE_TOML = 'schema_version = 1\n[[sources]]\nname = "docs"\npath = "docs"\n'


def _write(root: Path, toml: str) -> Path:
    p = root / 'daecore.toml'
    p.write_text(toml, encoding='utf-8')
    return p


def _load(root: Path, toml: str = _BASE_TOML):
    return load_config(config_path=_write(root, toml), repo_root=root)


# --- the effective-budget resolver reads the per-embedder spec, not the const ---

def test_effective_max_seq_reads_spec_for_known_model():
    from daecore.inference.model_registry import get_embed_spec

    model = 'Alibaba-NLP/gte-modernbert-base'
    spec = get_embed_spec(model)
    assert spec is not None
    assert _schema._effective_embedder_max_seq(model) == spec.max_seq_len


def test_effective_max_seq_falls_back_for_unknown_model():
    from daecore.inference.sequence_budget import DENSE_SEQUENCE_BUDGET

    assert _schema._effective_embedder_max_seq('not-a-real-model') == DENSE_SEQUENCE_BUDGET


# --- clamp change flips the signature (model id + dim held constant) ---

def test_clamp_change_flips_signature(tmp_path, monkeypatch):
    cfg = _load(tmp_path)
    monkeypatch.setattr(_schema, '_effective_embedder_max_seq', lambda _m: 512)
    sig_512 = cfg.index_signature()
    monkeypatch.setattr(_schema, '_effective_embedder_max_seq', lambda _m: 1024)
    sig_1024 = cfg.index_signature()
    assert sig_512 != sig_1024, 'a dense clamp change must flip the index signature'


def test_same_clamp_is_stable(tmp_path, monkeypatch):
    cfg = _load(tmp_path)
    monkeypatch.setattr(_schema, '_effective_embedder_max_seq', lambda _m: 1024)
    assert cfg.index_signature() == cfg.index_signature()


def test_registered_embedder_revision_change_flips_signature(tmp_path, monkeypatch):
    from daecore.inference import model_registry

    cfg = _load(tmp_path)
    spec = model_registry.get_embed_spec(cfg.embedder_model)
    assert spec is not None
    before = cfg.index_signature()
    monkeypatch.setitem(
        model_registry.EMBED_MODEL_SPECS,
        cfg.embedder_model,
        replace(spec, revision="f" * 40),
    )

    assert cfg.index_signature() != before


# --- the discovery cascade kill switch is part of index identity ---

def test_cascade_flip_flips_signature(tmp_path):
    root = tmp_path
    on = load_config(
        config_path=_write(root, _BASE_TOML + '[discovery]\ncascade = true\n'),
        repo_root=root,
    )
    off = load_config(
        config_path=_write(root, _BASE_TOML + '[discovery]\ncascade = false\n'),
        repo_root=root,
    )
    assert on.discovery.cascade is True
    assert off.discovery.cascade is False
    assert on.index_signature() != off.index_signature(), (
        'flipping [discovery] cascade must flip the index signature'
    )


# --- cascade_explicit is observability-only: NOT part of index identity ---

def test_cascade_explicit_does_not_flip_signature(tmp_path):
    """`cascade_explicit` (see `DiscoveryConfig` docstring) exists purely so
    the doctor cascade-broadened notice can self-silence once the operator
    has made an explicit choice -- it never changes what gets indexed, so it
    must be excluded from `index_signature` (unlike `cascade` itself, tested
    above). An implicit-default `cascade=True` and an explicit
    `cascade = true` resolve to the identical cascade VALUE but differ in
    cascade_explicit; their signatures must be identical.
    """
    root = tmp_path
    implicit = load_config(config_path=_write(root, _BASE_TOML), repo_root=root)
    explicit = load_config(
        config_path=_write(root, _BASE_TOML + '[discovery]\ncascade = true\n'),
        repo_root=root,
    )
    assert implicit.discovery.cascade is True
    assert implicit.discovery.cascade_explicit is False
    assert explicit.discovery.cascade is True
    assert explicit.discovery.cascade_explicit is True
    assert implicit.index_signature() == explicit.index_signature(), (
        'cascade_explicit must not enter index_signature -- it is observability-only'
    )


# --- the .daecoreignore content is part of index identity ---

def test_daecoreignore_addition_flips_signature(tmp_path):
    root = tmp_path
    cfg_path = _write(root, _BASE_TOML)
    absent = load_config(config_path=cfg_path, repo_root=root).index_signature()
    (root / '.daecoreignore').write_text('*.log\n', encoding='utf-8')
    present = load_config(config_path=cfg_path, repo_root=root).index_signature()
    assert absent != present, 'adding a .daecoreignore must flip the index signature'


def test_daecoreignore_content_change_flips_signature(tmp_path):
    root = tmp_path
    cfg_path = _write(root, _BASE_TOML)
    (root / '.daecoreignore').write_text('*.log\n', encoding='utf-8')
    a = load_config(config_path=cfg_path, repo_root=root).index_signature()
    (root / '.daecoreignore').write_text('*.tmp\nscratch/\n', encoding='utf-8')
    b = load_config(config_path=cfg_path, repo_root=root).index_signature()
    assert a != b, 'editing .daecoreignore content must flip the index signature'


def test_absent_daecoreignore_is_stable(tmp_path):
    root = tmp_path
    cfg_path = _write(root, _BASE_TOML)
    a = load_config(config_path=cfg_path, repo_root=root).index_signature()
    b = load_config(config_path=cfg_path, repo_root=root).index_signature()
    assert a == b, 'no .daecoreignore is a no-op, and the signature stays stable'
