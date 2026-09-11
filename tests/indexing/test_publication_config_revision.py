"""Publication revision gate — an outdated build never flips the pointer.

Every build pins the corpus-policy hash each workspace resolved under.
When the configuration authority advances (or goes invalid) while a build
is in flight, the candidate is withheld immediately before the pointer
flip: serving continues on the prior generation, the candidate's work
stays on disk exactly like a pre-flip interruption, and the next build —
resolved under the new revision — publishes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore import storage
from daecore.config import load_config
from daecore.paths import home
from daecore.retrieval import indexer
from daecore.retrieval.build import pipeline as pipeline_mod
from daecore.storage.index_generations import read_pointer
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)
from tests._authority_fixtures import sync_authority_with_registry

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'controlled_embedder_assets')

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', '1')
    return tmp_path


def _seed_workspace(tmp_path, wsid: str = 'ws-a') -> Path:
    repo = tmp_path / wsid
    docs = repo / 'docs'
    docs.mkdir(parents=True)
    (docs / 'guide.md').write_text(
        '# Guide\n\nDurable operational guidance with enough body content '
        'for the section parser to produce a real chunk.\n',
        encoding='utf-8',
    )
    register_workspace(WorkspaceEntry(
        workspace_id=wsid,
        display_name=wsid,
        root_path=str(repo),
        added_at='2026-08-13T00:00:00Z',
    ))
    return repo


def _docs_stanza(wsid: str, *, ignore: str | None = None) -> str:
    lines = [
        f'[[workspace."{wsid}".sources]]',
        'name = "docs"',
        'path = "docs"',
        'glob = "*.md"',
        'recursive = true',
    ]
    if ignore is not None:
        lines = [
            f'[workspace."{wsid}".ignore]',
            f'patterns = ["{ignore}"]',
            '',
        ] + lines
    return '\n'.join(lines)


def _build(config):
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, 'make_embedder', return_value=_FakeEmbedder(),
    ):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        return indexer.build_global_index(config, load_registry())


def _receipt_kinds() -> list[str]:
    log = home() / 'reindex_events.jsonl'
    if not log.exists():
        return []
    return [
        json.loads(line)['kind']
        for line in log.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def test_fresh_home_template_revision_allows_publication(tmp_path):
    config = load_config()

    assert not (home() / 'daecore.toml').exists()
    assert indexer._config_revision_gate([], root_config=config) is None


def test_policy_revision_advancing_mid_build_withholds_publication(tmp_path):
    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    real_pipeline = pipeline_mod.run_candidate_pipeline

    def pipeline_then_edit_config(*args, **kwargs):
        result = real_pipeline(*args, **kwargs)
        sync_authority_with_registry({
            'ws-a': _docs_stanza('ws-a', ignore='drafts/'),
        })
        return result

    with mock.patch.object(
        pipeline_mod, 'run_candidate_pipeline', pipeline_then_edit_config,
    ):
        result = _build(config)

    assert result.get('publication_incomplete') == 'config-revision-advanced'
    # The outdated candidate never flipped the pointer.
    assert read_pointer(config.index_path) is None
    kinds = _receipt_kinds()
    assert 'config_publication_withheld' in kinds

    # The next build resolves under the advanced revision and publishes.
    second = _build(load_config())
    assert 'publication_incomplete' not in second
    pointer = read_pointer(config.index_path)
    assert pointer is not None and pointer.generation >= 1


def test_invalid_authority_at_publication_withholds(tmp_path):
    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    real_pipeline = pipeline_mod.run_candidate_pipeline

    def pipeline_then_break_config(*args, **kwargs):
        result = real_pipeline(*args, **kwargs)
        (home() / 'daecore.toml').write_bytes(
            b'schema_version = 2\nthis is [not toml'
        )
        return result

    with mock.patch.object(
        pipeline_mod, 'run_candidate_pipeline', pipeline_then_break_config,
    ):
        result = _build(config)

    assert result.get('publication_incomplete') == 'global-config-invalid'
    assert read_pointer(config.index_path) is None


def test_loader_invalid_authority_at_publication_withholds(tmp_path):
    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    real_pipeline = pipeline_mod.run_candidate_pipeline

    def pipeline_then_break_config(*args, **kwargs):
        result = real_pipeline(*args, **kwargs)
        sync_authority_with_registry(
            {'ws-a': _docs_stanza('ws-a')},
            top_level='[fusion]\nmode = "not-a-mode"',
        )
        return result

    with mock.patch.object(
        pipeline_mod, 'run_candidate_pipeline', pipeline_then_break_config,
    ):
        result = _build(config)

    assert result.get('publication_incomplete') == 'global-config-invalid'
    assert read_pointer(config.index_path) is None


def test_global_corpus_revision_advancing_mid_build_withholds(tmp_path):
    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    real_pipeline = pipeline_mod.run_candidate_pipeline

    def pipeline_then_edit_config(*args, **kwargs):
        result = real_pipeline(*args, **kwargs)
        sync_authority_with_registry(
            {'ws-a': _docs_stanza('ws-a')},
            top_level='[ignore]\npatterns = ["build/"]',
        )
        return result

    with mock.patch.object(
        pipeline_mod, 'run_candidate_pipeline', pipeline_then_edit_config,
    ):
        result = _build(config)

    assert result.get('publication_incomplete') == 'config-revision-advanced'
    assert read_pointer(config.index_path) is None


def test_registry_revision_advancing_mid_build_withholds(tmp_path):
    _seed_workspace(tmp_path, 'ws-a')
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    real_pipeline = pipeline_mod.run_candidate_pipeline

    def pipeline_then_absorb_workspace(*args, **kwargs):
        result = real_pipeline(*args, **kwargs)
        _seed_workspace(tmp_path, 'ws-b')
        sync_authority_with_registry({
            'ws-a': _docs_stanza('ws-a'),
            'ws-b': _docs_stanza('ws-b'),
        })
        return result

    with mock.patch.object(
        pipeline_mod, 'run_candidate_pipeline', pipeline_then_absorb_workspace,
    ):
        result = _build(config)

    assert result.get('publication_incomplete') == 'config-revision-advanced'
    assert read_pointer(config.index_path) is None


def test_registry_revision_present_before_build_is_pinned(tmp_path):
    _seed_workspace(tmp_path, 'ws-a')
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    pre_intake_config = load_config()

    _seed_workspace(tmp_path, 'ws-b')
    sync_authority_with_registry({
        'ws-a': _docs_stanza('ws-a'),
        'ws-b': _docs_stanza('ws-b'),
    })
    expected = load_config()

    result = _build(pre_intake_config)

    assert 'publication_incomplete' not in result
    pointer = read_pointer(pre_intake_config.index_path)
    assert pointer is not None
    conn = storage.open_db(pointer.path)
    try:
        assert storage.get_meta(conn, 'config_hash') == expected.registry_signature
    finally:
        conn.close()


def test_hard_revision_advancing_mid_build_withholds(tmp_path):
    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    real_pipeline = pipeline_mod.run_candidate_pipeline

    def pipeline_then_edit_config(*args, **kwargs):
        result = real_pipeline(*args, **kwargs)
        sync_authority_with_registry(
            {'ws-a': _docs_stanza('ws-a')},
            top_level='[index]\npath = "other-index.db"',
        )
        return result

    with mock.patch.object(
        pipeline_mod, 'run_candidate_pipeline', pipeline_then_edit_config,
    ):
        result = _build(config)

    assert result.get('publication_incomplete') == (
        'hard-config-revision-advanced'
    )
    assert read_pointer(config.index_path) is None


def test_scoped_workspace_build_rechecks_the_revision(tmp_path):
    _seed_workspace(tmp_path, 'ws-a')
    _seed_workspace(tmp_path, 'ws-b')
    sync_authority_with_registry({
        'ws-a': _docs_stanza('ws-a'),
        'ws-b': _docs_stanza('ws-b'),
    })
    config = load_config()
    baseline = _build(config)
    assert 'publication_incomplete' not in baseline
    published = read_pointer(config.index_path)
    assert published is not None

    real_validate = indexer._validate_source_preimages

    def validate_then_edit_config(expected):
        sync_authority_with_registry({
            'ws-a': _docs_stanza('ws-a', ignore='drafts/'),
            'ws-b': _docs_stanza('ws-b'),
        })
        return real_validate(expected)

    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, 'make_embedder', return_value=_FakeEmbedder(),
    ), mock.patch.object(
        indexer, '_validate_source_preimages', validate_then_edit_config,
    ):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        result = indexer.build_workspace_index(
            load_config(), load_registry(), 'ws-a',
        )

    assert result.get('publication_incomplete') == 'config-revision-advanced'
    # Serving stayed on the previously published generation.
    after = read_pointer(config.index_path)
    assert after is not None and after.generation == published.generation

    # A clean scoped rebuild under the new revision publishes.
    second = _build(load_config())
    assert 'publication_incomplete' not in second
    final = read_pointer(config.index_path)
    assert final is not None and final.generation > published.generation
