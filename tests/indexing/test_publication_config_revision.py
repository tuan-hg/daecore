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

from daecore.config import load_config
from daecore.paths import home
from daecore.retrieval import embedders, rebuild
from daecore.retrieval.build import discovery, precommit
from daecore.retrieval.build import pipeline as pipeline_mod
from daecore.storage.index import connections, metadata
from daecore.storage.index.pointer import read_pointer
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)
from tests._authority_fixtures import sync_authority_with_registry

pytestmark = pytest.mark.usefixtures(
    'isolated_daecore_home',
    'index_and_store_write_authority',
    'controlled_embedder_assets',
)

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def close(self):
        """This test embedder owns no native allocation."""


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
        'files = ["*.md"]',
    ]
    if ignore is not None:
        lines = [
            f'[workspace."{wsid}".ignore]',
            f'patterns = ["{ignore}"]',
            '',
        ] + lines
    return '\n'.join(lines)


def _build(config, **options):
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, 'make_embedder', return_value=_FakeEmbedder(),
    ):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        return rebuild.build_global_index(config, load_registry(), **options)


def test_a_build_refuses_another_registrations_workspace_inputs(tmp_path, controlled_embedder):
    from contextlib import closing
    from dataclasses import replace

    first = _seed_workspace(tmp_path, 'ws-a')
    second = _seed_workspace(tmp_path, 'ws-b')
    sync_authority_with_registry()
    config = load_config(repo_root=first)
    rebuild.rebuild_index(config, load_registry())
    before = read_pointer(config.index_path)

    def owners():
        with closing(connections.open_db(config.index_path)) as conn:
            return set(tuple(row) for row in conn.execute(
                'SELECT workspace_id, source_path, id FROM chunks WHERE memory_id IS NULL'))

    original = owners()
    assert before and {row[0] for row in original} == {'ws-a', 'ws-b'}
    foreign = replace(load_config(repo_root=second), workspace_id='ws-b')
    with pytest.raises(ValueError, match='identity does not match'):
        rebuild.rebuild_index(config, load_registry(), workspace_config_overrides={'ws-a': foreign})
    assert read_pointer(config.index_path) == before
    assert owners() == original


def test_full_build_rechecks_model_bytes_after_the_caller_accepts(tmp_path, controlled_embedder_assets):
    from daecore.retrieval.build.identity import BuildIdentityError

    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    _build(config)
    predecessor = read_pointer(config.index_path)

    def accept(_candidate):
        (controlled_embedder_assets / 'model.onnx').write_bytes(b'changed before the switch')

    with pytest.raises(BuildIdentityError, match='semantic inputs changed'):
        _build(config, precommit_validator=accept)

    assert read_pointer(config.index_path) == predecessor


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
    assert precommit.check(config.index_path, precommit.ConfigRevision.from_configs(config, None, [])) is None


def test_intake_without_policy_hash_still_checks_root_availability(tmp_path):
    from dataclasses import replace

    from daecore.workspace.config_transaction import replace_workspace_if_current

    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    registry = load_registry()
    entry = registry.get('ws-a')
    assert replace_workspace_if_current(entry, replace(entry, availability='missing', availability_revision=1))
    intake = replace(config, workspace_id='ws-a', policy_hash=None)
    revision = precommit.ConfigRevision.from_configs(config, registry, [intake])
    assert precommit.check(config.index_path, revision) == 'workspace-availability-changed'
    assert 'config_publication_withheld' in _receipt_kinds()


def test_availability_race_after_flip_does_not_relabel_publication(tmp_path, monkeypatch):
    from dataclasses import replace

    from daecore.storage.index import generations as index_generations
    from daecore.workspace.config_transaction import replace_workspace_if_current

    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    prune = index_generations.prune_generations

    def prune_then_disappear(*args, **kwargs):
        result = prune(*args, **kwargs)
        entry = load_registry().get('ws-a')
        assert replace_workspace_if_current(entry, replace(
            entry, availability='missing', availability_revision=entry.availability_revision + 1,
        ))
        return result

    monkeypatch.setattr(index_generations, 'prune_generations', prune_then_disappear)
    result = _build(config)
    assert read_pointer(config.index_path) is not None
    assert 'publication_incomplete' not in result
    assert 'after publication' in result['unavailable_workspaces']['ws-a']
    assert not load_registry().serving_workspaces()


@pytest.mark.parametrize('returns_again', [False, True], ids=['same-return', 'second-return'])
def test_scoped_refresh_opens_only_the_current_workspace_revision(
    tmp_path, monkeypatch, controlled_embedder, returns_again,
):
    from daecore.storage.index import generations
    from daecore.workspace.availability import record_observation
    from daecore.workspace.filesystem import RootObservation

    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    config = load_config()
    rebuild.rebuild_index(config, load_registry())
    before = read_pointer(config.index_path)

    def record_return(now):
        entry = load_registry().get('ws-a')
        missing = record_observation(entry, RootObservation('missing', entry.root_path), now=now)
        present = RootObservation('present', entry.root_path, entry.root_identity)
        returned = record_observation(missing, present, now=now + 1)
        assert returned.availability == 'catchup'
        return returned

    returning = record_return(100)
    commit = generations.commit_generation

    def publish(*args, **kwargs):
        assert load_registry().get('ws-a') == returning
        pointer = commit(*args, **kwargs)
        if returns_again:
            # The pointer switched, but a second outage and return still needs its own catch-up.
            record_return(200)
        return pointer

    monkeypatch.setattr(generations, 'commit_generation', publish)
    result = rebuild.rebuild_index(config, load_registry(), workspace_id='ws-a')

    assert result['scoped'] is True
    assert read_pointer(config.index_path).generation == before.generation + 1
    assert 'publication_incomplete' not in result
    entry = load_registry().get('ws-a')
    if returns_again:
        assert entry.availability == 'catchup'
        assert entry.availability_revision > returning.availability_revision
        assert result['unavailable_workspaces']['ws-a'] == (
            'availability changed after publication; catch-up remains pending'
        )
    else:
        assert entry.availability == 'available'
        assert 'ws-a' not in result.get('unavailable_workspaces', {})


def test_missing_root_does_not_block_healthy_refresh_or_reappear_in_corpus(tmp_path):
    missing = _seed_workspace(tmp_path, 'ws-a')
    healthy = _seed_workspace(tmp_path, 'ws-b')
    sync_authority_with_registry({key: _docs_stanza(key) for key in ('ws-a', 'ws-b')})
    assert 'publication_incomplete' not in _build(load_config())
    (missing / 'docs' / 'guide.md').unlink()
    (missing / 'docs').rmdir()
    missing.rmdir()
    (healthy / 'docs' / 'guide.md').write_text('# Updated\n\nHealthy workspace refresh still publishes its new document content.')
    result = _build(load_config())
    assert result['unavailable_workspaces'] == {'ws-a': 'missing'}
    assert 'publication_incomplete' not in result
    conn = connections.open_db(load_config().index_path)
    try:
        assert {row[0] for row in conn.execute('SELECT workspace_id FROM chunks')} == {'ws-b'}
    finally:
        conn.close()
    assert load_registry().get('ws-a').availability == 'missing'


def test_all_confirmed_missing_roots_can_withdraw_only_their_corpus(tmp_path):
    root = _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    _build(load_config())
    (root / 'docs' / 'guide.md').unlink()
    (root / 'docs').rmdir()
    root.rmdir()
    result = _build(load_config())
    assert 'publication_incomplete' not in result
    assert result['chunk_count'] == 0
    assert result['unavailable_workspaces'] == {'ws-a': 'missing'}


def test_outage_during_build_withholds_candidate_and_old_completion_cannot_reopen(tmp_path):
    from daecore.workspace.availability import record_observation
    from daecore.workspace.filesystem import RootObservation

    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    original = pipeline_mod.run_candidate_pipeline

    def unavailable_after_inference(*args, **kwargs):
        result = original(*args, **kwargs)
        entry = load_registry().get('ws-a')
        record_observation(entry, RootObservation('inaccessible', entry.root_path), now=100)
        return result

    with mock.patch.object(pipeline_mod, 'run_candidate_pipeline', unavailable_after_inference):
        result = _build(load_config())
    assert result['publication_incomplete'] == 'workspace-availability-changed'
    assert read_pointer(load_config().index_path) is None
    assert load_registry().get('ws-a').availability == 'inaccessible'
    result = _build(load_config())
    assert 'publication_incomplete' not in result
    assert load_registry().get('ws-a').availability == 'available'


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
    # A usable recovery copy must not let publication follow it.
    (home() / 'daecore.toml.last-valid').write_bytes((home() / 'daecore.toml').read_bytes())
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
    # A usable recovery copy must not let publication follow it.
    (home() / 'daecore.toml.last-valid').write_bytes((home() / 'daecore.toml').read_bytes())
    config = load_config()
    real_pipeline = pipeline_mod.run_candidate_pipeline

    def pipeline_then_break_config(*args, **kwargs):
        result = real_pipeline(*args, **kwargs)
        sync_authority_with_registry(
            {'ws-a': _docs_stanza('ws-a')},
            top_level='[daemon]\nkeep_runing = true',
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
    conn = connections.open_db(pointer.path)
    try:
        assert metadata.get_meta(conn, 'config_hash') == expected.registry_signature
    finally:
        conn.close()


def test_a_daemon_started_on_the_recovery_copy_publishes_the_repaired_policy(tmp_path):
    # The daemon's automatic build takes the corpus policy saved in the file,
    # not the one the daemon started with.
    from daecore.retrieval.rebuild import rebuild_while_leased
    from daecore.storage.index import generations as gens

    _seed_workspace(tmp_path)
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')})
    (home() / 'daecore.toml.last-valid').write_bytes((home() / 'daecore.toml').read_bytes())
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a')}, top_level='[daemon]\nkeep_runing = true')
    started_on_copy = load_config()
    sync_authority_with_registry({'ws-a': _docs_stanza('ws-a', ignore='drafts/')})
    repaired = load_config()
    assert started_on_copy.registry_signature != repaired.registry_signature

    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, 'make_embedder', return_value=_FakeEmbedder(),
    ), gens.generation_lease(started_on_copy.index_path):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        result = rebuild_while_leased(started_on_copy, load_registry())

    assert 'publication_incomplete' not in result
    pointer = read_pointer(started_on_copy.index_path)
    assert pointer is not None
    conn = connections.open_db(pointer.path)
    try:
        assert metadata.get_meta(conn, 'config_hash') == repaired.registry_signature
    finally:
        conn.close()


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

    real_validate = discovery.validated_source_snapshots

    def validate_then_edit_config(config):
        sync_authority_with_registry({
            'ws-a': _docs_stanza('ws-a', ignore='drafts/'),
            'ws-b': _docs_stanza('ws-b'),
        })
        return real_validate(config)

    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, 'make_embedder', return_value=_FakeEmbedder(),
    ), mock.patch.object(
        discovery, 'validated_source_snapshots', validate_then_edit_config,
    ):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        result = rebuild.build_workspace_index(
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
