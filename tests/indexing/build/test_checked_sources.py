"""Recovery publishes exactly its checked source population; refresh stays live."""
from __future__ import annotations

import json
from contextlib import closing

import pytest

from daecore.config import Config, LiveReindexConfig, SourceConfig
from daecore.retrieval.build.source_selection import capture_sources, load_captured_sources
from daecore.retrieval.build.state import read_publication_state
from daecore.retrieval.rebuild import rebuild_index
from daecore.storage.index import connections, model_policy
from daecore.storage.index.document_state import retained_document_texts
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._helpers.evidence_ids import mem_ref

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


def _setup(root, suffix):
    root.mkdir()
    path = root / ('source' + suffix)
    path.write_text('# Source\n\nA statement checked before recovery.\n' if suffix == '.md'
                    else json.dumps({'text': 'A statement checked before recovery.'}), encoding='utf-8')
    config = Config(repo_root=root, config_path=None, index_path=root / 'index.db',
                    memory_root=root / '.daecore' / 'memory', workspace_id='ws-checked',
                    embedder_model=model_policy.DEFAULT_EMBED_MODEL, reranker_model=model_policy.DEFAULT_RERANKER_MODEL,
                    live_reindex=LiveReindexConfig(), sources=(SourceConfig(name='docs', path=path.name, parser='auto'),))
    registry = Registry(workspaces=(WorkspaceEntry(workspace_id='ws-checked', display_name='checked', root_path=str(root)),))
    return config, registry, path


@pytest.mark.parametrize('suffix', ['.md', '.jsonl'])
@pytest.mark.parametrize('when', ['before-build', 'after-flip'])
def test_later_edits_wait_for_refresh_and_never_change_the_checked_publication(tmp_path, monkeypatch, suffix, when):
    config, registry, path = _setup(tmp_path / 'workspace', suffix)
    target = mem_ref('accidental replacement')
    changed = '# Source\n\nThe later saved source cites ' + target + '.'
    if suffix == '.jsonl':
        changed = json.dumps({'text': changed})

    def edit():
        path.write_text(changed, encoding='utf-8')

    def crashpoint(name):
        if name == 'post-flip-before-reconcile':
            edit()

    with capture_sources(config, registry, workspace_config_overrides={'ws-checked': config}) as captured:
        with captured.dependency_view() as (references, _deadline):
            assert not references(target)
        if when == 'before-build':
            edit()
        with monkeypatch.context() as during:
            if when == 'after-flip':
                during.setattr('daecore.testing.crashpoints.crashpoint', crashpoint)
            result = rebuild_index(config, registry, cold=True, persist_workspace_availability=False, checked_sources=captured)
        assert 'publication_incomplete' not in result, result
        with closing(connections.open_db(config.index_path)) as connection:
            texts = list(retained_document_texts(connection))
            assert texts and all(target not in text for *_metadata, text in texts)
            state = read_publication_state(connection)
            assert state.phase == 'complete' and state.source_basis == 'captured'
            assert state.inventory_sha256 == captured.inventory().sha256
        # The build borrows snapshots; its cleanup cannot close the caller's proof.
        with captured.dependency_view() as (references, _deadline):
            assert not references(target)
    result = rebuild_index(config, registry, cold=True, persist_workspace_availability=False,
                           workspace_config_overrides={'ws-checked': config})
    assert 'publication_incomplete' not in result, result
    with closing(connections.open_db(config.index_path)) as connection:
        assert any(target in text for *_metadata, text in retained_document_texts(connection))
        assert read_publication_state(connection).source_basis == 'live'


def test_record_parser_units_keep_links_whole_in_a_proof_without_an_index(tmp_path):
    config, registry, path = _setup(tmp_path / 'workspace', '.jsonl')
    target = mem_ref('accidental replacement')
    path.write_text(json.dumps({'text': 'x' * 983 + ' ' + target + ' ' + 'z' * 200}), encoding='utf-8')
    with capture_sources(config, registry, workspace_config_overrides={'ws-checked': config}) as captured:
        with captured.dependency_view() as (references, _deadline):
            assert references(target)
        assert not config.index_path.exists()


def test_a_failed_proof_leaves_no_frozen_input_plan_behind(tmp_path, monkeypatch):
    """A proof that stops part-way holds the walk open, which refuses every other read in this process."""
    from daecore import parsers
    from daecore.memory import correction_dependencies

    config, registry, path = _setup(tmp_path / 'workspace', '.md')
    path.write_text('# Source\n\nWords for a proof.\n', encoding='utf-8')

    def out_of_budget(texts, *, deadline):
        next(iter(texts))
        raise TimeoutError('the proof ran out of budget')

    monkeypatch.setattr(correction_dependencies, 'source_dependencies', out_of_budget)
    with capture_sources(config, registry, workspace_config_overrides={'ws-checked': config}) as captured:
        # Holding the failure keeps its frames alive, as a caller that logs it would.
        with pytest.raises(TimeoutError, match='out of budget') as failed:
            with captured.dependency_view():
                pass
        parsers.resolve_source_path(path.parent / 'written-later.md')
        assert failed.value is not None


@pytest.fixture
def persisted_sources(tmp_path):
    from daecore.retrieval.workspace_resolution import resolve_workspace_config
    from daecore.workspace.registry import load_registry, register_workspace
    from tests._authority_fixtures import docs_source_stanza, write_stanzas

    config, registry, path = _setup(tmp_path / 'workspace', '.md')
    register_workspace(registry.workspaces[0])
    registry = load_registry()
    stanza = ('[workspace."ws-checked".discovery]\ncascade = false\n'
              + docs_source_stanza('ws-checked', path='source.md', files=()))
    authority = write_stanzas({'ws-checked': stanza})
    resolved = resolve_workspace_config(registry.get('ws-checked'), embedder_model=config.embedder_model,
                                        embed_for_admission=True)
    destination = tmp_path / 'checked'
    with capture_sources(resolved, registry, workspace_config_overrides={'ws-checked': resolved}) as captured:
        payload = captured.export(destination, registry=registry, config=resolved)
    # The durable metadata crosses a real serialization boundary too.
    payload = json.loads(json.dumps(payload))
    return destination, payload, registry, path, authority


def test_reopened_snapshot_uses_the_original_bytes_and_resolved_options(persisted_sources):
    destination, payload, registry, path, _authority = persisted_sources
    target = mem_ref('accidental replacement')
    path.write_text('# New\n\nThe live file now mentions ' + target, encoding='utf-8')
    with load_captured_sources(destination, payload, registry=registry) as loaded:
        with loaded.dependency_view() as (references, _deadline):
            assert not references(target)
        config = loaded.workspaces[0].config
        assert config.discovery.cascade is False and config.discovery.cascade_explicit is True


@pytest.mark.parametrize('damage', ['private-bytes', 'registry', 'policy'])
def test_reopened_snapshot_refuses_a_changed_proof_or_authority(persisted_sources, damage):
    from dataclasses import replace

    destination, payload, registry, _path, authority = persisted_sources
    if damage == 'private-bytes':
        item = payload['workspaces'][0]
        (destination / item['snapshot_dir'] / item['snapshot']['files'][0]['snapshot']).write_text('altered', encoding='utf-8')
    elif damage == 'registry':
        registry = replace(registry, workspaces=(replace(registry.workspaces[0], disabled=True),))
    else:
        authority.write_text(authority.read_text(encoding='utf-8').replace('cascade = false', 'cascade = true'), encoding='utf-8')
    with pytest.raises((ValueError, OSError, RuntimeError)):
        with load_captured_sources(destination, payload, registry=registry):
            pytest.fail('changed checked inputs were accepted')
