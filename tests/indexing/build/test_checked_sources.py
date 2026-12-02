"""Dependency proofs read whole record units without building a generation."""
from __future__ import annotations

import json

import pytest

from daecore.config import Config, LiveReindexConfig, SourceConfig
from daecore.retrieval.build.source_selection import live_sources
from daecore.storage.index import model_policy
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
    from tests._authority_fixtures import docs_source_stanza, write_stanzas

    write_stanzas({'ws-checked': docs_source_stanza('ws-checked', path=path.name, files=())})
    return config, registry, path




def test_record_parser_units_keep_links_whole_in_a_proof_without_an_index(tmp_path):
    config, registry, path = _setup(tmp_path / 'workspace', '.jsonl')
    target = mem_ref('accidental replacement')
    path.write_text(json.dumps({'text': 'x' * 983 + ' ' + target + ' ' + 'z' * 200}), encoding='utf-8')
    view = live_sources(config, registry)
    with view.dependency_view() as (references, _deadline):
        assert references(target)
    assert not config.index_path.exists()


def test_a_failed_proof_releases_its_source_reader(tmp_path, monkeypatch):
    """A proof that stops part-way holds the walk open, which refuses every other read in this process."""
    from daecore.memory import correction_dependencies

    config, registry, path = _setup(tmp_path / 'workspace', '.md')
    path.write_text('# Source\n\nWords for a proof.\n', encoding='utf-8')

    def out_of_budget(texts, *, deadline):
        next(iter(texts))
        raise TimeoutError('the proof ran out of budget')

    complete = correction_dependencies.source_dependencies
    monkeypatch.setattr(correction_dependencies, 'source_dependencies', out_of_budget)
    view = live_sources(config, registry)
    # Holding the failure keeps its frames alive, as a caller that logs it would.
    with pytest.raises(TimeoutError, match='out of budget') as failed:
        with view.dependency_view():
            pass
    assert failed.value is not None
    # The stopped proof released what it read through, so the next proof reads the same files whole.
    monkeypatch.setattr(correction_dependencies, 'source_dependencies', complete)
    (path.parent / 'written-later.md').write_text('# Later\n\nWords written after the failure.\n', encoding='utf-8')
    with live_sources(config, registry).dependency_view() as (references, _deadline):
        assert not references(mem_ref('a memory no file cites'))
