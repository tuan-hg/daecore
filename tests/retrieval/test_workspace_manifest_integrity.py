"""Refresh diagnostics describe the current declarations; served sources describe the published owners."""
from dataclasses import replace

import pytest

from daecore.retrieval.workspace_resolution import configured_source_entries
from daecore.status.sources import build_sources_snapshot
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
from tests.indexing.test_ledger_candidate import _note, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


def test_a_policy_edit_changes_refresh_diagnostics_before_it_changes_served_evidence(tmp_path):
    work = _Workspaces(tmp_path, {'ws-a': {'guide.md': _note('Guide')}})
    sync_authority_with_registry({'ws-a': docs_source_stanza('ws-a', name='renamed', path='docs')})
    declarations = configured_source_entries(replace(work.config, is_global=True))
    assert [(item.workspace_id, item.source.name, item.source.path) for item in declarations] == [
        ('ws-a', 'renamed', 'docs')]
    view = build_sources_snapshot(workspace='ws-a', source_path='docs/guide.md')
    workspace, = [row for row in view['sources'] if row['kind'] == 'corpus']
    decision, = workspace['decisions']['entries']
    assert decision['source_name'] == 'docs'
    assert workspace['eligibility']['declared_by'] == 'renamed'
