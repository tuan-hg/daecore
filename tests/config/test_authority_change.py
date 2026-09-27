"""Save classification: what one authority-file edit obliges the daemon to do.

Corpus-policy edits map to scoped or full rebuilds; geometry edits stage a
``daecore refresh``; process-stable edits stage a restart; ``[setup.*]``
edits stage ``daecore setup``; comment-only saves are semantic no-ops.
"""
from __future__ import annotations

import pytest

from daecore.config.authority import (
    GLOBAL_TABLE_NAMES,
    classify_change,
    parse_authority_document,
)
from daecore.workspace.registry import Registry, WorkspaceEntry


def _doc(payload: str):
    return parse_authority_document(payload.encode('utf-8'), source=None)


def _registry(*ids: str) -> Registry:
    return Registry(workspaces=tuple(
        WorkspaceEntry(
            workspace_id=ws_id,
            display_name=ws_id,
            root_path=f'C:/repos/{ws_id}',
        )
        for ws_id in ids
    ))


BASE = """\
schema_version = 2

[ignore]
patterns = ["node_modules/"]

[workspace."ws-alpha"]

[workspace."ws-alpha".ignore]
patterns = ["docs/tmp/"]

[workspace."ws-beta"]
"""


def test_comment_only_save_is_semantic_noop() -> None:
    change = classify_change(
        _doc(BASE), _doc('# provenance\n' + BASE), _registry('ws-alpha', 'ws-beta')
    )
    assert change.semantic_noop is True
    assert change.changed_workspaces == ()
    assert not (change.staged_refresh or change.staged_restart or change.staged_setup)


def test_one_stanza_edit_targets_one_workspace() -> None:
    edited = BASE.replace('patterns = ["docs/tmp/"]', 'patterns = ["docs/tmp/", "logs/"]')
    change = classify_change(_doc(BASE), _doc(edited), _registry('ws-alpha', 'ws-beta'))
    assert change.semantic_noop is False
    assert change.changed_workspaces == ('ws-alpha',)
    assert change.global_corpus_change is False


def test_archive_rules_change_only_their_workspace_and_empty_defaults_do_not_rebuild():
    table = '\n[workspace."ws-alpha".archive]\n'
    original = _doc(BASE)
    empty = _doc(BASE + table + 'sealed_globs = []\nlive_globs = []\n')
    assert classify_change(original, empty, _registry('ws-alpha', 'ws-beta')).semantic_noop
    changed = _doc(BASE + table + 'live_globs = ["docs/archive/README.md"]\n')
    change = classify_change(original, changed, _registry('ws-alpha', 'ws-beta'))
    assert change.changed_workspaces == ('ws-alpha',)
    assert not change.global_corpus_change
    assert not (change.staged_refresh or change.staged_restart or change.staged_setup)
    assert changed.stanzas['ws-alpha'].archive.live_globs == ('docs/archive/README.md',)


def test_source_routing_metadata_edit_targets_its_workspace() -> None:
    source = '''
[[workspace."ws-alpha".sources]]
name = "docs"
path = "docs"
purpose = "answers setup questions"
'''
    edited = source.replace('setup questions', 'deployment questions')

    change = classify_change(
        _doc(BASE + source),
        _doc(BASE + edited),
        _registry('ws-alpha', 'ws-beta'),
    )

    assert change.changed_workspaces == ('ws-alpha',)
    assert change.semantic_noop is False


def test_global_ignore_edit_touches_every_workspace() -> None:
    edited = BASE.replace('["node_modules/"]', '["node_modules/", "dist/"]')
    change = classify_change(_doc(BASE), _doc(edited), _registry('ws-alpha', 'ws-beta'))
    assert set(change.changed_workspaces) == {'ws-alpha', 'ws-beta'}
    assert change.global_corpus_change is True


def test_explicit_defaults_are_a_semantic_noop() -> None:
    edited = BASE + '''
[mcp]
rate_limit_per_min = 60
tool_timeout_sec = 30
'''
    change = classify_change(
        _doc(BASE), _doc(edited), _registry('ws-alpha', 'ws-beta')
    )
    assert change.semantic_noop is True


def test_index_geometry_edit_stages_refresh_not_rebuild() -> None:
    edited = BASE + '\n[index]\npath = "other-index.db"\n'
    change = classify_change(_doc(BASE), _doc(edited), _registry('ws-alpha', 'ws-beta'))
    assert change.staged_refresh is True
    assert change.changed_workspaces == ()
    assert change.global_corpus_change is False


@pytest.mark.parametrize(('table', 'key'), [
    ('daemon', 'keep_running = true'),
    ('mcp', 'rate_limit_per_min = 10'),
    ('live_reindex', 'quiet_window_ms = 500'),
    ('posture', 'trusted_principals = ["CodexSandboxUsers"]'),
    ('memory', 'similar_memory_hints = false'),
    ('maintenance', 'artifact_prune_enabled = false'),
])
def test_process_stable_edit_stages_restart(table: str, key: str) -> None:
    edited = BASE + f'\n[{table}]\n'
    change = classify_change(
        _doc(BASE), _doc(edited + key + '\n'), _registry('ws-alpha', 'ws-beta')
    )
    assert change.staged_restart is True
    assert change.changed_workspaces == ()


def test_setup_edit_stages_setup() -> None:
    edited = BASE + '\n[setup.daemon]\nport = 7999\n'
    change = classify_change(_doc(BASE), _doc(edited), _registry('ws-alpha', 'ws-beta'))
    assert change.staged_setup is True
    assert change.staged_restart is False


def test_new_stanza_counts_as_changed_workspace() -> None:
    edited = BASE + '\n[workspace."ws-gamma"]\n'
    change = classify_change(
        _doc(BASE), _doc(edited), _registry('ws-alpha', 'ws-beta', 'ws-gamma')
    )
    assert change.changed_workspaces == ('ws-gamma',)


def test_every_global_authority_table_has_a_response_class() -> None:
    assert GLOBAL_TABLE_NAMES == {
        'index', 'setup',
        'daemon', 'update', 'mcp', 'live_reindex',
        'memory', 'maintenance', 'posture',
    }
