"""A workspace's background turns make progress past files that must keep their marks."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from daecore import file_probe
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval import sweep
from daecore.storage.index import file_ledger
from tests.indexing.test_sweep import _NOTE, _T0, _embed, _marked, _opens, _Workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


@pytest.mark.parametrize('prefix', ['ready', 'retry delayed', 'unexaminable'])
def test_a_drain_settles_every_runnable_page_in_path_order_and_returns_counts(tmp_path, monkeypatch, prefix):
    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    keys = [f'docs/{i:03}.md' for i in range(105)]
    for key in reversed(keys):
        workspace.write(key, _NOTE)
    assert set(workspace.sweep(_T0).due) == set(keys)
    waiting = set(keys[:65]) if prefix != 'ready' else set()
    policy = workspace.policy()
    with workspace.connect() as conn:
        if prefix == 'retry delayed':
            file_ledger.write_files(conn, [
                replace(file_ledger.read_file(conn, 'ws-a', key), attempt_cause='sharing_violation', attempt_count=1,
                        attempted_at=_T0.isoformat(), next_attempt_at='2026-11-25T00:00:00Z') for key in waiting
            ])
            conn.commit()
        elif prefix == 'unexaminable':
            examined = set()
            blocked = {workspace.root / key for key in waiting}
            original = file_probe.path_stat

            def stat(path, **kwargs):
                if path in blocked:
                    assert path not in examined, 'a still-marked file took a second turn during the same drain'
                    examined.add(path)
                    raise PermissionError(13, 'denied', str(path))
                return original(path, **kwargs)

            monkeypatch.setattr(file_probe, 'path_stat', stat)
        with _opens() as opened:
            counts = sweep.drain(workspace.config, conn, 'ws-a', workspace.root, sources=workspace.sources(),
                                 policy_sha256=policy.policy_hash, ignore_rules=WorkspaceIgnore(workspace.root),
                                 embed=_embed, now=_T0)
        rows = file_ledger.read_files(conn, 'ws-a')

    successful = [key for key in keys if key not in waiting]
    assert [name for name in opened if name.endswith('.md')] == [Path(key).name for key in successful]
    assert {key for key, row in rows.items() if row.pending is not None} == waiting
    assert all(rows[key].verdict == 'indexed' for key in successful)
    expected = {'indexed': len(successful)}
    if prefix == 'unexaminable':
        expected['unexamined'] = len(waiting)
    assert counts == expected


def test_a_drain_leaves_a_new_mark_behind_its_cursor_and_skips_a_later_key_now_held(tmp_path):
    keys = ['docs/a.md', 'docs/b.md', 'docs/c.md']
    workspace = _Workspace(tmp_path, dict.fromkeys(keys, _NOTE))
    for key in keys:
        workspace.write(key, _NOTE + b'edited')
    assert set(workspace.sweep(_T0).due) == set(keys)
    actions = []
    with workspace.connect() as conn:
        def finished(key, action):
            actions.append((key, action))
            if key == keys[0]:
                file_ledger.mark(conn, 'ws-a', {keys[0]: 'read', keys[1]: 'held'}, _T0.isoformat())
                conn.commit()

        counts = sweep.drain(workspace.config, conn, 'ws-a', workspace.root, sources=workspace.sources(),
                             policy_sha256=workspace.policy().policy_hash, ignore_rules=WorkspaceIgnore(workspace.root),
                             embed=_embed, now=_T0, on_turn=finished)
        rows = file_ledger.read_files(conn, 'ws-a')

    assert actions == [(keys[0], 'indexed'), (keys[2], 'indexed')]
    assert counts == {'indexed': 2}
    assert [rows[key].pending for key in keys] == ['read', 'held', None]


def test_an_interrupted_drain_preserves_the_first_confirmation_and_its_sweep_request(tmp_path):
    first, second = 'docs/a.md', 'notes/b.md'
    workspace = _Workspace(tmp_path, {first: _NOTE, second: _NOTE})
    # Each declaration lost its last file, so neither turn alone can prove the loss.
    for key in (first, second):
        (workspace.root / key).unlink()
    _marked(workspace, first, second)
    requested = workspace.workspace().sweep_requested

    def stop(key, action):
        assert (key, action) == (first, 'confirm')
        raise InterruptedError('stop after the first confirmation')

    with workspace.connect() as conn, pytest.raises(InterruptedError, match='stop after the first confirmation'):
        sweep.drain(workspace.config, conn, 'ws-a', workspace.root, sources=workspace.sources(),
                    policy_sha256=workspace.policy().policy_hash, ignore_rules=WorkspaceIgnore(workspace.root),
                    embed=_embed, now=_T0, on_turn=stop)

    with workspace.connect() as reopened:
        rows = file_ledger.read_files(reopened, 'ws-a')
        state = file_ledger.read_workspace(reopened, 'ws-a')
    assert rows[first].pending == 'confirm'
    assert rows[second].pending == 'read'
    assert state.sweep_requested == requested + 1
    assert state.sweep_covered < state.sweep_requested
