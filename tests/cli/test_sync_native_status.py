from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import patch

from daecore.cli import exit_codes
from daecore.cli.sync_commands import cmd_sync


def test_sync_status_does_not_offer_new_source_consent_for_a_detached_source(
    tmp_path, monkeypatch, capsys,
) -> None:
    """--confirm-detected skips known detached sources, so status must not
    advertise it as a fix for one."""
    memories = tmp_path / 'user-home' / '.codex' / 'memories'
    memories.mkdir(parents=True)
    (memories / 'raw_memories.md').write_text('remembered', encoding='utf-8')
    monkeypatch.setenv('HOME', str(tmp_path / 'user-home'))
    monkeypatch.setenv('USERPROFILE', str(tmp_path / 'user-home'))
    monkeypatch.delenv('CODEX_HOME', raising=False)
    with (
        patch(
            'daecore.daemon.sync_policy.read_sync_policy',
            return_value=SimpleNamespace(automatic=True, source='default'),
        ),
        patch(
            'daecore.daemon.status.build_snapshot',
            return_value={'alive': False},
        ),
        patch(
            'daecore.memory.native_import.consent_state',
            return_value={'imported:codex': {'enabled': False}},
        ),
    ):
        rc = cmd_sync(argparse.Namespace(sync_mode='status', config=None))

    rendered = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'unconsented native source' not in rendered
    assert 'daecore memory sync-native --confirm-detected' not in rendered
