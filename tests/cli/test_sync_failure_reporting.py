"""What a failed catch-up says about the installation it left behind."""
from types import SimpleNamespace
from unittest.mock import patch

from daecore.cli import exit_codes
from daecore.cli.sync_commands import cmd_sync
from tests.cli.test_sync_command import _args, _catchup_home


def test_a_partial_sync_does_not_deny_the_work_it_already_did(
    tmp_path, monkeypatch, capsys,
):
    native = SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=tmp_path / 'codex',
        readable=True,
    )
    with (
        _catchup_home(tmp_path, monkeypatch, native=(native,)),
        patch(
            'daecore.cli.retrieval_commands.refresh.cmd_refresh',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.memory.native_import.import_native_memory_sources',
            side_effect=RuntimeError('mirror failed'),
        ),
    ):
        assert cmd_sync(_args()) == exit_codes.PARTIAL

    captured = capsys.readouterr()
    rendered = captured.out + captured.err
    assert 'only some applicable sources synchronized' in rendered
    assert 'no state changed' not in rendered
    assert 'daecore sync connect' not in rendered
    assert 'daecore sync' in rendered


def test_a_failed_mirror_with_no_corpus_does_not_claim_corpus_success(
    tmp_path, monkeypatch, capsys,
):
    native = SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=tmp_path / 'codex',
        readable=True,
    )
    with (
        _catchup_home(tmp_path, monkeypatch, entries=(), native=(native,)),
        patch(
            'daecore.memory.native_import.import_native_memory_sources',
            side_effect=RuntimeError('mirror failed'),
        ),
    ):
        assert cmd_sync(_args()) == exit_codes.FAILED

    rendered = capsys.readouterr().err
    assert 'the corpus is reconciled' not in rendered
    assert 'native' in rendered.lower()
