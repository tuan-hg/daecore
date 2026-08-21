"""What a failed catch-up says about the installation it left behind."""
from types import SimpleNamespace
from unittest.mock import patch

from daecore.cli import exit_codes
from daecore.cli.sync_commands import cmd_sync
from tests.cli.test_sync_command import _args, _registered_workspace


def test_a_failed_sync_does_not_deny_the_work_it_already_did(capsys):
    """The corpus is refreshed before native memory is mirrored.

    So a native-memory failure arrives with the corpus already reconciled.
    Telling the operator nothing changed there is a claim about their
    installation that is simply false.
    """
    with (
        _registered_workspace(),
        patch(
            'daecore.cli.retrieval_commands.refresh.cmd_refresh',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.cli.memory_commands.verbs.cmd_memory_sync_native',
            return_value=exit_codes.FAILED,
        ),
    ):
        assert cmd_sync(_args()) == exit_codes.FAILED

    rendered = capsys.readouterr().err
    assert 'native memory did not synchronize' in rendered
    assert 'the corpus is reconciled; native memory is not' in rendered
    assert 'no state changed' not in rendered


def test_a_failed_mirror_with_no_corpus_claims_no_corpus_work(capsys):
    """With no registered workspace there is no corpus stage at all.

    The failure report then must not assert the corpus is reconciled --
    the same false claim as before, in the other direction.
    """
    with (
        patch(
            'daecore.workspace.registry.load_registry',
            return_value=SimpleNamespace(enabled_workspaces=lambda: ()),
        ),
        patch(
            'daecore.cli.memory_commands.verbs.cmd_memory_sync_native',
            return_value=exit_codes.FAILED,
        ),
    ):
        assert cmd_sync(_args()) == exit_codes.FAILED

    rendered = capsys.readouterr().err
    assert 'native memory did not synchronize' in rendered
    assert 'the corpus is reconciled' not in rendered
    assert 'no corpus to reconcile' in rendered
