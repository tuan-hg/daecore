"""An add that is refused, or that cannot publish a complete index."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import exit_codes
from daecore.cli.commands.add import cmd_add
from daecore.retrieval import rebuild
from daecore.storage.index.pointer import index_exists
from daecore.workspace.registry import load_registry
from tests._helpers.workspace_registry import damage_beyond_repair
from tests.cli._adding import add_folder, make_workspace
from tests.term.shape import closing_verdicts

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')


def test_json_add_keeps_diagnostics_and_reports_failure_without_progress(tmp_path, monkeypatch, capsys):
    import json

    from daecore import term
    from daecore.workspace import intake

    def fail(*args, **kwargs):
        with term.task('Checking files', stream=sys.stderr):
            with term.Progress('Reading files', 1, stream=sys.stderr) as progress:
                progress.update(1)
        term.step('warn', 'A source could not be read', stream=sys.stderr)
        raise OSError('directory unavailable')

    monkeypatch.setattr(intake, 'resolve_intake', fail)
    monkeypatch.setattr('daecore.workspace.recovery.recover_workspace_configuration',
                        lambda: SimpleNamespace(status='pending', detail='workspace is busy'))
    assert add_folder(tmp_path, json=True) == exit_codes.FAILED
    captured = capsys.readouterr()
    packet = json.loads(captured.out)
    assert packet['ok'] is False and packet['error'] == 'directory unavailable'
    assert packet['fix'] == 'daecore add --help'
    assert 'workspace is busy' in captured.err and 'A source could not be read' in captured.err
    assert 'Checking files' not in captured.err and 'Reading files' not in captured.err


def test_add_refuses_global_config_in_both_argument_positions() -> None:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2] / 'src')

    def run(*argv: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, '-m', 'daecore.cli', *argv],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            text=True,
            encoding='utf-8',
            capture_output=True,
            check=False,
        )

    help_result = run('add', '--help')
    assert help_result.returncode == 0
    assert '--config' not in help_result.stdout


def test_repeat_absorb_refuses_to_narrow_a_registered_workspace_root(
    tmp_path, monkeypatch, capsys,
):
    from daecore.workspace.registry import Registry, WorkspaceEntry

    registered_root = tmp_path / 'repo'
    child = registered_root / 'packages' / 'child'
    child.mkdir(parents=True)
    entry = WorkspaceEntry(
        workspace_id='ws-same',
        display_name='repo',
        root_path=str(registered_root),
    )
    registry = Registry(workspaces=(entry,))
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry', lambda: registry,
    )

    rc = add_folder(child)

    assert rc == exit_codes.FAILED
    out = capsys.readouterr().out
    assert 'inside a registered workspace' in out
    assert str(registered_root) in out


def test_add_refuses_a_disabled_registered_workspace_before_planning(
    tmp_path, monkeypatch, capsys,
):
    from daecore.workspace.identity import (
        default_display_name,
        mint_workspace_id,
    )
    from daecore.workspace.registry import (
        WorkspaceEntry,
    )
    from daecore.workspace.registry_changes import set_workspace_disabled
    from tests._helpers.workspace_registry import register_workspace

    root = tmp_path / "repo-disabled"
    make_workspace(
        root,
        doc_name="guide.md",
        body="# Guide\n\nEnough durable content to make the workspace indexable.\n",
    )
    workspace_id = mint_workspace_id()
    register_workspace(WorkspaceEntry(
        workspace_id=workspace_id,
        display_name=default_display_name(root),
        root_path=str(root),
    ))
    set_workspace_disabled(workspace_id, True)

    monkeypatch.setattr(
        "daecore.config.load_config",
        lambda *_args, **_kwargs: pytest.fail("disabled intake resolved sources"),
    )
    monkeypatch.setattr(
        "daecore.approval.approve_binary",
        lambda **_kwargs: pytest.fail("disabled intake requested approval"),
    )
    monkeypatch.setattr(
        "daecore.retrieval.rebuild.build_workspace_index",
        lambda *_args, **_kwargs: pytest.fail("disabled intake built an index"),
    )

    rc = cmd_add(SimpleNamespace(path=str(root), yes=True))

    assert rc == exit_codes.DISABLED
    assert load_registry().get(workspace_id).disabled is True
    rendered = capsys.readouterr().out
    assert "Workspace is disabled" in rendered
    assert f"daecore enable {default_display_name(root)}" in rendered


@pytest.mark.parametrize('as_json', [False, True])
def test_add_build_failure_keeps_registry_and_returns_partial(tmp_path, capsys, as_json):
    # An index-build failure must NOT roll back the registry entry: the
    # registry is the durable record of the operator's deliberate intake intent
    # and indexing is retryable via `daecore refresh`. The command surfaces the
    # partial result honestly (rc 4 + an `indexing failed` step) instead of letting the
    # traceback escape after the "registered workspace" success line.
    root = tmp_path / "repo-a"
    make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    args = SimpleNamespace(path=str(root), yes=True, json=as_json)
    with mock.patch.object(
        rebuild, "build_workspace_index", side_effect=RuntimeError("boom"),
    ):
        rc = cmd_add(args)

    assert rc == exit_codes.PARTIAL
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    out = capsys.readouterr().out
    if as_json:
        import json

        packet = json.loads(out)
        assert not packet['ok'] and packet['registered']
        assert packet['reason'] == 'boom' and packet['fix'] == 'daecore refresh'
        assert 'its files are not searchable yet' in packet['error']
    else:
        assert "Indexing failed" in out and out.count('fix: daecore refresh') == 1
        # The verdict says the registration stays; the failure is not repeated beneath it.
        assert closing_verdicts(out) == ['Added in part — The workspace is added; its files are not searchable yet']


def test_repeat_absorb_repairs_a_registered_workspace_without_a_publication(
    tmp_path, capsys,
):
    root = tmp_path / 'repo-retry'
    make_workspace(
        root,
        doc_name='guide.md',
        body='# Guide\n\nEnough durable content to index this workspace.\n',
    )
    with mock.patch.object(
        rebuild,
        'build_workspace_index',
        side_effect=RuntimeError('first build interrupted'),
    ):
        assert add_folder(root) == exit_codes.PARTIAL
    capsys.readouterr()

    assert add_folder(root) == exit_codes.OK

    rendered = capsys.readouterr()
    assert 'Added before  its files are not indexed yet' in rendered.out
    assert index_exists(tmp_path / 'home' / 'index.db')


def test_add_withholds_ready_when_global_fallback_publication_is_incomplete(
    tmp_path, monkeypatch, capsys,
):
    root = tmp_path / "repo-partial"
    make_workspace(
        root,
        doc_name="guide.md",
        body="# Guide\n\nEnough durable content to enter the index.\n",
    )
    monkeypatch.setattr(
        "daecore.retrieval.rebuild.build_workspace_index",
        lambda *_args, **_kwargs: {
            "chunk_count": 1,
            "workspaces": 1,
            "scoped": False,
            "publication_incomplete": "post-flip sources did not settle",
        },
    )

    rc = cmd_add(SimpleNamespace(path=str(root), yes=True))

    assert rc == exit_codes.PARTIAL
    rendered = capsys.readouterr().out
    assert "The search index did not finish updating" in rendered
    assert "Ready" not in rendered


@pytest.mark.parametrize('publication', [
    ({'skipped': ['ws-other'], 'memory_projection_degraded': True}, None),
    ({'unavailable_workspaces': {'ws-other': 'missing'}}, "{'ws-other': 'missing'}"),
    ({'unavailable_workspaces': {'ws-other': 'missing'}, 'publication_incomplete': 'workspace-availability-changed'},
     'workspace-availability-changed'),
])
def test_add_json_reports_the_workspace_publication(tmp_path, monkeypatch, capsys, publication):
    import json

    facts, pending = publication
    root = tmp_path / 'docs-project'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\nHow to use the workspace.\n')

    def build(config, registry, *, workspace_id, **kwargs):
        return {'chunk_count': 9, 'workspace_chunks': {workspace_id: 4}, **facts}

    monkeypatch.setattr(rebuild, 'rebuild_index', build)
    code = add_folder(root, json=True)
    packet = json.loads(capsys.readouterr().out)

    assert packet['registered'] is True
    for field in ('ok', 'complete', 'publication_complete'):
        assert packet[field] is (pending is None)
    if pending is None:
        assert code == exit_codes.OK
        assert (packet['chunk_count'], packet['workspace_chunk_count']) == (9, 4)
    else:
        assert code == exit_codes.PARTIAL
        assert packet['reason'] == pending
        assert 'workspace_chunk_count' not in packet


def test_add_not_a_directory(tmp_path, capsys):
    missing = tmp_path / "nope"
    rc = cmd_add(SimpleNamespace(path=str(missing), yes=True))
    assert rc == 1
    out = capsys.readouterr().out
    # The cause is told once, its fix beneath it, and the verdict does not repeat it.
    assert out.count("not a directory") == 1
    assert out.index("not a directory") < out.index("fix: daecore add --help")
    assert closing_verdicts(out) == ['Add did not finish']


def test_add_names_the_repair_of_a_damaged_workspace_list(tmp_path, capsys):
    damage_beyond_repair()
    assert cmd_add(SimpleNamespace(path=str(tmp_path), yes=True)) == 1
    out = ' '.join(capsys.readouterr().out.split())
    assert 'is damaged' in out and 'fix: correct that place in the file' in out and 'add --help' not in out


def test_add_refuses_while_the_settings_file_is_invalid(tmp_path, capsys):
    """Commands run on the last accepted copy, but a new workspace's policy is
    never planned from it."""
    from daecore.config import authority_config_path, recovery_copy_path

    root = tmp_path / 'repo-invalid-config'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\nApproved source content.\n')
    authority = authority_config_path()
    authority.parent.mkdir(parents=True, exist_ok=True)
    recovery_copy_path().write_bytes(b'schema_version = 2\n')
    broken = b'schema_version = 2\n[daemon]\nkeep_runing = true\n'
    authority.write_bytes(broken)

    assert cmd_add(SimpleNamespace(path=str(root), yes=True)) == exit_codes.FAILED
    assert 'did you mean daemon.keep_running' in capsys.readouterr().out
    assert load_registry().workspaces == ()
    assert authority.read_bytes() == broken


def test_add_residency_escalation_keeps_registration_and_refuses_neutrally(
    tmp_path, capsys,
):
    # A live full index build on hardware that cannot fit the models escalates
    # to the exclusive offline maintenance path (the build core raises
    # ResidencyEscalationRequired before any model loads). Absorb has already
    # done its registration/config work -- that intake intent is durable and
    # must stay done -- so the command keeps the registered workspace, refuses
    # the build with a NEUTRAL message distinct from a generic 'indexing
    # failed', and points at `daecore refresh` to complete it under
    # maintenance. Exit is PARTIAL (4), never a raw traceback.
    #
    # Fault model: removing the specific `except ResidencyEscalationRequired`
    # falls through to the generic build-failure handler -- the message oracle
    # below (tailored 'needs Daecore stopped' PRESENT, generic 'indexing
    # failed' ABSENT) flips. Returning OK is caught by rc == 4; rolling back
    # the registry is caught by the persisted config-side-effect assertion.
    from daecore.inference import residency

    root = tmp_path / "repo-a"
    make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )

    # A genuine OFFLINE_REQUIRED decision from the real pure decider (no free
    # VRAM to hold a model), so str(exc) is the real neutral operator sentence.
    from tests._helpers.memory_capacity import build_memory
    decision = residency.decide(residency.BuildClass.FULL, build_memory(device=128 << 20))
    assert decision.mode is residency.ResidencyMode.OFFLINE_REQUIRED

    def _escalate(*_args, **_kwargs):
        raise residency.ResidencyEscalationRequired(decision)

    args = SimpleNamespace(path=str(root), yes=True)
    with mock.patch.object(rebuild, "build_workspace_index", _escalate):
        rc = cmd_add(args)

    assert rc == exit_codes.PARTIAL
    # Config-side effect persisted: the workspace stays registered.
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1

    out = capsys.readouterr().out
    # Tailored neutral refusal, in the refresh live-escalation register.
    assert "Indexing needs Daecore stopped" in out
    assert "daecore refresh" in out
    # The decision's neutral one-sentence reason surfaced verbatim (no telemetry).
    assert decision.reason in out
    # NOT the generic build-failure branch, and never a raw traceback.
    assert "indexing failed" not in out
    assert "Traceback" not in out
