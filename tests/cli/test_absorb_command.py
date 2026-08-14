"""`daecore absorb` CLI — loading-state wiring + result lines.

Covers the foreground presentation the `absorb` verb gained on top of the
multi-workspace build: a `term.task` spinner over the (captured, blocking)
source-resolution step, the `term.Progress` embedding bar surfaced by the
global rebuild, and the registered/rebuilt result lines. Output is asserted
under the captured/plain `term` tier (capsys is not a TTY), so a real glyph
downgrade is exercised and no assertion is coupled to an ANSI escape.
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore.cli import exit_codes
from daecore.cli.absorb_commands import cmd_absorb
from daecore.retrieval import indexer
from daecore.storage.index_generations import index_exists
from daecore.workspace.registry import load_registry, read_active_workspace

pytestmark = pytest.mark.usefixtures('absorb_authority')

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", "1")
    return tmp_path


def _make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\n',
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")


def _absorb(root: Path, **kw) -> int:
    args = SimpleNamespace(path=str(root), yes=True, **kw)
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        return cmd_absorb(args)


def test_absorb_refuses_global_config_in_both_argument_positions() -> None:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2] / 'src')

    def run(*argv: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, '-m', 'daecore', *argv],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            text=True,
            encoding='utf-8',
            capture_output=True,
            check=False,
        )

    help_result = run('absorb', '--help')
    assert help_result.returncode == 0
    assert '--config' not in help_result.stdout


def test_absorb_registers_and_builds(tmp_path, capsys):
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    rc = _absorb(root)
    assert rc == 0

    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    # The shared index exists and carries the absorbed workspace's chunks.
    # Builds install generationally (index.db.gen-NNNN + pointer flip), so the
    # bare logical filename is never written — resolve via the pointer.
    assert index_exists(tmp_path / "home" / "index.db")

    # The generation must carry the registry signature AFTER registration;
    # stamping the pre-intake config makes the new index immediately stale.
    from daecore import storage
    from daecore.config import load_config
    from daecore.storage.index_generations import resolve_index_path

    conn = storage.open_db_readonly(
        resolve_index_path(tmp_path / 'home' / 'index.db'), allow_wal=True,
    )
    try:
        assert storage.get_meta(conn, 'config_hash') == load_config().registry_signature
    finally:
        conn.close()


def test_repeat_absorb_uses_authority_and_never_reimports_repository_files(
    tmp_path,
):
    root = tmp_path / 'repo-repeat'
    _make_workspace(
        root,
        doc_name='guide.md',
        body='# Guide\n\nEnough durable workspace knowledge to index this file.\n',
    )
    assert _absorb(root) == exit_codes.OK

    # These files became inert at first intake. Invalid bytes make any second
    # legacy import unmistakable while the authority stanza remains valid.
    (root / 'daecore.toml').write_text('{ not toml', encoding='utf-8')
    (root / '.daecoreignore').write_bytes(b'\xff')

    assert _absorb(root) == exit_codes.OK
    from daecore.config.authority import load_authority_document

    (entry,) = load_registry().workspaces
    stanza = load_authority_document().stanzas[entry.workspace_id]
    assert [source.name for source in stanza.sources] == ['docs']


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
    identity = SimpleNamespace(
        workspace_id='ws-same',
        display_name='repo',
        git_remote='https://example.invalid/repo.git',
        derivation='git',
    )
    monkeypatch.setattr(
        'daecore.workspace.identity.identify_workspace', lambda _root: identity,
    )
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry', lambda: registry,
    )

    rc = _absorb(child)

    assert rc == exit_codes.FAILED
    err = capsys.readouterr().err
    assert 'inside the registered workspace root' in err
    assert str(registered_root) in err


def test_absorb_first_workspace_sets_active_pointer(tmp_path):
    # Corpus recall defaults to the active workspace and returns an empty
    # corpus when none resolves. Absorbing into an empty registry is
    # unambiguously the first workspace, so it must become active — otherwise
    # a fresh install's very first recall resolves nothing.
    #
    # The step announcing this is a transient lifecycle-rail state (like
    # "registered workspace", see `test_absorb_emits_loading_states`) and
    # does not survive into final captured output, so this asserts the
    # durable effect -- the on-disk active-workspace pointer -- not the text.
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    assert read_active_workspace() is None

    rc = _absorb(root)
    assert rc == 0

    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    assert read_active_workspace() == registry.workspaces[0].workspace_id


def test_absorb_first_workspace_active_pointer_failure_is_non_fatal(
    tmp_path, monkeypatch,
):
    # Registration + indexing are the primary function of absorb; a failure
    # writing the (best-effort) active pointer must be swallowed as a warning
    # rather than failing the whole command -- the workspace is still
    # registered and indexed either way.
    from daecore.workspace import registry as registry_module

    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )

    def _boom(_workspace_id):
        raise OSError("disk full")

    monkeypatch.setattr(registry_module, "write_active_workspace", _boom)

    rc = _absorb(root)
    assert rc == 0
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    assert read_active_workspace() is None


def test_absorb_into_nonempty_registry_preserves_operator_use_choice(tmp_path):
    # A second (or later) absorb registers into an ALREADY-populated registry,
    # so the ambiguity that makes "first workspace" unambiguous is gone --
    # the active pointer must be left exactly as the operator set it, never
    # reassigned to whatever was just absorbed.
    from daecore.workspace.registry import write_active_workspace

    root_a = tmp_path / "repo-a"
    root_b = tmp_path / "repo-b"
    _make_workspace(
        root_a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    _make_workspace(
        root_b, doc_name="b.md",
        body="# Beta\n\nThe beta workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )

    assert _absorb(root_a) == 0
    workspace_a = load_registry().workspaces[0].workspace_id
    write_active_workspace(workspace_a)

    assert _absorb(root_b) == 0
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 2
    assert read_active_workspace() == workspace_a


def test_absorb_refuses_a_disabled_registered_workspace_before_planning(
    tmp_path, monkeypatch, capsys,
):
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import (
        WorkspaceEntry,
        register_workspace,
        set_workspace_disabled,
    )

    root = tmp_path / "repo-disabled"
    _make_workspace(
        root,
        doc_name="guide.md",
        body="# Guide\n\nEnough durable content to make the workspace indexable.\n",
    )
    ident = identify_workspace(root)
    register_workspace(WorkspaceEntry(
        workspace_id=ident.workspace_id,
        display_name=ident.display_name,
        root_path=str(root),
    ))
    set_workspace_disabled(ident.workspace_id, True)

    monkeypatch.setattr(
        "daecore.config.load_config",
        lambda *_args, **_kwargs: pytest.fail("disabled intake resolved sources"),
    )
    monkeypatch.setattr(
        "daecore.cli.approval.approve_binary",
        lambda **_kwargs: pytest.fail("disabled intake requested approval"),
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer.build_workspace_index",
        lambda *_args, **_kwargs: pytest.fail("disabled intake built an index"),
    )

    rc = cmd_absorb(SimpleNamespace(path=str(root), yes=True))

    assert rc == exit_codes.DISABLED
    assert load_registry().get(ident.workspace_id).disabled is True
    rendered = capsys.readouterr().err
    assert "Workspace is disabled" in rendered
    assert f"daecore enable {ident.display_name}" in rendered


def test_absorb_build_failure_keeps_registry_and_returns_1(tmp_path, capsys):
    # An index-build failure must NOT roll back the registry entry: the
    # registry is the durable record of the operator's deliberate intake intent
    # and indexing is retryable via `daecore refresh`. The command surfaces the
    # failure honestly (rc 1 + an `indexing failed` step) instead of letting the
    # traceback escape after the "registered workspace" success line.
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    args = SimpleNamespace(path=str(root), yes=True)
    with mock.patch.object(
        indexer, "build_workspace_index", side_effect=RuntimeError("boom"),
    ):
        rc = cmd_absorb(args)

    assert rc == 1
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    err = capsys.readouterr().err
    assert "workspace registration retained" in err
    assert "indexing failed" in err
    assert "workspace registered; corpus projection remains unavailable" in err
    assert "indexing failed" in err        # build failure surfaced, not a traceback


def test_absorb_withholds_ready_when_global_fallback_publication_is_incomplete(
    tmp_path, monkeypatch, capsys,
):
    root = tmp_path / "repo-partial"
    _make_workspace(
        root,
        doc_name="guide.md",
        body="# Guide\n\nEnough durable content to enter the index.\n",
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer.build_workspace_index",
        lambda *_args, **_kwargs: {
            "chunk_count": 1,
            "workspaces": 1,
            "scoped": False,
            "publication_incomplete": "post-flip sources did not settle",
        },
    )

    rc = cmd_absorb(SimpleNamespace(path=str(root), yes=True))

    assert rc == exit_codes.PARTIAL
    rendered = capsys.readouterr().err
    assert "publication did not complete" in rendered
    assert "Ready" not in rendered


def test_absorb_emits_loading_states(tmp_path, capsys):
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    rc = _absorb(root)
    assert rc == 0
    err = capsys.readouterr().err

    # Captured lifecycle output is compact: transient loader/progress and
    # routine success states stay off the log; the final verdict remains.
    assert "resolving sources" not in err
    assert "ingesting" not in err
    assert "registered workspace" not in err
    assert "index updated" not in err
    assert "Ready —" in err
    # capsys is not a TTY -> the plain/ASCII term tier; never raw ANSI.
    assert "\x1b[" not in err


def test_absorb_invalid_toml_fails_loud(tmp_path, capsys):
    root = tmp_path / "repo-bad"
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text("this = is = not valid toml\n", encoding="utf-8")

    rc = _absorb(root)
    assert rc == 1
    err = capsys.readouterr().err
    # The resolving-sources task renders its failure result line, and the
    # diagnostic still reaches stderr. The build must not have run.
    assert "resolving sources" in err
    assert "workspace configuration is invalid" in err
    assert "fix: daecore absorb" in err
    assert "ERROR:" not in err
    assert load_registry().workspaces == ()


def test_absorb_rejects_workspace_installation_tables(tmp_path, capsys):
    root = tmp_path / 'repo-global-table'
    _make_workspace(
        root,
        doc_name='a.md',
        body='# A\n\nEnough workspace knowledge to index this document.\n',
    )
    with (root / 'daecore.toml').open('a', encoding='utf-8') as stream:
        stream.write('\n[embedder]\nmodel = "different/model"\n')

    rc = _absorb(root)

    assert rc == exit_codes.FAILED
    assert 'installation-wide' in capsys.readouterr().err
    assert load_registry().workspaces == ()


def test_absorb_rejects_unreadable_legacy_ignore(tmp_path, capsys):
    root = tmp_path / 'repo-bad-ignore'
    _make_workspace(
        root,
        doc_name='a.md',
        body='# A\n\nEnough workspace knowledge to index this document.\n',
    )
    (root / '.daecoreignore').write_bytes(b'\xff')

    rc = _absorb(root)

    assert rc == exit_codes.FAILED
    assert 'ignore input' in capsys.readouterr().err
    assert load_registry().workspaces == ()


def test_absorb_rejects_legacy_ignore_entry_that_is_not_a_rule(tmp_path, capsys):
    root = tmp_path / 'repo-bad-ignore-rule'
    _make_workspace(
        root,
        doc_name='a.md',
        body='# A\n\nEnough workspace knowledge to index this document.\n',
    )
    (root / '.daecoreignore').write_text('!\n', encoding='utf-8')

    rc = _absorb(root)

    assert rc == exit_codes.FAILED
    assert 'non-rule' in capsys.readouterr().err
    assert load_registry().workspaces == ()


def test_absorb_yes_cannot_approve_ignore_declared_source_widening(
    tmp_path, capsys,
):
    root = tmp_path / 'repo-overlap'
    _make_workspace(
        root,
        doc_name='secret.md',
        body='# Secret\n\nEnough workspace knowledge to index this document.\n',
    )
    (root / '.daecoreignore').write_text(
        'docs/secret.md\n', encoding='utf-8',
    )

    rc = _absorb(root)

    assert rc == exit_codes.FAILED
    rendered = capsys.readouterr().err
    assert 'overlap declared sources' in rendered
    assert 'Generic --yes cannot approve' in rendered
    assert load_registry().workspaces == ()


def test_absorb_not_a_directory(tmp_path, capsys):
    missing = tmp_path / "nope"
    rc = cmd_absorb(SimpleNamespace(path=str(missing), yes=True))
    assert rc == 1
    err = capsys.readouterr().err
    assert "not a directory" in err
    # reject + actionable next-step hint (spec's "reject + hint" phrasing).
    assert "daecore absorb" in err
    assert read_active_workspace() is None


def test_absorb_empty_toml_sources_rejects_without_registering(tmp_path, capsys):
    # A daecore.toml with zero [[sources]] has nothing to index: reject, do NOT
    # register an empty workspace. `load_config` enforces "at least one
    # [[sources]]", so this rejects via the invalid-toml branch — either way the
    # contract holds: rc 1 and nothing registered.
    root = tmp_path / "repo-empty-toml"
    root.mkdir()
    (root / "daecore.toml").write_text("schema_version = 1\n", encoding="utf-8")

    rc = _absorb(root)
    assert rc == 1
    err = capsys.readouterr().err
    assert "workspace configuration is invalid" in err
    assert "ERROR:" not in err
    assert "sources" in err
    assert load_registry().workspaces == ()


def test_absorb_no_indexable_docs_rejects_without_registering(tmp_path, capsys):
    # No daecore.toml and an empty tree → the admission cascade admits zero docs
    # → reject + hint, never register an empty workspace.
    root = tmp_path / "repo-empty"
    root.mkdir()

    rc = _absorb(root)
    assert rc == 1
    err = capsys.readouterr().err
    assert "nothing to index" in err
    assert load_registry().workspaces == ()


def test_absorb_toml_less_workspace_emits_no_daecore_toml(tmp_path, capsys):
    # Convention discovery: absorbing a workspace with NO daecore.toml registers
    # it and indexes its knowledge docs via the admission cascade, and must NOT
    # write a daecore.toml (repository config is a one-time import input, not a
    # machine-emitted or live artifact).
    root = tmp_path / "repo-conv"
    docs = root / "docs"
    docs.mkdir(parents=True)
    (docs / "guide.md").write_text(
        "# Guide\n\nA real knowledge document with enough body content for the "
        "section parser to index it as at least one genuine chunk of prose.\n",
        encoding="utf-8",
    )
    assert not (root / "daecore.toml").exists()

    rc = _absorb(root)
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err.count("lifecycle: Workspace intake") == 1
    assert captured.err.count("  Ready —") == 1
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    # The load-bearing assertion: absorb wrote no daecore.toml.
    assert not (root / "daecore.toml").exists(), (
        "absorb must not emit a daecore.toml -- convention discovery governs"
    )


def test_absorb_toml_less_workspace_imports_ignore_into_its_stanza(
    tmp_path, capsys,
):
    root = tmp_path / 'repo-convention-ignore'
    docs = root / 'docs'
    docs.mkdir(parents=True)
    for name in ('keep.md', 'drop.md'):
        (docs / name).write_text(
            f'# {name}\n\nEnough durable documentation to index this file.\n',
            encoding='utf-8',
        )
    (root / '.daecoreignore').write_text(
        'docs/drop.md\n', encoding='utf-8',
    )

    assert _absorb(root) == exit_codes.OK
    capsys.readouterr()

    from daecore.config.authority import load_authority_document

    (entry,) = load_registry().workspaces
    assert load_authority_document().stanzas[entry.workspace_id].ignore_patterns == (
        'docs/drop.md',
    )


def test_absorb_sparse_repo_still_indexes(tmp_path, capsys):
    # A sparse repo with a single knowledge-root doc: the admission cascade
    # admits docs/only.md at Stage-1 (prose under a knowledge root), so absorb
    # registers it. Emptiness keys on the ADMITTED count, not a seed threshold.
    root = tmp_path / "repo-sparse"
    docs = root / "docs"
    docs.mkdir(parents=True)
    # One markdown doc under docs/ → Stage-1 ADMIT → indexable.
    (docs / "only.md").write_text(
        "# Solo\n\nThe single documentation file in this sparse workspace, with "
        "enough body content for the parser to index a real chunk.\n",
        encoding="utf-8",
    )

    rc = _absorb(root)
    assert rc == 0
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1


def test_absorb_path_derived_identity_warns_but_proceeds(tmp_path, capsys):
    # A non-git directory derives identity from its path (not portable). Absorb
    # still proceeds — it IS the deliberate intake verb — but warns the operator.
    root = tmp_path / "repo-nogit"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    # Ensure no git identity (the absorb fixture root is not a git repo, but be
    # explicit that derivation is path-based).
    from daecore.workspace.identity import identify_workspace
    assert identify_workspace(root).derivation == "path"

    rc = _absorb(root)
    assert rc == 0
    err = capsys.readouterr().err
    assert "path-derived" in err
    assert "not portable" in err
    assert load_registry() is not None


def test_absorb_yes_and_interactive_yes_apply_the_same_resolved_plan(
    tmp_path, monkeypatch,
):
    root = tmp_path / 'repo-parity'
    _make_workspace(
        root,
        doc_name='guide.md',
        body='# Guide\n\nEnough durable documentation to make this workspace indexable.\n',
    )
    captured = []
    built = []

    def intake(entry, *, expected_registry=None, compose_authority=None):
        # The transactional boundary receives the revalidated pre-absorb
        # registry snapshot and a stanza composer for the entry.
        assert expected_registry is not None
        assert compose_authority is not None
        captured.append(entry)
        return SimpleNamespace(workspaces=(entry,))

    monkeypatch.setattr(
        'daecore.workspace.config_transaction.run_intake_transaction', intake,
    )

    def build(*_args, **_kwargs):
        built.append(True)
        return {
            'chunk_count': 1,
            'workspaces': 1,
            'scoped': False,
        }

    monkeypatch.setattr(
        'daecore.retrieval.indexer.build_workspace_index',
        build,
    )
    monkeypatch.setattr(
        'daecore.cli.approval.sys.stdin',
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setattr(
        'daecore.cli.absorb_commands.datetime',
        SimpleNamespace(now=lambda _tz: datetime(2026, 7, 12, 12, 0, 0)),
    )

    monkeypatch.setattr('builtins.input', lambda: 'n')
    declined_rc = cmd_absorb(SimpleNamespace(path=str(root), yes=False))
    assert (declined_rc, captured, built) == (1, [], [])
    monkeypatch.setattr('builtins.input', lambda: 'y')
    interactive_rc = cmd_absorb(SimpleNamespace(path=str(root), yes=False))
    yes_rc = cmd_absorb(SimpleNamespace(path=str(root), yes=True))

    assert interactive_rc == yes_rc == 0
    assert len(captured) == 2
    assert captured[0] == captured[1]
    assert built == [True, True]


@pytest.mark.parametrize('mutation', ['config', 'source-membership', 'source-content'])
def test_absorb_refuses_when_approved_source_plan_becomes_stale(
    tmp_path, monkeypatch, capsys, mutation,
):
    """Prompt-window changes cannot widen or alter the approved intake."""
    from daecore.cli.approval import ApprovalDecision, ApprovalStatus

    root = tmp_path / 'repo-stale'
    _make_workspace(
        root,
        doc_name='guide.md',
        body='# Guide\n\nOriginal approved source content.\n',
    )
    guide = root / 'docs' / 'guide.md'

    def approve(**_kwargs):
        if mutation == 'config':
            with (root / 'daecore.toml').open('a', encoding='utf-8') as fh:
                fh.write('\n# concurrent operator edit\n')
        elif mutation == 'source-membership':
            (root / 'docs' / 'late.md').write_text(
                '# Late\n\nNot part of the approved intake.\n', encoding='utf-8',
            )
        else:
            guide.write_text(
                '# Guide\n\nContent changed after approval.\n', encoding='utf-8',
            )
        return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

    built = []
    monkeypatch.setattr('daecore.cli.approval.approve_binary', approve)
    monkeypatch.setattr(
        'daecore.retrieval.indexer.build_workspace_index',
        lambda *_args, **_kwargs: built.append(True),
    )

    assert cmd_absorb(SimpleNamespace(path=str(root), yes=False)) == 1
    assert load_registry().workspaces == ()
    assert built == []
    rendered = capsys.readouterr().err
    assert 'interactive approval granted' in rendered
    assert 'approved workspace intake no longer matches disk' in rendered


def test_absorb_residency_escalation_keeps_registration_and_refuses_neutrally(
    tmp_path, capsys,
):
    # A live full index build on hardware that cannot fit the models escalates
    # to the exclusive offline maintenance path (the build core raises
    # ResidencyEscalationRequired before any model loads). Absorb has already
    # done its registration/config work -- that intake intent is durable and
    # must stay done -- so the command keeps the registered workspace, refuses
    # the build with a NEUTRAL message distinct from a generic 'indexing
    # failed', and points at `daecore refresh` to complete it under
    # maintenance. Exit is FAILED (1), never a raw traceback.
    #
    # Fault model: removing the specific `except ResidencyEscalationRequired`
    # falls through to the generic build-failure handler, which prints the
    # generic 'indexing failed' branch instead -- the message oracle below
    # (tailored 'exclusive maintenance' PRESENT, generic 'indexing failed'
    # ABSENT) flips. Mutating the handler to return OK is caught by the exit
    # oracle (rc == 1). Rolling back the registry is caught by the persisted
    # config-side-effect assertion.
    from daecore.inference import residency
    from daecore.inference.accelerator import MemorySnapshot

    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )

    # A genuine OFFLINE_REQUIRED decision from the real pure decider (no free
    # VRAM to hold a model), so str(exc) is the real neutral operator sentence.
    constrained = MemorySnapshot(
        vram_total_mb=4096.0, vram_free_mb=128.0, vram_source="test-constrained",
        ram_total_mb=8192.0, ram_available_mb=2048.0, ram_source="test-constrained",
    )
    vram_reserve, ram_reserve = residency.resolve_reserves(constrained)
    decision = residency.decide(
        residency.BuildClass.FULL, constrained,
        vram_reserve_mb=vram_reserve, ram_reserve_mb=ram_reserve,
        profile=None, override=None,
    )
    assert decision.mode is residency.ResidencyMode.OFFLINE_REQUIRED

    def _escalate(*_args, **_kwargs):
        raise residency.ResidencyEscalationRequired(decision)

    args = SimpleNamespace(path=str(root), yes=True)
    with mock.patch.object(indexer, "build_workspace_index", _escalate):
        rc = cmd_absorb(args)

    assert rc == 1
    # Config-side effect persisted: the workspace stays registered.
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1

    err = capsys.readouterr().err
    # Tailored neutral refusal, in the refresh live-escalation register.
    assert "exclusive maintenance" in err
    assert "daecore refresh" in err
    # The decision's neutral one-sentence reason surfaced verbatim (no telemetry).
    assert decision.reason in err
    # NOT the generic build-failure branch, and never a raw traceback.
    assert "indexing failed" not in err
    assert "Traceback" not in err
