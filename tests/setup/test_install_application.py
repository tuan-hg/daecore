"""Installer decisions through the prepared plan and its returned result."""

from __future__ import annotations

import io
import re
from dataclasses import replace

import pytest

from daecore import term
from daecore.setup import bootstrap as install
from daecore.setup.bootstrap.types import InstallOptions


def intent(project, commands, **changes):
    return replace(
        InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            host=("codex",),
            commands=commands,
        ),
        **changes,
    )


def test_a_guided_install_lets_the_wizard_choose_new_native_memory(install_project, install_commands, monkeypatch):
    from types import SimpleNamespace

    from daecore.memory import consent, native_import

    found = [
        SimpleNamespace(
            consent_key='first', kind='codex', files=('a',), path='one', prefix_counts={}, readable=True,
            workspace_id='ws-sample',
        ),
        SimpleNamespace(
            consent_key='second', kind='codex', files=('b',), path='two', prefix_counts={}, readable=True,
            workspace_id=None,
        ),
    ]
    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **_kwargs: found)
    monkeypatch.setattr(native_import, 'select_consented_native_memory_sources', lambda *_args, **_kwargs: [])
    monkeypatch.setattr(consent, 'consent_state', lambda: {})
    offered = []

    def memory(sources):
        offered.append(list(sources))
        return [sources[1]]

    wizard = SimpleNamespace(system=lambda *_args, **_kwargs: None, hosts=lambda signals: signals, memory=memory)
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(
            intent(install_project, install_commands["commands"], yes=False), flow=flow, wizard=wizard,
        )
        try:
            assert offered == [found]
            assert plan.native_memory.newly_selected == (found[1],)
            assert plan.native_memory.declined == (found[0],)
        finally:
            plan.close()


def apply(project, commands, **changes):
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent(project, commands, **changes), flow=flow)
        try:
            return plan, install.apply_install(plan, flow=flow)
        finally:
            plan.close()


@pytest.mark.parametrize('registered', [False, True])
def test_install_approval_reviews_only_the_registered_refresh_scope(
    install_project, request, install_commands, monkeypatch, capsys, registered,
):
    import sys

    from daecore import file_read
    from daecore.config import authority_config_path
    from daecore.workspace.registry import load_registry

    if registered:
        project = request.getfixturevalue('corpus')
        (project / 'docs' / 'guide.md').write_text('A short draft.')
    launch_only = install_project / 'launch-only.md'
    launch_only.write_text('A short private note.')
    real_open = file_read.open_checked_regular

    def open_selected(path, **kwargs):
        assert path != launch_only, 'setup opened an unselected file in its launch directory'
        return real_open(path, **kwargs)

    monkeypatch.setattr(file_read, 'open_checked_regular', open_selected)
    monkeypatch.chdir(install_project)
    path = authority_config_path()
    before = path.read_bytes() if path.exists() else None
    registry = load_registry()
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    result = install.run_install(intent(install_project, install_commands['commands'], yes=False))
    assert result != 0
    output = capsys.readouterr().out
    assert 'Document review' in output and 'launch-only.md' not in output
    if registered:
        assert "1 nearly empty" in output and "Narrow the 'docs' declaration" in output
    else:
        assert 'daecore add' in output and 'before indexing' in output
    assert load_registry() == registry
    assert (path.read_bytes() if path.exists() else None) == before
    assert not install_commands['calls']


def test_install_wizard_displays_the_frozen_workspaces_review(corpus, install_commands, monkeypatch):
    import sys

    from daecore.setup.bootstrap.wizard import InstallWizard

    (corpus / 'docs' / 'guide.md').write_text('A short draft.')
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    with term.lifecycle('test', stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent(corpus, install_commands['commands'], yes=False), flow=flow)
        try:
            wizard = InstallWizard(stream=io.StringIO())
            pages = []
            # The part of the review page that always shows, without pressing `d`.
            monkeypatch.setattr(wizard, 'page', lambda _n, _title, page, **kw: pages.extend(page.paragraphs))
            wizard.approve(plan)
            text = '\n'.join(pages)
            assert 'Document review' in text and '1 nearly empty' in text
            assert "Narrow the 'docs' declaration" in text and 'daecore sources --review' in text
        finally:
            plan.close()


def test_a_current_index_with_a_live_wal_needs_no_refresh_or_new_model_work(
    indexed_corpus, install_commands
):
    from pathlib import Path

    from daecore.storage.index import connections, metadata
    from daecore.storage.index.pointer import resolve_index_path

    project, config = indexed_corpus
    writer = connections.open_db(str(config.index_path))
    try:
        metadata.set_meta(writer, "test-live-wal", "a committed concurrent update")
        writer.commit()
        assert Path(str(resolve_index_path(config.index_path)) + "-wal").stat().st_size > 0
        plan, result = apply(project, install_commands["commands"])
    finally:
        writer.close()
    assert result.exit_code == 0, result.readiness
    assert plan.refresh.action == "skip-current"
    assert plan.refresh.frozen_inputs is None
    assert "refresh" not in [call[0] for call in install_commands["calls"]]


def test_unavailable_registered_source_preserves_the_index_and_recovers_after_return(
    indexed_corpus, install_commands,
):
    from daecore.storage.index.connections import open_db_readonly
    from daecore.storage.index.pointer import resolve_index_path

    project, config = indexed_corpus
    serving = resolve_index_path(config.index_path)
    reader = open_db_readonly(str(serving), allow_wal=True)
    try:
        before = reader.execute('SELECT * FROM chunks ORDER BY id').fetchall()
    finally:
        reader.close()
    assert before
    offline = project.with_name('temporarily-offline')
    project.rename(offline)
    try:
        plan, result = apply(project, install_commands['commands'])
        assert plan.refresh.action == 'unavailable'
        assert 'existing index retained' in plan.refresh.detail
        assert result.exit_code == 1
        assert 'refresh' not in [call[0] for call in install_commands['calls']]
        assert resolve_index_path(config.index_path) == serving
        reader = open_db_readonly(str(serving), allow_wal=True)
        try:
            assert reader.execute('SELECT * FROM chunks ORDER BY id').fetchall() == before
        finally:
            reader.close()
    finally:
        offline.rename(project)
    repaired, result = apply(project, install_commands['commands'])
    assert repaired.refresh.action == 'skip-current'
    assert result.exit_code == 0


def test_an_approved_noop_cannot_expand_to_a_build_after_sources_change(
    indexed_corpus, install_commands
):
    project, _config = indexed_corpus
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent(project, install_commands["commands"]), flow=flow)
        try:
            assert plan.refresh.action == "skip-current"
            (project / "docs" / "new.md").write_text("# New source after approval\n")
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 1
    assert "refresh" not in [call[0] for call in install_commands["calls"]]


def test_a_root_returning_after_setup_approval_cannot_expand_the_approved_repair(
    indexed_corpus, install_commands, tmp_path, capsys,
):
    from daecore.cli.commands.retrieval.refresh import cmd_refresh
    from daecore.config import authority_config_path
    from daecore.storage.index.pointer import read_pointer
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    project, config = indexed_corpus
    other = tmp_path / 'returning'
    other.mkdir()
    (other / 'private.md').write_text('# Returning\n\nThis file was unavailable during approval.')
    register_workspace(WorkspaceEntry('ws-returning', 'Returning project', str(other)))
    with authority_config_path().open('a', encoding='utf-8') as authority:
        authority.write('\n[workspace."ws-returning"]\n')
    (project / 'docs' / 'new.md').write_text('# Changed\n\nThere is also real repair work in the available root.')
    before = read_pointer(config.index_path)
    assert before
    offline = other.rename(tmp_path / 'offline')
    commands = replace(install_commands['commands'], refresh=cmd_refresh)
    with term.lifecycle('install test', stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent(project, commands), flow=flow)
        try:
            assert plan.refresh.action == 'unavailable'
            assert 'Returning project' in plan.refresh.detail
            offline.rename(other)
            capsys.readouterr()
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 1
    assert 'Returning project' in capsys.readouterr().err
    assert read_pointer(config.index_path) == before


@pytest.mark.parametrize('after_approval', [False, True])
def test_old_timestamp_content_changes_invalidate_sync_and_install_noops(
    indexed_corpus, install_commands, after_approval, monkeypatch,
):
    import os

    from daecore.cli.commands.retrieval import refresh
    from daecore.memory import native_import
    from daecore.sync.catchup import catch_up_all

    project, config = indexed_corpus
    refreshes = []
    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda *_args, **_kwargs: [])

    def refused_refresh(args):
        refreshes.append(args)
        return 1

    monkeypatch.setattr(refresh, 'cmd_refresh', refused_refresh)
    assert all(lane.ok for lane in catch_up_all(refresh=refused_refresh))
    assert refreshes == []
    source = project / 'docs' / 'guide.md'
    stamp = source.stat()

    def edit():
        previous = source.read_bytes()
        changed = previous.replace(b'guide', b'GUIDE', 1)
        assert len(changed) == len(previous) and changed != previous
        source.write_bytes(changed)
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    with term.lifecycle('install test', stream=io.StringIO()) as flow:
        if not after_approval:
            edit()
        plan = install.prepare_install(intent(project, install_commands['commands']), flow=flow)
        try:
            assert plan.refresh.action == ('skip-current' if after_approval else 'refresh')
            if after_approval:
                edit()
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == (1 if after_approval else 0)
    assert ('refresh' in [call[0] for call in install_commands['calls']]) is not after_approval
    # Sync must still find the edit after a refused approval or a stubbed setup refresh.
    from contextlib import closing
    from hashlib import sha256

    from daecore.storage.index import connections, file_ledger

    lanes = catch_up_all(refresh=refused_refresh)
    assert [(lane.lane_id, lane.ok) for lane in lanes if lane.family == 'corpus'] == [('ws-install', True)]
    assert not refreshes
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
        assert file_ledger.read_file(conn, 'ws-install', 'docs/guide.md').stored_fingerprint == sha256(source.read_bytes()).hexdigest()


@pytest.mark.parametrize("change", ["old-mtime-added", "removed"])
def test_changed_source_membership_requires_refresh_even_without_new_timestamps(
    indexed_corpus, install_commands, change
):
    import os

    project, _config = indexed_corpus
    source = project / "docs" / "guide.md"
    if change == "removed":
        source.unlink()
    else:
        added = source.parent / "added.md"
        added.write_text("# Added with an older timestamp\n")
        os.utime(added, (1, 1))
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent(project, install_commands["commands"]), flow=flow)
        try:
            assert plan.refresh.action == "refresh"
            assert tuple(plan.refresh.registry.get(w).workspace_id for w, _ in plan.refresh.workspace_configs) == ("ws-install",)
            assert "sources changed" in plan.refresh.detail
            assert plan.refresh.corpus_applicable is (change != "removed")
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 0
    assert "refresh" in [call[0] for call in install_commands["calls"]]


def test_registered_workspace_commands_receive_the_same_frozen_configuration(
    corpus, install_commands, monkeypatch
):
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent(corpus, install_commands["commands"]), flow=flow)
        try:
            frozen = plan.runtime_config.config
            monkeypatch.setenv("DAECORE_EMBED_MODEL", "unapproved-model")
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 0
    observed = {
        name: (args, kwargs)
        for name, args, kwargs in install_commands["calls"]
        if name in {"models", "refresh", "doctor"}
    }
    assert set(observed) == {"models", "refresh", "doctor"}
    assert all(kwargs["config_override"] is frozen for _args, kwargs in observed.values())
    assert observed['doctor'][0] is None
    assert install_commands['rendered'] == [install_commands['result']]
    refresh_args = observed["refresh"][0]
    assert refresh_args.workspace_root is None
    assert refresh_args.rebuild_global is True
    assert (
        refresh_args.full,
        refresh_args.dry_run,
        refresh_args.verbose,
        refresh_args.delta,
        refresh_args.sources,
    ) == (False, False, False, False, None)
    assert all(kwargs.get("connected", True) for _args, kwargs in observed.values())


@pytest.mark.parametrize("when", ["before-apply", "during-models"])
def test_lost_workspace_registration_is_a_failure_and_never_an_implicit_skip(
    corpus, install_commands, when
):
    from daecore.workspace.registry import Registry
    from tests._helpers.workspace_registry import save_registry

    def models(*_a, **_kw):
        save_registry(Registry())
        return 0

    commands = install_commands["commands"]
    if when == "during-models":
        commands = replace(commands, prepare_models=models)
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent(corpus, commands), flow=flow)
        try:
            if when == "before-apply":
                save_registry(Registry())
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 1
    assert "connect" not in [call[0] for call in install_commands["calls"]]
    if when == "before-apply":
        assert result.steps == ()
        assert install_commands["calls"] == []


@pytest.mark.parametrize("failed_part", ["completion", "persistence", "verdict"])
def test_incomplete_doctor_evidence_prevents_install_success(
    apply_install_plan, install_commands, failed_part
):
    from daecore.doctor.contracts import DoctorVerdict, ScanCompleteness
    from tests._helpers.doctor import doctor_result

    options = {
        'completion': {'completeness': ScanCompleteness.INTERRUPTED, 'evidence_persisted': False},
        'persistence': {'evidence_persisted': False},
        'verdict': {'verdict': DoctorVerdict.FAILED},
    }
    install_commands['result'] = doctor_result(**options[failed_part])
    _, result = apply_install_plan()
    assert result.exit_code == 1
    assert result.readiness.status == 'failed'
    assert [call[0] for call in install_commands['calls']].count('doctor') == 1
    assert install_commands['rendered'] == [install_commands['result']]


def test_doctor_owns_write_exclusion_and_install_resumes_afterward(
    apply_install_plan, install_commands, monkeypatch
):
    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Posture
    from daecore.setup.bootstrap import doctor

    observed = []
    verify = doctor.verify

    def capture():
        context = current_operation_context()
        assert context is not None
        observed.append((context.descriptor.operation_type, context.effective_posture))

    def campaign(**_kwargs):
        capture()
        return install_commands["result"]

    def rendered(result, **_kwargs):
        assert result is install_commands['result']
        capture()

    def verified(config):
        result = verify(config)
        capture()
        return result

    monkeypatch.setattr("daecore.doctor.session.run_doctor", campaign)
    monkeypatch.setattr('daecore.doctor.render.render_human', rendered)
    monkeypatch.setattr(doctor, 'verify', verified)
    _, result = apply_install_plan()
    assert result.exit_code == 0
    assert observed == [
        ("daecore.cli.doctor", Posture.RESTRICTED_READ),
        ("daecore.cli.doctor", Posture.RESTRICTED_READ),
        ("daecore.cli.install", Posture.LIVE),
    ]


def test_success_runs_public_verification_in_order_and_accounts_for_every_node(
    corpus, install_commands
):
    plan, result = apply(corpus, install_commands["commands"])
    assert result.exit_code == 0, result.readiness
    assert {*plan.nodes, "acceleration"} == {step.name for step in result.steps}
    assert [call[0] for call in install_commands["calls"]] == [
        "models",
        "refresh",
        "connect",
        "initialize",
        "tools",
        "health",
        "doctor",
    ]
    assert result.readiness.status == "ready"
    assert all(receipt.activation != "active" for receipt in result.host_activations)


@pytest.mark.parametrize("change", ["contents", "membership", "snapshot"])
def test_setup_checks_its_approved_file_list_before_refresh_and_releases_it(
    corpus,
    install_commands,
    change,
):
    source = corpus / "docs" / "guide.md"
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent(corpus, install_commands["commands"]), flow=flow)
        try:
            frozen = plan.refresh.frozen_inputs
            approved = dict(plan.refresh.workspace_configs)["ws-install"]
            assert "docs/guide.md" in approved.selection.files
            if change == "contents":
                source.write_text("# Changed after approval\n")
            elif change == "membership":
                (source.parent / "new.md").write_text("# Added after approval\n")
            else:
                frozen.manifest_path.write_bytes(b"changed approved file list")
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    # Live files may change. Changing the approved list invalidates the authorization.
    refused = change == "snapshot"
    assert result.exit_code == (1 if refused else 0)
    assert ("refresh" in [call[0] for call in install_commands["calls"]]) is not refused
    assert not frozen.root.exists()


@pytest.mark.parametrize("interruption", ["decline", "render"])
def test_cli_releases_the_prepared_sources_when_approval_or_display_stops(
    corpus,
    install_commands,
    monkeypatch,
    interruption,
):
    from daecore.approval import ApprovalDecision, ApprovalStatus

    prepared = []
    real_prepare = install.prepare_install
    real_review = term.review

    def prepare(*args, **kwargs):
        plan = real_prepare(*args, **kwargs)
        prepared.append(plan)
        return plan

    def review(*args, **kwargs):
        if prepared and interruption == "render":
            raise OSError("terminal closed after preparation")
        return real_review(*args, **kwargs)

    monkeypatch.setattr(install, "prepare_install", prepare)
    monkeypatch.setattr(term, "review", review)
    monkeypatch.setattr(
        "daecore.approval.approve_binary",
        lambda **_kw: ApprovalDecision(ApprovalStatus.DECLINED, "operator declined"),
    )
    if interruption == "render":
        with pytest.raises(OSError, match="terminal closed"):
            install.run_install(intent(corpus, install_commands["commands"]))
    else:
        assert install.run_install(intent(corpus, install_commands["commands"])) == 1
    assert len(prepared) == 1
    assert not prepared[0].refresh.frozen_inputs.root.exists()
    assert install_commands["calls"] == []


@pytest.mark.parametrize("terminal", [True, False])
def test_text_setup_shows_one_review_then_a_no_or_a_missing_terminal_changes_nothing(
    corpus, install_commands, capsys, monkeypatch, terminal
):
    import sys

    def answer(*_args):
        assert terminal, "setup asked a question with no terminal to answer it"
        return "n"

    from daecore.setup import hosts, review

    # Codex's sandbox exists only on Windows; the review reads it where it was imported.
    monkeypatch.setattr(review, "host_sandboxes", lambda names, **_kwargs: hosts.host_sandboxes(names, platform="nt"))
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: terminal)
    monkeypatch.setattr("builtins.input", answer)
    code = install.run_install(intent(corpus, install_commands["commands"], yes=False))
    out, err = capsys.readouterr()
    rows = [" ".join(line.split()) for line in out.splitlines()]
    # The wizard's summary, with the language its Device page names.
    assert any(row.startswith("Agents Codex CLI") for row in rows), out
    assert "Language English-focused search" in rows
    assert sum(row.startswith("Folder ") for row in rows) == 1
    # Access the person never granted is named before they approve.
    sandbox = rows.index("Codex sandbox")
    assert "CodexSandboxUsers. That group can read the Daecore folder" in rows[sandbox + 1]
    assert "Nothing changed" in rows
    if terminal:
        assert code == 1
        assert "Set up Daecore on this device?" in err
        assert any("Cancelled" in row for row in rows), out
    else:
        assert code == 2
        # The refusal is said once, by its own row, and setup did not finish.
        assert (out + err).count("pass --yes") == 1 and "Not approved" in err
        assert any("Setup did not finish" in row for row in rows), out
    assert install_commands["calls"] == []


def test_text_setup_names_every_step_a_failure_kept_from_starting_in_one_row(
    corpus, install_commands, capsys, monkeypatch
):
    monkeypatch.setenv("NO_COLOR", "1")
    install_commands["models"] = 1
    assert install.run_install(intent(corpus, install_commands["commands"])) == 1
    out = capsys.readouterr().out
    waiting = [line for line in out.splitlines() if "Not started" in line]
    assert len(waiting) == 1, out
    assert "Agent connections" in waiting[0] and "Final check" in waiting[0]
    assert "blocked by prerequisite" not in out


def _finished_steps(text: str) -> list[str]:
    """Setup's rows for the steps that succeeded, in order, without their times. A device that needed no change has none."""
    from daecore.setup.bootstrap.words import STEPS

    rows = [re.fullmatch(r"\W*(.+?)(?: [·-] [\dms. ]+)?", line) for line in text.splitlines()]
    names = {step.done for step in STEPS.values()} | {"Search uses the CPU"}
    return [row[1] for row in rows if row and row[1] in names]


def test_plain_setup_lists_each_step_once_as_its_receipt_does(corpus, install_commands, capsys, monkeypatch, tmp_path):
    from daecore.setup.bootstrap.receipt import render_completion

    monkeypatch.setenv("NO_COLOR", "1")
    plan, result = apply(corpus, install_commands["commands"])
    shown = capsys.readouterr().out
    receipt = io.StringIO()
    render_completion(plan, result, stream=receipt, home=tmp_path)
    # No agent memory was selected, so nothing says that any was copied.
    assert _finished_steps(shown) == ["Storage ready", "Models ready", "Search uses the CPU", "Agents connected",
                                      "Workspaces indexed", "Daecore running", "Everything checked"]
    assert _finished_steps(receipt.getvalue()) == _finished_steps(shown)
    # Every check passed, so the final check adds no area rows.
    assert not any(line.strip().startswith(("Installation & settings", "Backups & recovery")) for line in shown.splitlines())


def test_a_failed_model_check_is_told_once_with_one_fix(corpus, install_commands, capsys, monkeypatch):
    from contextlib import ExitStack

    from daecore.cli.commands.models import cmd_models_prepare
    from tests.cli.test_models_commands import _prepare_patches

    def prepare_models(args, **kwargs):
        # The real model step and its rows, with each model's preparation faked.
        with ExitStack() as stack:
            _embedder, reranker = _prepare_patches(stack)
            reranker.side_effect = RuntimeError("the reranker graph did not load")
            return cmd_models_prepare(args, **kwargs)

    monkeypatch.setenv("NO_COLOR", "1")
    commands = replace(install_commands["commands"], prepare_models=prepare_models)
    assert install.run_install(intent(corpus, commands)) == 1
    out, err = capsys.readouterr()
    # From approval on: the memory check before the review can warn with its own fix when memory is short.
    applied = out[out.index("Approve setup"):] + err
    assert applied.count("the reranker graph did not load") == 1
    assert applied.count("fix:") == 1, applied
    assert _finished_steps(out) == ["Storage ready"]


def test_the_one_fix_names_what_clears_every_failed_model(corpus, install_commands, capsys, monkeypatch):
    from daecore.inference.model_preparation import PREPARE_FAILED, RolePrepareOutcome

    def prepare_models(_args, *, on_failure, **_kwargs):
        on_failure(RolePrepareOutcome("reranker", PREPARE_FAILED, "not enough free memory",
                                      remedy="close other programs that use memory"))
        on_failure(RolePrepareOutcome("embedder", PREPARE_FAILED, "the model folder is locked",
                                      remedy="close the program that holds the model folder"))
        return 1

    monkeypatch.setenv("NO_COLOR", "1")
    commands = replace(install_commands["commands"], prepare_models=prepare_models)
    assert install.run_install(intent(corpus, commands)) == 1
    out = capsys.readouterr().out
    # From approval on: the memory check before the review can warn with its own fix when memory is short.
    fixes = [line.strip() for line in out[out.index("Approve setup"):].splitlines() if line.strip().startswith("fix:")]
    assert fixes == ["fix: close other programs that use memory; close the program that holds the model folder, "
                     "then run daecore setup --host codex --yes"], fixes


def test_a_step_that_raises_is_named_on_its_own_row(corpus, install_commands, capsys, monkeypatch):
    def apply_hosts(*_args, **_kwargs):
        raise RuntimeError("the agent configuration folder disappeared")

    monkeypatch.setattr("daecore.setup.bootstrap._plan_actions.apply_hosts", apply_hosts)
    monkeypatch.setenv("NO_COLOR", "1")
    assert install.run_install(intent(corpus, install_commands["commands"])) == 1
    out, err = capsys.readouterr()
    rows = [" ".join(line.split()) for line in (out + err).splitlines()]
    assert any(re.fullmatch(r"✗ Agent connections · [\d.]+s — the agent configuration folder disappeared", row)
               for row in rows), out + err
    assert not any("raised" in row for row in rows)


@pytest.mark.parametrize("failure", ["discovery", "unreadable", "import"])
def test_agent_memory_that_stops_setup_names_its_cause_once(corpus, install_commands, capsys, monkeypatch, failure):
    from pathlib import Path

    from daecore.memory import native_import

    folder = Path.home() / ".claude/projects/C--work-one/memory"
    folder.mkdir(parents=True)
    (folder / "user_preferences.md").write_text("Prefer concise documentation.")
    discover = native_import.discover_native_memory_sources
    cause = {"discovery": "access is denied", "unreadable": "this memory folder could not be fully read",
             "import": "the memory store is locked"}[failure]

    def discover_failing(**kwargs):
        if failure == "discovery":
            raise OSError(cause)
        return [replace(source, readable=False) for source in discover(**kwargs)]

    def import_failing(*_args, **_kwargs):
        raise RuntimeError(cause)

    if failure != "import":
        monkeypatch.setattr(native_import, "discover_native_memory_sources", discover_failing)
    else:
        monkeypatch.setattr(native_import, "import_native_memory_sources", import_failing)
    monkeypatch.setenv("NO_COLOR", "1")
    assert install.run_install(intent(corpus, install_commands["commands"], confirm_detected=True)) == 1
    out, err = capsys.readouterr()
    applied = out[out.index("Approve setup"):] + err
    rows = [" ".join(line.split()) for line in applied.splitlines()]
    # The step that stopped setup says why on its own row, once, and nothing claims setup carried on.
    failed = [row for row in rows if row.startswith("✗ Agent memory")]
    assert len(failed) == 1 and cause in failed[0], applied
    assert applied.count(cause) == 1 and "continuing" not in applied, applied


@pytest.mark.parametrize("unattended_by", ["--yes", "no terminal"])
def test_agent_memory_an_unattended_setup_finds_is_told_once_in_its_review(
    corpus, install_commands, capsys, monkeypatch, unattended_by
):
    from pathlib import Path

    for encoded in ("C--work-one", "D--work-two"):
        folder = Path.home() / ".claude/projects" / encoded / "memory"
        folder.mkdir(parents=True)
        (folder / "user_preferences.md").write_text("Prefer concise documentation.")
    monkeypatch.setenv("NO_COLOR", "1")
    install.run_install(intent(corpus, install_commands["commands"], yes=unattended_by == "--yes"))
    out, err = capsys.readouterr()
    rows = [" ".join(line.split()) for line in (out + err).splitlines()]
    why = ("--yes connects only agent memory chosen before" if unattended_by == "--yes"
           else "Setup asks only in a terminal")
    notice = rows.index("Agent memory not connected")
    assert rows[notice + 1] == f"Found 2 Claude Code folders. {why}; add --confirm-detected to connect them.", out
    # Only the review speaks of it: no rows before it, none listing each folder, and no second hint. The step list's
    # own quiet row comes after approval.
    told = [row for row in rows if "Agent memory" in row and row != "Agent memory"]
    assert told == ["Agent memory None selected", "Agent memory not connected"], out + err
    assert (out + err).count("--confirm-detected") == 1 and "C--work-one" not in out + err


def test_agent_memory_setup_connects_is_named_folder_by_folder_in_its_review(corpus, install_commands, capsys,
                                                                            monkeypatch):
    from pathlib import Path

    folders = []
    for encoded in ("C--work-one", "D--work-two"):
        folder = Path.home() / ".claude/projects" / encoded / "memory"
        folder.mkdir(parents=True)
        (folder / "user_preferences.md").write_text("Prefer concise documentation.")
        folders.append(folder)
    monkeypatch.setenv("NO_COLOR", "1")
    install.run_install(intent(corpus, install_commands["commands"], confirm_detected=True))
    out = capsys.readouterr().out
    lines = [line.strip() for line in out[:out.index("Approve setup")].splitlines()]
    row = next(index for index, line in enumerate(lines) if line.startswith("Agent memory"))
    # The person approves exactly the folders that get read, each named under the row that counts them.
    assert lines[row].startswith("Agent memory  2 folders"), lines
    assert sorted(lines[row + 1:row + 3]) == sorted(str(folder) for folder in folders), lines


@pytest.mark.parametrize("skip", [("doctor",), ("refresh",), ("refresh", "doctor")])
def test_a_requested_skip_is_told_by_the_review_and_quiet_rows(corpus, install_commands, capsys, monkeypatch, skip):
    monkeypatch.setenv("NO_COLOR", "1")
    assert install.run_install(intent(corpus, install_commands["commands"], skip=frozenset(skip))) == 4
    out, err = capsys.readouterr()
    rows = [" ".join(line.split()) for line in (out + err).splitlines()]
    labels = {"refresh": "Workspace indexes", "doctor": "Final check"}
    named = " and ".join(labels[name] for name in ("refresh", "doctor") if name in skip)
    assert rows[rows.index("Skipped") + 1] == f"{named}. Setup finishes in part: it does not start Daecore."
    # A skip a person asked for is no fault: each step that did not run has a quiet row, and the verdict says
    # what comes next instead of repeating the skip.
    for name in skip:
        assert f"‒ {labels[name]} — skipped" in rows, out
    assert f"‒ Daecore service — not started, because you skipped {named}" in rows, out
    verdict = next(index for index, row in enumerate(rows) if row.startswith("▲ Set up in part"))
    assert rows[verdict + 1] == "Finished steps are kept, and setup without --skip runs the rest.", out
    assert "you skipped doctor" not in out and "skipped with --skip" not in out


def _network_drive(monkeypatch):
    from pathlib import Path

    from daecore.storage.database import FsSafetyVerdict

    verdict = FsSafetyVerdict("unsafe", "drive-remote", "the final store path is on a DRIVE_REMOTE volume (Z:\\)",
                              Path("Z:/daecore"), False)
    monkeypatch.setattr("daecore.storage.database.probe_path_safety", lambda _path: verdict)
    return "✗ Daecore's folder is on a network or cloud drive — "


def _unreadable_store(monkeypatch):
    monkeypatch.setattr("daecore.paths.store_presence", lambda: ("error", "access is denied"))
    return "✗ Daecore could not check for an existing memory store — access is denied"


@pytest.mark.parametrize("refusal", [_network_drive, _unreadable_store])
def test_a_refusal_before_the_plan_is_named_once_and_closes_with_nothing_changed(
    corpus, install_commands, capsys, monkeypatch, refusal
):
    monkeypatch.setenv("NO_COLOR", "1")
    problem = refusal(monkeypatch)
    assert install.run_install(intent(corpus, install_commands["commands"])) == 1
    out, err = capsys.readouterr()
    rows = [" ".join(line.split()) for line in (err + out).splitlines()]
    failed = [row for row in rows if row.startswith("✗ ")]
    # The problem on stderr, then the one verdict.
    assert len(failed) == 2 and failed[0].startswith(problem), err + out
    assert failed[1].startswith("✗ Setup did not finish") and "Nothing changed" in rows, err + out
    if refusal is _network_drive:
        # One fix, and none of the probe's own words.
        assert [row for row in rows if row.startswith("fix:")] == ["fix: daecore relocate <folder on a fixed local drive>"]
        assert "DRIVE_REMOTE" in failed[0] and "rule=" not in err + out
    assert install_commands["calls"] == []


def test_a_cancelled_agent_choice_closes_once_as_cancelled(corpus, install_commands, capsys, monkeypatch):
    import sys
    from types import SimpleNamespace

    import questionary

    # A person presses Ctrl-C in the agent checklist of a terminal setup without the wizard.
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(questionary, "checkbox", lambda *_a, **_k: SimpleNamespace(ask=lambda: None))
    monkeypatch.setenv("NO_COLOR", "1")
    options = intent(corpus, install_commands["commands"], yes=False, host=(), interactive_host_selection=True)
    assert install.run_install(options) == 130
    out, err = capsys.readouterr()
    rows = [" ".join(line.split()) for line in (out + err).splitlines()]
    assert sum("Cancelled" in row for row in rows) == 1 and "Nothing changed" in rows, out + err
    assert not any(row.startswith("✗") for row in rows), out + err


def test_receipt_puts_the_final_checks_problems_and_fixes_beneath_its_row(tmp_path):
    from types import SimpleNamespace

    from daecore.setup.bootstrap.receipt import render_completion
    from daecore.setup.bootstrap.types import InstallResult, StepResult

    note = "26 passed, 1 failed\nBackups and restore: There is no verified automatic backup.\nfix: Run daecore status -v."
    result = InstallResult(1, steps=(StepResult("models", "ok"), StepResult("doctor", "failed", 1, note)))
    stream = io.StringIO()
    render_completion(SimpleNamespace(shown_steps=('models', 'doctor')), result, stream=stream, home=tmp_path)
    lines = stream.getvalue().splitlines()
    row = next(index for index, line in enumerate(lines) if "Final check" in line)
    assert "26 passed, 1 failed" in lines[row]
    assert lines[row + 1] == "    Backups and restore: There is no verified automatic backup."
    assert lines[row + 2].startswith("    ") and lines[row + 2].split() == ["fix:", "Run", "daecore", "status", "-v."]


@pytest.mark.parametrize("failed", ["models", "refresh", "doctor"])
def test_required_command_failure_is_never_reported_as_ready(corpus, install_commands, failed):
    install_commands[failed] = 1
    plan, result = apply(corpus, install_commands["commands"])
    steps = {step.name: step for step in result.steps}
    assert result.exit_code == 1
    assert result.readiness.status == "failed"
    assert steps[failed].status == "failed"
    # The device is chosen after the models, so nothing says how searches run when those failed.
    assert set(steps) == ({*plan.nodes} if failed == "models" else {*plan.nodes, "acceleration"})
    calls = [call[0] for call in install_commands["calls"]]
    if failed == "models":
        assert "refresh" not in calls
        assert steps["refresh"].status == "blocked"
    if failed != "doctor":
        assert "connect" not in calls
        assert "doctor" not in calls


def test_no_agent_is_connected_and_no_agent_memory_synced_until_the_models_pass(
    corpus, install_commands, monkeypatch
):
    # The models are part of Daecore: a failed model check leaves the agents'
    # files and the agent memory untouched, and the next setup applies them.
    from daecore.memory.native_import import NativeMemorySource

    source = NativeMemorySource(
        kind="codex", path=corpus / "memory.md", files=(), consent_key="imported:codex"
    )
    monkeypatch.setattr(
        "daecore.memory.native_import.discover_native_memory_sources", lambda **_kw: [source]
    )
    imports = []
    monkeypatch.setattr("daecore.memory.native_import.import_native_memory_sources",
                        lambda *args, **_kwargs: imports.append(args) or pytest.fail("recorded; not expected to finish"))
    install_commands["models"] = 1
    _, failed = apply(corpus, install_commands["commands"], confirm_detected=True)
    steps = {step.name: step for step in failed.steps}
    assert (steps["models"].status, steps["setup"].status, steps["native-memory"].status) == (
        "failed", "blocked", "blocked")
    assert imports == []

    monkeypatch.setattr(
        "daecore.memory.native_import.discover_native_memory_sources", lambda **_kw: []
    )
    install_commands["models"] = 0
    _, passed = apply(corpus, install_commands["commands"])
    assert passed.exit_code == 0, passed.readiness
    assert [(receipt.activation, receipt.evidence_class) for receipt in passed.host_activations] == [
        ("restart_required", "configuration_changed"),
    ], "the failed run must not have written the agent's files"


def test_an_installation_whose_models_passed_before_keeps_its_agents_when_a_later_check_fails(
    corpus, install_commands
):
    # The gate protects a first setup. Afterwards the running service can
    # hold the memory a repeat check needs, and that must not stop setup
    # from working on the agents' files.
    _, first = apply(corpus, install_commands["commands"])
    assert first.exit_code == 0, first.readiness
    install_commands["models"] = 1
    plan, later = apply(corpus, install_commands["commands"])
    steps = {step.name: step for step in later.steps}
    assert plan.models_proven
    assert (steps["models"].status, steps["setup"].status) == ("failed", "ok")
    assert later.exit_code == 1


def test_degraded_models_unblock_consumers_with_a_visible_advisory(corpus, install_commands):
    install_commands["models"] = 4
    _, result = apply(corpus, install_commands["commands"])
    assert result.exit_code == 0, result.readiness
    models = next(step for step in result.steps if step.name == "models")
    assert models.status == "advisory"
    assert "degraded" in models.note
    assert install_commands["calls"][-1][0] == "doctor"


def test_an_approved_corpus_without_a_populated_index_cannot_claim_memory_readiness(
    corpus, install_commands, capsys, monkeypatch
):
    from mcp import types

    from daecore.health_readiness import HEALTH_READINESS_META_KEY, HealthReadiness

    install_commands["health"] = types.CallToolResult(
        content=[],
        _meta={HEALTH_READINESS_META_KEY: HealthReadiness("ready", "missing", 0).as_metadata()},
    )
    monkeypatch.setenv("NO_COLOR", "1")
    _, result = apply(corpus, install_commands["commands"])
    assert result.exit_code == 1
    assert "applicable workspace corpus" in result.readiness.detail
    assert "doctor" not in [call[0] for call in install_commands["calls"]]
    # No check's row told it, so plain output says it on the step's own row.
    rows = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert sum(row.startswith("✗ Daecore service — an applicable workspace corpus") for row in rows) == 1, rows


def test_native_import_failure_keeps_independent_corpus_work_but_blocks_readiness(
    corpus, install_commands, monkeypatch
):
    from daecore.memory.native_import import NativeMemorySource

    source = NativeMemorySource(
        kind="codex", path=corpus / "memory.md", files=(), consent_key="imported:codex"
    )
    monkeypatch.setattr(
        "daecore.memory.native_import.discover_native_memory_sources", lambda **_kw: [source]
    )

    def fail_import(*_args, **_kwargs):
        raise OSError("native import failed")

    monkeypatch.setattr("daecore.memory.native_import.import_native_memory_sources", fail_import)
    _, result = apply(corpus, install_commands["commands"], confirm_detected=True)
    steps = {step.name: step for step in result.steps}
    assert result.exit_code == 1
    assert steps["native-memory"].status == "failed"
    assert "refresh" in [call[0] for call in install_commands["calls"]]
    assert steps["doctor"].status == "blocked"


@pytest.mark.parametrize("skipped", ["setup", "refresh", "doctor"])
def test_selected_skips_withhold_live_readiness(corpus, install_commands, skipped):
    _, result = apply(corpus, install_commands["commands"], skip=frozenset({skipped}))
    assert result.exit_code == 4, result.readiness
    assert result.readiness.status == "partial"
    assert not result.readiness.verified
    assert "connect" not in [call[0] for call in install_commands["calls"]]
    assert next(step for step in result.steps if step.name == skipped).status == "skipped"
    assert next(step for step in result.steps if step.name == "models").status == "ok"


def test_failed_host_publication_keeps_independent_refresh_but_blocks_readiness(
    corpus, install_commands, monkeypatch
):
    monkeypatch.setattr("daecore.setup.cli.apply_setup_plan", lambda *_a, **_kw: 1)
    _, result = apply(corpus, install_commands["commands"])
    steps = {step.name: step for step in result.steps}
    assert result.exit_code == 1
    assert steps["setup"].status == "failed"
    assert "refresh" in [call[0] for call in install_commands["calls"]]
    assert steps["doctor"].status == "blocked"
    assert all(
        receipt.activation == "unknown"
        and receipt.evidence_class == "setup_failed"
        and "rerun" in receipt.next_action
        for receipt in result.host_activations
    )


def test_host_file_changes_require_a_new_session_and_current_files_remain_unproven(
    corpus, install_commands
):
    _, first = apply(corpus, install_commands["commands"])
    assert [(receipt.activation, receipt.evidence_class) for receipt in first.host_activations] == [
        ("restart_required", "configuration_changed"),
    ]
    _, second = apply(corpus, install_commands["commands"])
    assert second.exit_code == 0
    assert [
        (receipt.activation, receipt.evidence_class) for receipt in second.host_activations
    ] == [
        ("unknown", "host_session_unobserved"),
    ]


def test_an_edit_inside_daecore_instructions_is_restored(corpus, install_commands):
    from pathlib import Path

    _, first = apply(corpus, install_commands["commands"])
    assert first.exit_code == 0
    target = Path.home() / ".codex" / "AGENTS.md"
    original = target.read_text()
    changed = original.replace("Daecore is", "Daecore remains", 1)
    assert changed != original
    target.write_text(changed)
    _, result = apply(corpus, install_commands["commands"])
    assert result.exit_code == 0
    assert target.read_text() == original
    assert result.host_activations[0].evidence_class != "customized_content_preserved"


def test_unmarked_content_at_daecores_entry_is_preserved_and_withholds_readiness(
    corpus, install_commands,
):
    from pathlib import Path

    _, first = apply(corpus, install_commands["commands"])
    assert first.exit_code == 0
    target = Path.home() / ".codex" / "config.toml"
    original = target.read_text()
    sentinel = "# _daecore_owned: codex.mcp_servers.daecore@1\n"
    assert sentinel in original and "startup_timeout_sec = 60" in original
    changed = original.replace(sentinel, "", 1).replace(
        "startup_timeout_sec = 60", "startup_timeout_sec = 90", 1)
    target.write_text(changed)
    _, result = apply(corpus, install_commands["commands"])
    assert result.exit_code == 4
    assert target.read_text() == changed
    assert result.host_activations[0].evidence_class == "customized_content_preserved"
    assert "--refresh-templates" in result.host_activations[0].next_action


def test_a_host_that_has_not_created_its_files_leaves_install_incomplete(corpus, install_commands, tmp_path, monkeypatch):
    hermes = tmp_path / 'hermes-home'
    monkeypatch.setenv('HERMES_HOME', str(hermes))
    _, result = apply(corpus, install_commands["commands"], host=("codex", "hermes"))
    setup = next(step for step in result.steps if step.name == "setup")
    assert (result.exit_code, setup.status) == (4, "skipped")
    assert "SOUL.md" in setup.note and "start the host once" in setup.note
    assert not hermes.exists()
    waiting = next(receipt for receipt in result.host_activations if receipt.host == "hermes")
    assert waiting.evidence_class == "host_files_awaited"
    assert waiting.next_action == "start Hermes Agent once, then rerun `daecore setup --host hermes`"


def test_cli_completion_gives_one_agent_agnostic_next_action(
    corpus, install_commands, capsys
):
    assert install.run_install(intent(corpus, install_commands["commands"], host=("codex", "claude"))) == 0
    rendered = capsys.readouterr().out
    completion = rendered[rendered.index('Ready on this device'):]
    assert completion.count('Open a new session in your configured AI agent') == 1
    # Connecting another agent is optional, so it is not a next step.
    assert 'daecore setup --guide' not in completion
    assert "restart_required" not in rendered
    assert 'Codex CLI' not in completion
    assert 'Claude Code' not in completion
    assert rendered.count('Ready on this device') == 1
    assert 'Memory for your AI agents.' not in completion

    assert install.run_install(intent(corpus, install_commands['commands'], host=('codex', 'claude'))) == 0
    repeated = capsys.readouterr().out
    assert repeated.count('Ready on this device') == 1
    # Nothing changed on the repeat, so no next step remains.
    assert 'Open a new agent session' not in repeated
    assert 'Add your first workspace' not in repeated


def test_steps_waiting_on_a_failure_share_a_row_and_a_step_held_back_otherwise_keeps_its_reason(tmp_path):
    from types import SimpleNamespace

    from daecore.setup.bootstrap.receipt import render_completion
    from daecore.setup.bootstrap.types import (
        BLOCKED_BY_PREREQUISITE,
        BLOCKED_BY_READINESS,
        InstallResult,
        StepResult,
    )

    result = InstallResult(1, steps=(
        StepResult('models', 'failed', 1, 'not enough free memory'),
        StepResult('setup', 'blocked', 1, f'{BLOCKED_BY_PREREQUISITE}: models'),
        StepResult('daemon+mcp', 'blocked', 1, 'blocked by uninstall recovery'),
        StepResult('doctor', 'blocked', 1, f'{BLOCKED_BY_READINESS}: failed'),
    ))
    stream = io.StringIO()
    render_completion(SimpleNamespace(), result, stream=stream, home=tmp_path)
    rows = [' '.join(line.split()) for line in stream.getvalue().splitlines()]
    assert '- Not started -- Agent connections, Final check' in rows
    assert '- Daecore service -- blocked by uninstall recovery' in rows


def test_completion_receipt_works_on_an_ascii_stream(corpus, install_commands):
    from daecore.setup.bootstrap.receipt import render_completion

    plan, result = apply(corpus, install_commands['commands'])
    buffer = io.BytesIO()
    with io.TextIOWrapper(buffer, encoding='ascii', errors='strict') as stream:
        render_completion(plan, result, stream=stream, home='home')
        stream.flush()
        text = buffer.getvalue().decode('ascii')
    assert re.search(r'Everything checked - [\d.]+s', text) and 'Search uses the CPU' in text
    assert text.count('Ready on this device') == 1
    assert 'Open a new session in your configured AI agent' in text
    assert '\x1b' not in text


def test_setup_into_a_chosen_folder_records_it_so_the_variable_can_go(corpus, install_commands, tmp_path, monkeypatch):
    """Every later program, assistant apps included, finds the installation without DAECORE_HOME."""
    from daecore.relay_support import home_location

    chosen = tmp_path / 'chosen'
    chosen.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(chosen))

    apply(corpus, install_commands["commands"])

    monkeypatch.delenv('DAECORE_HOME')
    assert home_location.daecore_home() == chosen.resolve()


def test_setup_stops_before_any_change_when_the_folder_cannot_be_recorded(corpus, install_commands, tmp_path, monkeypatch):
    from daecore import home_pointer

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'chosen'))
    monkeypatch.setattr(home_pointer, 'record_home', lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError('disk full')))

    _plan, result = apply(corpus, install_commands["commands"])

    assert result.exit_code == 1
    assert not (tmp_path / 'chosen' / 'daecore.toml').exists()
