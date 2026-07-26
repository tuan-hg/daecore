"""Real-handler evidence for human-data and machine-data output branches.

These tests deliberately exercise the command handlers, not only the shared
renderer.  The state matrix composes these command-specific channel checks
with the terminal-tier renderer snapshots.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore import term
from daecore.cli import (
    archon_commands,
    daemon_commands,
    event_commands,
    exit_codes,
    memory_commands,
    verify_commands,
)


def _store_scope(operation_type: str | None = None):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    operation_type = operation_type or INTERNAL_OPERATION_TYPES[
        'canonical-store-mutation'
    ]
    initiator = (
        Initiator.CLI
        if operation_type.startswith('daecore.cli.')
        else Initiator.INTERNAL
    )
    return operation_scope(operation_type, initiator=initiator)


def _assert_data_channel(rendered: str, *, fmt: str, title: str) -> None:
    assert rendered
    assert "\x1b[" not in rendered
    assert "lifecycle:" not in rendered
    if fmt == "json":
        assert isinstance(json.loads(rendered), dict)
    else:
        assert rendered.startswith(f"# {title}\n\n- status: ")


@pytest.mark.parametrize(
    ("leaf", "fmt", "title"),
    [
        ("log", "markdown", "Archon decision log"),
        ("log", "json", "Archon decision log"),
        ("breach", "markdown", "Breach status"),
        ("breach", "json", "Breach status"),
        ("feedback-list", "markdown", "Feedback log"),
        ("feedback-list", "json", "Feedback log"),
    ],
)
def test_archon_read_zero_state_uses_exact_data_channel(
    tmp_path, capsys, leaf, fmt, title,
):
    handlers = {
        "log": (
            archon_commands.cmd_archon_log,
            SimpleNamespace(
                home=str(tmp_path), kind=None, since=None, limit=None, format=fmt,
            ),
        ),
        "breach": (
            archon_commands.cmd_breach_status,
            SimpleNamespace(home=str(tmp_path), format=fmt),
        ),
        "feedback-list": (
            archon_commands.cmd_feedback_list,
            SimpleNamespace(
                home=str(tmp_path), limit=50, project_id=None,
                all_projects=False, format=fmt,
            ),
        ),
    }
    handler, args = handlers[leaf]

    assert handler(args) == exit_codes.OK

    captured = capsys.readouterr()
    assert captured.err == ""
    _assert_data_channel(captured.out, fmt=fmt, title=title)


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_archon_feedback_submit_success_uses_exact_data_channel(
    tmp_path, monkeypatch, capsys, fmt,
):
    from daecore.storage.meta_store import open_meta_store

    master = b"\xa5" * 32
    with _store_scope():
        meta = open_meta_store(tmp_path, master)
        meta.read_archon_global()
        meta.close()
    monkeypatch.setattr(archon_commands, "_resolve_master_key", lambda _home: master)

    with _store_scope('daecore.cli.archon.feedback.submit'):
        code = archon_commands.cmd_feedback_submit(
            SimpleNamespace(
                home=str(tmp_path),
                kind="general",
                source="operator",
                content="The retrieval receipt needs a clearer source label.",
                target_memory_id=None,
                project_id=None,
                format=fmt,
            )
        )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ""
    _assert_data_channel(captured.out, fmt=fmt, title="Feedback receipt")


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_archon_acknowledge_success_uses_exact_requested_channel(
    tmp_path, monkeypatch, capsys, fmt,
):
    from daecore.archon.breach import BreachWatcher
    from daecore.storage.meta_store import open_meta_store

    master = b"\xa4" * 32
    watcher = BreachWatcher(tmp_path)
    watcher.check_page_checksum(conn=None, verifier=lambda _conn: False)
    with _store_scope():
        meta = open_meta_store(tmp_path, master)
        meta.read_archon_global()
        meta.close()
    monkeypatch.setattr(archon_commands, "_resolve_master_key", lambda _home: master)

    with _store_scope('daecore.cli.archon.acknowledge'):
        code = archon_commands.cmd_breach_acknowledge(
            SimpleNamespace(
                home=str(tmp_path),
                reason="operator verified the restored chain",
                acknowledge_breach=True,
                non_interactive=True,
                confirm_sentence=archon_commands.BREACH_ACKNOWLEDGE_SENTENCE,
                format=fmt,
            )
        )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ""
    assert not BreachWatcher(tmp_path).current_state().active
    if fmt == "json":
        assert json.loads(captured.out)["ok"] is True
        assert "lifecycle:" not in captured.out
    else:
        assert captured.out.count("lifecycle: daecore archon acknowledge") == 1
        assert captured.out.count("  Success! —") == 1


@pytest.mark.parametrize(
    ("leaf", "fmt", "title"),
    [
        ("chain", "markdown", "Chain verification"),
        ("chain", "json", "Chain verification"),
        ("checkpoint", "markdown", "Checkpoint verification"),
        ("checkpoint", "json", "Checkpoint verification"),
    ],
)
def test_verify_zero_state_uses_exact_data_channel(
    tmp_path, capsys, leaf, fmt, title,
):
    handlers = {
        "chain": verify_commands.cmd_verify_chain,
        "checkpoint": verify_commands.cmd_verify_checkpoint,
    }
    args = SimpleNamespace(home=str(tmp_path), against=None, format=fmt)

    assert handlers[leaf](args) == exit_codes.OK

    captured = capsys.readouterr()
    assert captured.err == ""
    _assert_data_channel(captured.out, fmt=fmt, title=title)


def _seed_checkpoint(home, master: bytes):
    from daecore.archon.chain import ChainRow
    from daecore.archon.transparency import (
        derive_signing_seed,
        write_checkpoint_over_streams,
    )
    from daecore.storage.meta_store import open_meta_store

    with _store_scope():
        meta = open_meta_store(home, master)
        rows = [
            ChainRow(
                i,
                f"AD-{i}",
                f"2026-07-13T12:0{i}:00Z",
                "0" * 64,
                f"{i:064d}",
                {"i": i},
            )
            for i in range(3)
        ]
        write_checkpoint_over_streams(
            meta_store=meta,
            signing_seed=derive_signing_seed(master),
            streams={"archon_global.seg-001": rows},
        )
        meta.close()


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_verify_anchor_success_uses_exact_data_channel(
    tmp_path, monkeypatch, capsys, fmt,
):
    master = b"\xa6" * 32
    _seed_checkpoint(tmp_path, master)
    monkeypatch.setattr(verify_commands, "_resolve_master_key", lambda _home: master)
    destination = tmp_path / f"anchor-{fmt}.json"

    code = verify_commands.cmd_anchor_export(
        SimpleNamespace(
            home=str(tmp_path), to="file", output=str(destination), format=fmt,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert destination.is_file()
    assert captured.err == ""
    _assert_data_channel(captured.out, fmt=fmt, title="Anchor export")


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_verify_inclusion_success_uses_exact_data_channel(
    tmp_path, monkeypatch, capsys, fmt,
):
    from daecore.archon.chain import read_global_chain
    from daecore.archon.decisions import ArchonAction, DecisionLog, make_decision
    from daecore.archon.transparency import (
        derive_signing_seed,
        write_checkpoint_over_streams,
    )
    from daecore.storage.meta_store import open_meta_store

    master = b"\xa7" * 32
    with _store_scope():
        meta = open_meta_store(tmp_path, master)
        log = DecisionLog(meta)
        decisions = [
            make_decision(action=ArchonAction.REPAIR_LAYER, rationale=f"repair-{i}")
            for i in range(3)
        ]
        for decision in decisions:
            log.record(decision)
        rows = read_global_chain(meta)
        write_checkpoint_over_streams(
            meta_store=meta,
            signing_seed=derive_signing_seed(master),
            streams={"archon_global.seg-001": rows},
        )
        meta.close()
    monkeypatch.setattr(verify_commands, "_resolve_master_key", lambda _home: master)

    code = verify_commands.cmd_verify_inclusion(
        SimpleNamespace(
            home=str(tmp_path), decision_id=decisions[1].decision_id,
            segment=None, against=None, format=fmt,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ""
    _assert_data_channel(captured.out, fmt=fmt, title="Inclusion verification")


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_verify_events_success_uses_exact_data_channel(
    tmp_path, capsys, fmt,
):
    (tmp_path / "mcp_events.jsonl").write_text(
        json.dumps(
            {
                "timestamp": "2026-07-13T12:00:00+00:00",
                "kind": "read_audit",
                "level": "info",
                "tool": "recall_risks",
                "records_read": 1,
                "duration_ms": 4.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    code = event_commands.cmd_verify_events(
        SimpleNamespace(home=str(tmp_path), format=fmt)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ""
    _assert_data_channel(captured.out, fmt=fmt, title="Event verification")


def _memory_store(tmp_path):
    from daecore.memory import MemoryStore

    return MemoryStore(
        SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / "memory")
    )


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_memory_bootstrap_golden_success_uses_exact_requested_channel(
    tmp_path, monkeypatch, capsys, fmt,
):
    output = tmp_path / f"golden-{fmt}.jsonl"
    monkeypatch.setattr(
        memory_commands,
        "_load_config",
        lambda _args: SimpleNamespace(repo_root=tmp_path),
    )
    monkeypatch.setattr(memory_commands, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.eval.memory.build_memory_golden_cases",
        lambda *_args, **_kwargs: [
            {"id": "case-1", "query": "approval parity", "expected_ids": ["mem-1"]}
        ],
    )

    code = memory_commands.cmd_memory_bootstrap_golden(
        SimpleNamespace(
            output=str(output), target_per_type=1, force=False, format=fmt,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert output.is_file()
    assert captured.err == ""
    if fmt == "json":
        assert json.loads(captured.out)["case_count"] == 1
        assert "lifecycle:" not in captured.out
    else:
        assert "daecore memory bootstrap-golden" in captured.out
        assert "wrote 1 case(s)" in captured.out
        assert "lifecycle:" not in captured.out


def test_memory_capture_context_success_uses_exact_data_channel(
    tmp_path, monkeypatch, capsys,
):
    class _Searcher:
        def __init__(self, *_args, **_kwargs):
            pass

        def close(self):
            pass

    index_path = tmp_path / "index.db"
    index_path.touch()
    config = SimpleNamespace(
        repo_root=tmp_path,
        memory_root=tmp_path / "memory",
        index_path=index_path,
        embedder_model="test/embedder",
        reranker_model="test/reranker",
        sources=[],
    )
    monkeypatch.setattr(memory_commands, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: True
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer._index_is_stale", lambda _config: False
    )
    monkeypatch.setattr("daecore.retrieval.searcher.SemanticSearcher", _Searcher)
    monkeypatch.setattr(
        "daecore.retrieval.indexer.make_embedder", lambda **_kwargs: object()
    )
    monkeypatch.setattr(
        "daecore.eval.memory.load_memory_golden_set", lambda _path: []
    )
    monkeypatch.setattr(
        "daecore.eval.context.capture_context_bundles_for_cases",
        lambda *_args, **_kwargs: {"bundles": {}, "case_count": 0},
    )

    code = memory_commands.cmd_memory_capture_context(
        SimpleNamespace(
            golden=str(tmp_path / "golden.jsonl"),
            output=None,
            max_per_source=4,
            max_memory=6,
            threshold=0.2,
            include_candidates=False,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ""
    assert json.loads(captured.out) == {"bundles": {}, "case_count": 0}
    assert "\x1b[" not in captured.out
    assert "lifecycle:" not in captured.out


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_memory_sync_native_success_uses_exact_requested_channel(
    monkeypatch, capsys, fmt,
):
    report = SimpleNamespace(
        sources_detected=1,
        sources_selected=1,
        files_seen=2,
        records_imported=1,
        records_updated=0,
        records_withdrawn=0,
        records_pending_removal=0,
        transient_unavailable_sources=0,
        skipped_unchanged=1,
        skipped_tombstoned=0,
        skipped_oversize=0,
        scanner_flagged=0,
        scanner_unavailable=0,
        errors=(),
    )
    monkeypatch.setattr(
        memory_commands,
        "_load_config",
        lambda _args: SimpleNamespace(repo_root="repo"),
    )
    monkeypatch.setattr(
        "daecore.memory.native_import.sync_native_memory_sources",
        lambda *_args, **_kwargs: report,
    )

    code = memory_commands.cmd_memory_sync_native(
        SimpleNamespace(confirm_detected=True, format=fmt)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ""
    if fmt == "json":
        assert json.loads(captured.out)["records_imported"] == 1
        assert "lifecycle:" not in captured.out
    else:
        assert captured.out.count("lifecycle: daecore memory sync-native") == 1
        assert captured.out.count("  Success! —") == 1


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_memory_sync_native_reports_chunks_refused_for_size(monkeypatch, capsys, fmt):
    # A refused chunk is dropped data. Reporting only what was imported would
    # read as full coverage, so the count must reach the operator in both
    # channels.
    report = SimpleNamespace(
        sources_detected=1,
        sources_selected=1,
        files_seen=1,
        records_imported=1,
        records_updated=0,
        records_withdrawn=0,
        records_pending_removal=0,
        transient_unavailable_sources=0,
        skipped_unchanged=0,
        skipped_tombstoned=0,
        skipped_oversize=4,
        scanner_flagged=0,
        scanner_unavailable=0,
        errors=(),
    )
    monkeypatch.setattr(
        memory_commands,
        "_load_config",
        lambda _args: SimpleNamespace(repo_root="repo"),
    )
    monkeypatch.setattr(
        "daecore.memory.native_import.sync_native_memory_sources",
        lambda *_args, **_kwargs: report,
    )

    code = memory_commands.cmd_memory_sync_native(
        SimpleNamespace(confirm_detected=True, format=fmt)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    if fmt == "json":
        assert json.loads(captured.out)["skipped_oversize"] == 4
    else:
        assert "4" in captured.out
        assert "too large" in captured.out


@pytest.mark.parametrize(
    ("leaf", "fmt", "heading"),
    [
        ("brief", "markdown", "# Daecore memory brief:"),
        ("brief", "json", None),
        ("budget", "markdown", "# Memory budget"),
        ("budget", "json", None),
        ("graph", "markdown", "# Memory graph"),
        ("graph", "json", None),
        ("map", "markdown", "\nMemory inventory"),
        ("map", "json", None),
        ("compact", "markdown", "# Memory compaction"),
        ("compact", "json", None),
    ],
)
def test_formatted_memory_leaf_zero_state_uses_exact_data_channel(
    tmp_path, monkeypatch, capsys, leaf, fmt, heading,
):
    store = _memory_store(tmp_path)
    monkeypatch.setattr(memory_commands, "_memory_store", lambda _args: store)
    cases = {
        "brief": (
            memory_commands.cmd_brief,
            SimpleNamespace(query="missing", limit=5, format=fmt),
        ),
        "budget": (
            memory_commands.cmd_memory_budget,
            SimpleNamespace(format=fmt),
        ),
        "graph": (
            memory_commands.cmd_memory_graph,
            SimpleNamespace(format=fmt),
        ),
        "map": (
            memory_commands.cmd_memory_map,
            SimpleNamespace(
                    json=(fmt == "json"), type=None, tier=None, attention=None,
                workspace=None, flagged=False, all=False, limit=50,
            ),
        ),
        "compact": (
            memory_commands.cmd_memory_compact,
            SimpleNamespace(apply=False, format=fmt),
        ),
    }
    handler, args = cases[leaf]

    assert handler(args) == exit_codes.OK

    captured = capsys.readouterr()
    assert captured.err == ""
    assert "\x1b[" not in captured.out
    if fmt == "json":
        json.loads(captured.out)
    else:
        assert captured.out.startswith(heading)


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_memory_search_hit_uses_exact_data_channel(
    tmp_path, monkeypatch, capsys, fmt,
):
    from daecore.memory import MemoryTier

    store = _memory_store(tmp_path)
    store.remember("Prefer explicit source selection for native imports.", tier=MemoryTier.SHORT)
    monkeypatch.setattr(memory_commands, "_memory_store", lambda _args: store)

    assert memory_commands.cmd_memory_search(
        SimpleNamespace(
            query="explicit source selection", tier=None, limit=5, format=fmt,
        )
    ) == exit_codes.OK

    captured = capsys.readouterr()
    assert captured.err == ""
    assert "\x1b[" not in captured.out
    if fmt == "json":
        assert json.loads(captured.out)[0]["record"]["content"].startswith("Prefer")
    else:
        assert "Prefer explicit source selection" in captured.out


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_memory_maintain_report_uses_exact_data_channel(
    monkeypatch, capsys, fmt,
):
    report = {"issues": [], "candidates": [], "_private": "not emitted"}
    monkeypatch.setattr(
        memory_commands,
        "_load_config",
        lambda _args: SimpleNamespace(repo_root="repo"),
    )
    monkeypatch.setattr(
        "daecore.agentic.maintenance_report", lambda *_args, **_kwargs: report
    )
    monkeypatch.setattr(
        "daecore.agentic.render_maintenance_markdown",
        lambda _report: "# Memory maintenance\n\nNo issues found.",
    )

    code = memory_commands.cmd_maintain(
        SimpleNamespace(
            query_limit=20,
            candidate_stale_days=30,
            candidate_min_keep_confidence=0.5,
            candidate_hygiene_limit=100,
            apply_safe=False,
            candidate_limit=50,
            format=fmt,
            fail_on_error=False,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ""
    if fmt == "json":
        assert "_private" not in json.loads(captured.out)
    else:
        assert captured.out.startswith("# Memory maintenance")


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_remember_success_uses_exact_requested_channel(
    tmp_path, monkeypatch, capsys, fmt,
):
    store = _memory_store(tmp_path)
    monkeypatch.setattr(memory_commands, "_memory_store", lambda _args: store)

    code = memory_commands.cmd_remember(
        SimpleNamespace(
            content="Keep approval separate from source selection.",
            tier="short",
            source="operator",
            format=fmt,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ""
    if fmt == "json":
        assert json.loads(captured.out)["content"].startswith("Keep approval")
        assert "lifecycle:" not in captured.out
    else:
        assert "daecore remember" in captured.out
        assert "remembered mem_" in captured.out
        assert "0.0s" in captured.out


def test_status_human_snapshot_is_flat_and_closes_with_timed_verdict(
    tmp_path, monkeypatch, capsys,
):
    from daecore.sentinel.lifecycle import StatusReport

    report = StatusReport(
        user_disabled=False,
        user_sentinel=tmp_path / "disabled",
        project_disabled=False,
        project_sentinel=tmp_path / "project-disabled",
        daecore_home=tmp_path,
        memory_store_present=False,
        notes=[],
    )
    monkeypatch.setattr("daecore.sentinel.lifecycle.status", lambda **_kw: report)
    monkeypatch.setattr(
        "daecore.doctor.live_status.build_snapshot",
        lambda: {"alive": False},
    )

    code = daemon_commands.cmd_status(
        SimpleNamespace(json=False, live=False, project_root=tmp_path)
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "daecore status" in rendered
    assert "lifecycle:" not in rendered
    assert "status ready" in rendered
    assert "0.0s" in rendered


def _doctor_args(**overrides):
    values = {
        "json": False,
        "fix": False,
        "yes": False,
        "dry_run": False,
        "project_root": None,
        "three_state": False,
        "all": False,
        "verbose": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_doctor_human_report_is_flat_and_closes_with_timed_verdict(
    tmp_path, monkeypatch, capsys,
):
    from daecore.doctor.signals import DoctorFinding

    config = SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / "memory")
    monkeypatch.setattr(daemon_commands, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.doctor.checks.run_all_checks",
        lambda *_args, **_kwargs: ([DoctorFinding("python", "OK", "3.12")], {}),
    )

    code = daemon_commands.cmd_doctor(_doctor_args(project_root=tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "daecore doctor" in rendered
    assert "lifecycle:" not in rendered
    assert "all 1 checks passed" in rendered
    assert "0.0s" in rendered


def test_doctor_fix_uses_one_connected_lifecycle_verdict(
    tmp_path, monkeypatch, capsys,
):
    from daecore.doctor.signals import DoctorFinding

    config = SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / "memory")
    monkeypatch.setattr(daemon_commands, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.doctor.checks.run_all_checks",
        lambda *_args, **_kwargs: (
            [DoctorFinding("runtime", "WARN", "repair available")],
            {},
        ),
    )
    monkeypatch.setattr(
        "daecore.doctor.checks.run_fix", lambda **_kwargs: exit_codes.OK
    )

    code = daemon_commands.cmd_doctor(
        _doctor_args(fix=True, yes=True, project_root=tmp_path)
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert rendered.count("lifecycle: daecore doctor --fix") == 1
    assert rendered.count("  Success! —") == 1


def test_connected_doctor_keeps_required_next_action_in_parent_lifecycle(
    tmp_path, monkeypatch, capsys,
):
    from daecore.doctor.signals import DoctorFinding

    config = SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / "memory")
    monkeypatch.setattr(daemon_commands, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.doctor.checks.run_all_checks",
        lambda *_args, **_kwargs: (
            [DoctorFinding("host", "ACTIVATION", "host integration is inactive")],
            {},
        ),
    )

    with term.lifecycle("daecore install") as flow:
        code = daemon_commands.cmd_doctor(
            _doctor_args(project_root=tmp_path, three_state=True),
            connected=True,
        )
        flow.finish("failed", detail="doctor requires operator action")

    rendered = capsys.readouterr().out
    assert code == exit_codes.FAILED
    assert "next action" in rendered
    assert "complete the surfaced handoff before rerunning checks" in rendered


@pytest.mark.parametrize("verb", ["enable", "disable"])
def test_lifecycle_toggle_noop_is_one_flat_timed_verdict(
    tmp_path, monkeypatch, capsys, verb,
):
    result = SimpleNamespace(
        status="noop",
        scope="user",
        target_path=tmp_path / "disabled",
        detail="already in the requested state",
    )
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.is_disabled",
        lambda **_kwargs: verb == "disable",
    )
    # A sentinel no-op still reconciles the daemon (see
    # `_reconcile_daemon_for_noop`); mock the probe quiet (already in the
    # target state) so this stays a pure sentinel-rendering test.
    if verb == "enable":
        monkeypatch.setattr(
            "daecore.sentinel.lifecycle.enable", lambda **_kwargs: [result]
        )
        monkeypatch.setattr(
            daemon_commands,
            "_start_daemon_for_lifecycle",
            lambda: SimpleNamespace(status="running", detail="already healthy"),
        )
        handler = daemon_commands.cmd_enable
    else:
        monkeypatch.setattr(
            "daecore.sentinel.lifecycle.disable", lambda **_kwargs: [result]
        )
        monkeypatch.setattr(
            daemon_commands,
            "_stop_daemon_for_lifecycle",
            lambda: SimpleNamespace(status="absent", detail="already down"),
        )
        handler = daemon_commands.cmd_disable

    code = handler(
        SimpleNamespace(
            project_root=tmp_path, scope="user", dry_run=False, reason=None,
        )
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "lifecycle:" not in rendered
    assert f"already {verb}d" in rendered
    assert "0.0s" in rendered


@pytest.mark.parametrize("verb", ["enable", "disable"])
def test_lifecycle_toggle_noop_daemon_repair_is_still_flat(
    tmp_path, monkeypatch, capsys, verb,
):
    """A no-op sentinel whose daemon needed repair still renders flat.

    The sentinel not changing is not proof the daemon already matched it — a
    prior run may have flipped the sentinel and then failed to stop/start the
    daemon. That repair surfaces as an extra line, but the verdict stays the
    single-command flat form (no `term.lifecycle` rail), since only the
    already-mismatched-sentinel path escalates to the rail.
    """
    result = SimpleNamespace(
        status="noop",
        scope="user",
        target_path=tmp_path / "disabled",
        detail="already in the requested state",
    )
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.is_disabled",
        lambda **_kwargs: verb == "disable",
    )
    if verb == "enable":
        monkeypatch.setattr(
            "daecore.sentinel.lifecycle.enable", lambda **_kwargs: [result]
        )
        monkeypatch.setattr(
            daemon_commands,
            "_start_daemon_for_lifecycle",
            lambda: SimpleNamespace(status="started", detail="was down; now healthy"),
        )
        handler = daemon_commands.cmd_enable
    else:
        monkeypatch.setattr(
            "daecore.sentinel.lifecycle.disable", lambda **_kwargs: [result]
        )
        monkeypatch.setattr(
            daemon_commands,
            "_stop_daemon_for_lifecycle",
            lambda: SimpleNamespace(status="stopped", detail="was reachable; now down"),
        )
        handler = daemon_commands.cmd_disable

    code = handler(
        SimpleNamespace(
            project_root=tmp_path, scope="user", dry_run=False, reason=None,
        )
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "lifecycle:" not in rendered
    assert f"already {verb}d" in rendered


def test_lifecycle_toggle_dry_run_names_non_mutating_preview(
    tmp_path, monkeypatch, capsys,
):
    result = SimpleNamespace(
        status="dry-run-create",
        scope="user",
        target_path=tmp_path / "disabled",
        detail="would create sentinel",
    )
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.disable", lambda **_kwargs: [result]
    )

    code = daemon_commands.cmd_disable(
        SimpleNamespace(
            project_root=tmp_path, scope="user", dry_run=True, reason=None,
        )
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "lifecycle preview ready · no changes applied" in rendered
    assert "lifecycle state updated" not in rendered


def test_memory_reclassify_apply_uses_one_connected_lifecycle_verdict(
    tmp_path, monkeypatch, capsys,
):
    from contextlib import nullcontext

    from daecore.scripts import mcp_launcher

    store = SimpleNamespace(memory_dir=tmp_path / "memory")
    monkeypatch.setattr(memory_commands, "_load_config", lambda _args: object())
    monkeypatch.setattr(
        mcp_launcher,
        "daemon_endpoint_alive",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        memory_commands, "_memory_store", lambda _args, _config: store
    )
    monkeypatch.setattr(
        "daecore.daemon.filelock.acquire_held_lock",
        lambda _path: nullcontext(),
    )
    monkeypatch.setattr(
        memory_commands,
        "_cmd_reclassify_locked",
        lambda *_args, **_kwargs: exit_codes.OK,
    )

    code = memory_commands.cmd_reclassify(
        SimpleNamespace(all_workspaces=True, dry_run=False)
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert rendered.count("lifecycle: daecore memory reclassify") == 1
    assert rendered.count("  Success! —") == 1
