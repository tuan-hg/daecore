"""Real-handler evidence for human-data and machine-data output branches.

These tests deliberately exercise the command handlers, not only the shared
renderer.  The state matrix composes these command-specific channel checks
with the terminal-tier renderer snapshots.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.cli import (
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
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )
    from daecore.storage.meta_store import open_meta_store

    with _store_scope():
        meta = open_meta_store(home, master)
        ledger = meta.assurance_ledger()
        event_ids = []
        for index in range(3):
            event = ledger.append(
                AssuranceEventType.DECISION_COMMITTED,
                {"decision_kind": f"output_test_{index}", "outcome": "accepted"},
                event_id=f"AE-output-{index}",
                correlation_id="output-test",
            )
            event_ids.append(event.event_id)
        write_signed_checkpoint(
            meta_store=meta,
            ledger=ledger,
            signing_seed=derive_signing_seed(master),
        )
        meta.close()
    return tuple(event_ids)


def _patch_assurance_authority(monkeypatch, master: bytes) -> None:
    from daecore.assurance.access import open_assurance_authority

    def opener(*, home_dir):
        return open_assurance_authority(
            home_dir=home_dir,
            key_resolver=lambda **_kwargs: SimpleNamespace(key=master),
        )

    monkeypatch.setattr(verify_commands, "open_assurance_authority", opener)


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_verify_anchor_success_uses_exact_data_channel(
    tmp_path, monkeypatch, capsys, fmt,
):
    master = b"\xa6" * 32
    _seed_checkpoint(tmp_path, master)
    _patch_assurance_authority(monkeypatch, master)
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
    master = b"\xa7" * 32
    event_ids = _seed_checkpoint(tmp_path, master)
    _patch_assurance_authority(monkeypatch, master)

    code = verify_commands.cmd_verify_inclusion(
        SimpleNamespace(
            home=str(tmp_path), event_id=event_ids[1], against=None, format=fmt,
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
    from daecore.memory.store import MemoryStore

    return MemoryStore(
        SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / "memory")
    )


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
        assert captured.out.count("lifecycle: Native memory sync") == 1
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
        # A markdown zero state still owns stdout, but `search` has nothing to
        # head: it reports the empty result as a status line, not a document.
        ("search", "markdown", "  · no generated memory matched"),
        ("search", "json", None),
        ("map", "markdown", "\nMemory map"),
        ("map", "json", None),
    ],
)
def test_formatted_memory_leaf_zero_state_uses_exact_data_channel(
    tmp_path, monkeypatch, capsys, leaf, fmt, heading,
):
    store = _memory_store(tmp_path)
    monkeypatch.setattr(memory_commands, "_memory_store", lambda _args: store)
    cases = {
        "search": (
            memory_commands.cmd_memory_search,
            SimpleNamespace(query="missing", tier=None, limit=5, format=fmt),
        ),
        "map": (
            memory_commands.cmd_memory_map,
            SimpleNamespace(
                json=(fmt == "json"), type=None, tier=None, tier_mode=None,
                attention=None, workspace=None, all=False, limit=50,
            ),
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
        assert "Saved memory" in captured.out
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
        "daecore.daemon.status.build_snapshot",
        lambda: {"alive": False},
    )

    code = daemon_commands.cmd_status(
        SimpleNamespace(json=False, live=False, project_root=tmp_path)
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "System status" in rendered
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
        "all": False,
        "verbose": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_doctor_human_report_is_flat_and_closes_with_timed_verdict(
    monkeypatch, capsys,
):
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.contracts import (
        AreaResult,
        DoctorResult,
        DoctorVerdict,
    )

    result = DoctorResult(
        completed=True,
        verdict=DoctorVerdict.PASS,
        evidence_persisted=True,
        areas=tuple(
            AreaResult(area.value, DoctorVerdict.PASS, ())
            for area in AssuranceArea
        ),
        repairs=(),
        duration_ms=0,
    )
    monkeypatch.setattr(
        "daecore.cli.daemon_commands.doctor.run_standard_doctor",
        lambda **_kwargs: result,
    )

    code = daemon_commands.cmd_doctor(_doctor_args())

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "Daecore Doctor" not in rendered
    assert "Runtime & configuration " in rendered
    assert "..." in rendered
    assert "lifecycle:" not in rendered
    assert "All 9 areas passed" in rendered
    assert "0.0s" in rendered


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
    assert rendered.count("lifecycle: Memory reclassification") == 1
    assert rendered.count("  Success! —") == 1
