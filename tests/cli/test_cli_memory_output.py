from __future__ import annotations

import ast
import io
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import cli
from daecore.cli import exit_codes
from daecore.cli import memory_commands as memory
from daecore.cli.memory_commands import verbs

# Tests whose seeding or direct handler calls reach guarded store writers
# without the parser's admission step opt into this ambient coordinator
# per-test. A module-wide mark would break the reclassify tests below —
# their fenced flow admits its own offline operation and cannot borrow an
# ambient one.
_STORE_WRITE_AUTHORITY = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture(autouse=True)
def _isolate_daemon_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        'daemon_endpoint_alive',
        lambda *_args, **_kwargs: False,
    )


def _sync_report(*, errors=()):
    return SimpleNamespace(
        sources_detected=1,
        sources_selected=1,
        files_seen=2,
        records_imported=0,
        records_updated=0,
        records_withdrawn=0,
        records_pending_removal=0,
        transient_unavailable_sources=0,
        skipped_unchanged=2,
        skipped_tombstoned=0,
        skipped_oversize=0,
        scanner_flagged=0,
        scanner_unavailable=0,
        errors=tuple(errors),
    )


@pytest.fixture
def registered_maintenance_workspace(monkeypatch):
    monkeypatch.setattr(
        verbs,
        '_registered_workspace_for',
        lambda root: SimpleNamespace(
            root_path=str(root),
            display_name=Path(root).name or 'workspace',
            disabled=False,
        ),
    )


class _OutputSearcher:
    def __init__(self, *_args, **_kwargs):
        pass

    def close(self):
        pass


def _configure_explicit_output_leaf(monkeypatch, tmp_path, leaf):
    index_path = tmp_path / "index.db"
    index_path.touch(exist_ok=True)
    config = SimpleNamespace(
        repo_root=tmp_path,
        index_path=index_path,
        embedder_model="test/embedder",
        reranker_model="test/reranker",
        sources=[],
    )
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        memory,
        "_memory_store",
        lambda _args, _config=None: object(),
    )
    monkeypatch.setattr(
        "daecore.eval.memory.load_memory_golden_set", lambda _path: []
    )
    if leaf == "baseline":
        monkeypatch.setattr(
            "daecore.eval.memory.build_memory_eval_baseline",
            lambda *_args, **_kwargs: {
                "eval": {"passed": True},
                "marker": threading.current_thread().name,
            },
        )
        return memory.cmd_memory_baseline, SimpleNamespace(
            golden=str(tmp_path / "golden.jsonl"),
            output=None,
            strict=False,
            min_training_examples=1,
            min_recall_at_k=1.0,
            max_forbidden_hit_rate=0.0,
            max_stale_hit_rate=0.0,
            max_overload_hit_rate=None,
            max_candidate_hit_rate=None,
        )
    if leaf == "export-training":
        monkeypatch.setattr(
            "daecore.memory.build_training_examples",
            lambda _store: [{"marker": threading.current_thread().name}],
        )
        return memory.cmd_memory_export_training, SimpleNamespace(
            output=None,
            dataset=False,
            split_seed=0,
            validation_fraction=0.2,
            holdout_fraction=0.2,
        )

    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: True
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer._index_is_stale", lambda _config: False
    )
    monkeypatch.setattr(
        "daecore.retrieval.searcher.SemanticSearcher", _OutputSearcher
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer.make_embedder", lambda **_kwargs: object()
    )
    monkeypatch.setattr(
        "daecore.eval.context.capture_context_bundles_for_cases",
        lambda *_args, **_kwargs: {"marker": threading.current_thread().name},
    )
    return memory.cmd_memory_capture_context, SimpleNamespace(
        golden=str(tmp_path / "golden.jsonl"),
        output=None,
        max_per_source=4,
        max_memory=6,
        threshold=0.2,
        include_candidates=False,
    )


def _read_explicit_output(path: Path, leaf: str) -> dict:
    text = path.read_text(encoding="utf-8")
    if leaf == "export-training":
        return json.loads(text.strip())
    return json.loads(text)


def _real_memory_store(tmp_path):
    from daecore.memory import MemoryStore

    return MemoryStore(
        SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / "memory")
    )


def _overlapping_store_provider(store):
    barrier = threading.Barrier(2)

    def _provide(*_args, **_kwargs):
        barrier.wait(timeout=5)
        return store

    return _provide


class _InterruptedOutputWrite:
    def __init__(self, handle, exc):
        self._handle = handle
        self._exc = exc

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._handle.__exit__(exc_type, exc, tb)

    def write(self, _text):
        raise self._exc

    def __getattr__(self, name):
        return getattr(self._handle, name)


def _configure_mutation_leaf_failure(monkeypatch, tmp_path, leaf, failure):
    def _raise_failure(*_args, **_kwargs):
        raise failure

    if leaf == "brief":
        # brief is read-only: the failure seam is the search itself.
        monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
        monkeypatch.setattr("daecore.memory.search_memory", _raise_failure)
        return memory.cmd_brief, SimpleNamespace(query="query", limit=5, format="json")
    if leaf == "remember":
        monkeypatch.setattr(
            memory, "_memory_store", lambda _args: SimpleNamespace(remember=_raise_failure)
        )
        return memory.cmd_remember, SimpleNamespace(
            content="note", tier="short", source="operator",
            format="markdown",
        )
    if leaf == "activate":
        monkeypatch.setattr(
            memory, "_memory_store", lambda _args: SimpleNamespace(activate=_raise_failure)
        )
        return memory.cmd_memory_activate, SimpleNamespace(
            id="mem_1", event="used", reason=None, coactivate=[],
        )
    if leaf == "clear-flag":
        monkeypatch.setattr(
            memory, "_memory_store",
            lambda _args: SimpleNamespace(patch_matching_under_lock=_raise_failure),
        )
        return memory.cmd_memory_clear_flag, SimpleNamespace(memory_id="mem_1", json=False)
    if leaf == "compact":
        monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
        monkeypatch.setattr("daecore.memory.memory_compaction_plan", _raise_failure)
        return memory.cmd_memory_compact, SimpleNamespace(apply=True, format="json")
    if leaf == "decay":
        monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
        monkeypatch.setattr("daecore.memory.apply_decay", _raise_failure)
        return memory.cmd_memory_decay, SimpleNamespace(apply=True)
    if leaf == "revert-correction":
        monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
        monkeypatch.setattr("daecore.memory.correction.revert_correction", _raise_failure)
        return memory.cmd_correction_revert, SimpleNamespace(
            correction_id="corr_1", reason=None,
        )
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr("daecore.memory.synthesize_coactivations", _raise_failure)
    return memory.cmd_memory_synthesize, SimpleNamespace(threshold=2, apply=True)


def test_memory_search_no_result_uses_designed_empty_state(monkeypatch, capsys):
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr("daecore.memory.search_memory", lambda *_args, **_kwargs: [])

    code = memory.cmd_memory_search(
        SimpleNamespace(query="missing", tier=None, limit=5, format="markdown")
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "\u00b7 no generated memory matched" in captured.out
    assert "no matching memories found" in captured.out
    assert "0.0s" in captured.out
    assert captured.err == ""
    assert "ERROR:" not in captured.out


def test_brief_empty_store_is_plain_zero_state(monkeypatch, tmp_path, capsys):
    store = _real_memory_store(tmp_path)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_brief(SimpleNamespace(query="missing", limit=5, format="json"))

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert json.loads(captured.out) == []
    assert captured.err == ""


def test_brief_memory_only_workspace_returns_hit_without_index(
    monkeypatch, tmp_path, capsys,
):
    from daecore.memory import MemoryTier

    store = _real_memory_store(tmp_path)
    record = store.remember(
        "Use exact decimal arithmetic for transfer amounts.",
        tier=MemoryTier.SHORT,
    )
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_brief(
        SimpleNamespace(query="exact decimal transfer", limit=5, format="json")
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert json.loads(captured.out)[0]["id"] == record.id
    # brief is read-only: rendering must not reinforce the hit.
    assert store.get(record.id).activation_count == 0
    assert not (tmp_path / "index.db").exists()


def test_brief_withholds_scanner_flagged_and_stays_read_only(
    monkeypatch, tmp_path, capsys,
):
    # A scanner-flagged record must not be rendered. Both records are current
    # and match the query, so only the scanner flag can explain the flagged
    # record's absence. brief is read-only, so neither record is reinforced.
    from daecore.memory import MemoryTier
    from daecore.memory.coordinates import Attention

    store = _real_memory_store(tmp_path)
    clean = store.remember(
        "injection marker gamma companion", tier=MemoryTier.LONG,
        attention=Attention.ESTABLISHED,
    )
    flagged = store.remember(
        "injection marker gamma payload", tier=MemoryTier.LONG,
        attention=Attention.ESTABLISHED, scanner_flagged=True,
    )
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_brief(
        SimpleNamespace(query="injection marker gamma", limit=5, format="json")
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    ids = {d["id"] for d in json.loads(captured.out)}
    assert flagged.id not in ids  # not rendered
    assert clean.id in ids  # positive control: matches the query, only the flag hides it
    assert store.get(flagged.id).activation_count == 0
    assert store.get(clean.id).activation_count == 0  # read-only render


def test_remember_command_concurrent_reinforcement_is_one_durable_record(
    monkeypatch, tmp_path,
):
    from daecore.memory import MemoryEventType

    store = _real_memory_store(tmp_path)
    monkeypatch.setattr(memory, "_memory_store", _overlapping_store_provider(store))
    monkeypatch.setattr(memory.data, "emit_json", lambda _value: None)
    args = SimpleNamespace(
        content="Concurrent remembered transfer invariant.",
        tier="short",
        source="operator",
        format="json",
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(lambda _index: memory.cmd_remember(args), range(2)))

    records = store.list_records(include_inactive=True)
    assert codes == [exit_codes.OK, exit_codes.OK]
    assert len(records) == 1
    assert records[0].content == args.content
    events = store.list_events()
    assert sum(event.event_type == MemoryEventType.CREATED for event in events) == 1
    assert sum(event.event_type == MemoryEventType.RECALLED for event in events) == 1


def test_activate_command_concurrent_updates_are_serialized(
    monkeypatch, tmp_path,
):
    from daecore.memory import MemoryEventType, MemoryTier

    store = _real_memory_store(tmp_path)
    record = store.remember("Concurrent activation target.", tier=MemoryTier.SHORT)
    monkeypatch.setattr(memory, "_memory_store", _overlapping_store_provider(store))
    monkeypatch.setattr(memory.data, "emit_json", lambda _value: None)
    args = SimpleNamespace(
        id=record.id, event="used", reason="concurrency test", coactivate=[],
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(lambda _index: memory.cmd_memory_activate(args), range(2)))

    assert codes == [exit_codes.OK, exit_codes.OK]
    assert store.get(record.id).activation_count == 2
    assert sum(
        event.record_id == record.id and event.event_type == MemoryEventType.USED
        for event in store.list_events()
    ) == 2


@_STORE_WRITE_AUTHORITY
def test_clear_flag_command_concurrent_calls_clear_the_flag_once(
    monkeypatch, tmp_path,
):
    """Unlike the other concurrent-apply mutations above, a second overlapping
    clear-flag call is NOT a lost-update risk to guard against -- it is a
    designed outcome: patch_matching_under_lock re-reads under the lock, so
    the loser sees the flag already cleared and reports the same not-flagged
    failure a fresh CLI invocation would."""
    from daecore.memory import MemoryEventType, MemoryTier
    from daecore.memory.coordinates import Attention
    from daecore.memory.schema import MemoryRecord

    store = _real_memory_store(tmp_path)
    record = MemoryRecord(
        id="mem_concurrent_flag",
        content="Concurrent flagged record.",
        tier=MemoryTier.SHORT,
        attention=Attention.ESTABLISHED,
        metadata={"scanner_flagged": True},
    )
    with store._locked():
        existing = store._backend._read_records()
        existing[record.id] = record
        store._backend._write_records(existing)

    monkeypatch.setattr(memory, "_memory_store", _overlapping_store_provider(store))
    monkeypatch.setattr(memory.machine, "emit_success", lambda *_a, **_kw: None)
    monkeypatch.setattr(memory.machine, "emit_error", lambda *_a, **_kw: None)
    args = SimpleNamespace(memory_id=record.id, json=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(lambda _index: memory.cmd_memory_clear_flag(args), range(2)))

    assert sorted(codes) == [exit_codes.OK, exit_codes.FAILED]
    assert "scanner_flagged" not in store.get(record.id).metadata
    assert sum(
        event.record_id == record.id and event.event_type == MemoryEventType.RESTAMPED
        for event in store.list_events()
    ) == 1


def test_decay_command_concurrent_apply_preserves_one_complete_record(
    monkeypatch, tmp_path,
):
    from datetime import UTC, datetime, timedelta

    from daecore.memory import MemoryTier

    store = _real_memory_store(tmp_path)
    created = datetime.now(UTC) - timedelta(days=30)
    record = store.remember(
        "Concurrent decay target.", tier=MemoryTier.SHORT, now=created,
    )
    monkeypatch.setattr(memory, "_memory_store", _overlapping_store_provider(store))
    monkeypatch.setattr(memory.data, "emit_json", lambda _value: None)
    args = SimpleNamespace(apply=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(lambda _index: memory.cmd_memory_decay(args), range(2)))

    after = store.get(record.id)
    assert codes == [exit_codes.OK, exit_codes.OK]
    assert after is not None
    assert 0.0 <= after.strength <= record.strength
    assert len(store.list_records(include_inactive=True)) == 1


@_STORE_WRITE_AUTHORITY
def test_revert_correction_command_concurrent_revert_has_one_winner(
    monkeypatch, tmp_path,
):
    from daecore.memory import MemoryTier
    from daecore.memory.correction import supersede_record

    store = _real_memory_store(tmp_path)
    target = store.remember("Correction target.", tier=MemoryTier.LONG)
    correction = supersede_record(store, target.id, reason="Retire incorrect target.")
    monkeypatch.setattr(memory, "_memory_store", _overlapping_store_provider(store))
    monkeypatch.setattr(memory.data, "emit_json", lambda _value: None)
    monkeypatch.setattr(memory.term, "step", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(memory.term, "fix_hint", lambda *_args, **_kwargs: None)
    args = SimpleNamespace(
        correction_id=correction["correction_id"], reason="concurrent revert",
    )

    # The correction writers commit through the backend directly (no
    # self-escalating facade), and pool threads start with empty
    # contextvars — copy the ambient authority here, in the creating
    # thread, and run each worker under its own copy.
    import contextvars

    contexts = [contextvars.copy_context() for _ in range(2)]

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(
            lambda ctx: ctx.run(memory.cmd_correction_revert, args), contexts,
        ))

    assert sorted(codes) == [exit_codes.OK, exit_codes.FAILED]
    assert store.get(target.id).is_current


def test_synthesize_command_concurrent_apply_creates_one_candidate(
    monkeypatch, tmp_path,
):
    from daecore.memory import MemoryEventType, MemoryTier

    store = _real_memory_store(tmp_path)
    first = store.remember("First synthesis input.", tier=MemoryTier.SHORT)
    second = store.remember("Second synthesis input.", tier=MemoryTier.SHORT)
    for _index in range(2):
        store.activate(
            first.id,
            MemoryEventType.USED,
            coactivated_ids=[second.id],
            operator_attributed=True,
        )
    monkeypatch.setattr(memory, "_memory_store", _overlapping_store_provider(store))
    monkeypatch.setattr(memory.data, "emit_json", lambda _value: None)
    args = SimpleNamespace(threshold=2, apply=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(lambda _index: memory.cmd_memory_synthesize(args), range(2)))

    synthesized = [
        record for record in store.list_records(include_inactive=True)
        if record.origin.value == "derived" and record.origin_subtype == "coactivation"
    ]
    assert codes == [exit_codes.OK, exit_codes.OK]
    assert len(synthesized) == 1


def test_memory_activate_unknown_record_names_create_and_find_prerequisites(
    monkeypatch, tmp_path, capsys,
):
    store = _real_memory_store(tmp_path)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_memory_activate(
        SimpleNamespace(
            id="mem_missing",
            event="used",
            reason=None,
            coactivate=[],
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "memory record not found" in captured.err
    assert "fix: daecore memory search <query>" in captured.err
    assert "daecore remember" in captured.err
    assert "Traceback" not in captured.err


def test_remember_human_confirmation_uses_one_command_shape(monkeypatch, capsys):
    record = SimpleNamespace(
        id="mem_123",
        tier=SimpleNamespace(value="short"),
        strength=0.75,
    )
    store = SimpleNamespace(remember=lambda *_args, **_kwargs: record)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_remember(
        SimpleNamespace(
            content="durable note",
            tier="short",
            source="operator",
            format="markdown",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "Saved memory" in captured.out
    assert "\u2714 remembered mem_123" in captured.out
    assert captured.err == ""


def _inventory_report(*, classification_pending=0, legacy_content_truncated=0):
    return {
        "totals": {"total_records": 3, "current_records": 3, "working_records": 3},
        "by_type": {"trap": 3},
        "by_tier": {"long": 3},
        "by_attention": {"established": 3},
        "by_origin": {"authored": 3},
        "by_governance": {"owned": 3},
        "by_workspace": {"daecore": 3},
        "safety": {
            "flagged": 0,
            "unavailable": 0,
            "classification_pending": classification_pending,
            "legacy_content_truncated": legacy_content_truncated,
        },
        "temporal": {
            "oldest_created_at": "2026-07-01T00:00:00+00:00",
            "newest_created_at": "2026-07-20T00:00:00+00:00",
            "created_last_7d": 1,
        },
        "storage": {"name": "store.enc", "bytes": 4096},
    }


def _dashboard_inventory_report():
    return {
        "totals": {
            "total_records": 5,
            "current_records": 3,
            "working_records": 2,
        },
        # Lifetime fields remain the machine-compatible historical view.
        "by_type": {"trap": 4, "mechanism": 2, "decision": 1},
        "by_tier": {"long": 4, "short": 1},
        "by_attention": {"candidate": 2, "established": 1, "dormant": 2},
        "by_origin": {"authored": 3, "imported": 2},
        "by_governance": {"owned": 3, "mirrored": 2},
        "by_workspace": {"daecore": 4, "(unattributed)": 1},
        "safety": {
            "flagged": 2,
            "unavailable": 1,
            "classification_pending": 2,
            "legacy_content_truncated": 2,
        },
        "temporal": {
            "oldest_created_at": "2026-06-01T00:00:00Z",
            "newest_created_at": "2026-07-20T00:00:00Z",
            "created_last_7d": 4,
        },
        # Human dashboard scope.
        "current": {
            "by_type": {"trap": 2, "mechanism": 1},
            "by_tier": {"long": 2, "short": 1},
            "by_attention": {"candidate": 2, "dormant": 1},
            "by_origin": {"authored": 2, "imported": 1},
            "by_governance": {"owned": 2, "mirrored": 1},
            "by_workspace": {
                "workspace-with-a-long-display-name": 2,
                "(unattributed)": 1,
            },
            "safety": {
                "flagged": 1,
                "unavailable": 0,
                "classification_pending": 0,
                "legacy_content_truncated": 1,
            },
            "temporal": {
                "oldest_created_at": "2026-07-01T00:00:00Z",
                "newest_created_at": "2026-07-20T00:00:00Z",
                "created_last_7d": 2,
            },
        },
        "lifecycle": {
            "current_corrections": 1,
            "retired_by_correction": 1,
            "retired_revisions": 2,
            "current_correction_results": 1,
            "retired_with_successor": 1,
        },
        "annotations": {
            "annotated_records": 1,
            "unannotated_current": 2,
            "by_class": {"grounded": 1},
        },
        "usage": {
            "recalled": 2,
            "successfully_used": 1,
            "validated": 1,
            "conflicted": 0,
            "inert": 1,
            "current": {
                "recalled_records": 2,
                "recall_count_total": 8,
                "successfully_used_records": 1,
                "successful_use_count_total": 1,
                "validated_records": 1,
                "validated_use_count_total": 1,
                "conflicted_records": 0,
                "conflict_count_total": 0,
                "inert_records": 1,
            },
            "retained": {
                "records": 5,
                "recalled_records": 4,
                "recall_count_total": 15,
                "successfully_used_records": 2,
                "successful_use_count_total": 3,
                "validated_records": 1,
                "validated_use_count_total": 2,
                "conflicted_records": 1,
                "conflict_count_total": 1,
            },
        },
        "projection": {
            "projectable_records": 2,
            "indexed_rows": 2,
            "missing_from_index": 0,
            "extra_in_index": 0,
        },
        "retrieval_activity": {
            "available": True,
            "window_days": 30,
            "calls": 12,
            "oldest_ts": "2026-07-01T00:00:00.000Z",
            "newest_ts": "2026-07-28T00:00:00.000Z",
            "complete_disposition_calls": 3,
            "legacy_incomplete_calls": 9,
            "generated_memory": {
                "delivered_rows": 18,
                "computed_only_rows": 4,
                "legacy_unlabeled_rows": 7,
                "distinct_delivered_records": 6,
                "calls_with_delivered_rows": 8,
            },
            "corpus": {"delivered_rows": 31},
            "channel_health": {
                "memory_attempted_calls": 3,
                "memory_degraded_calls": 1,
                "corpus_attempted_calls": 3,
                "corpus_degraded_calls": 0,
            },
        },
        "storage": {"name": "store.enc", "bytes": 4096},
    }


def test_inventory_dashboard_leads_with_current_health_and_labels_history(capsys):
    memory._render_memory_inventory(_dashboard_inventory_report(), stream=sys.stdout)

    out = capsys.readouterr().out

    assert "Memory map" in out
    assert "Memory inventory" not in out
    assert "3 current" in out
    assert "2 working" in out
    assert "2 retired" in out
    assert out.index("HEALTH") < out.index("COMPOSITION · CURRENT")
    assert out.index("COMPOSITION · CURRENT") < out.index("ACTIVITY & HISTORY")
    assert "1 flagged" in out
    assert "2 flagged" not in out
    assert "1 truncated" in out
    assert "2 legacy truncated" not in out
    assert "multi-label; counts may overlap" in out
    assert "8 on current records" in out
    assert "15 across retained history" in out
    assert "2 / 3 current" in out
    assert "4 / 5 retained" in out
    assert "not recall calls" in " ".join(out.split())
    assert "2 retired total" in out
    assert "1 linked to replacements" in out
    assert "1 current record with correction provenance" in out
    assert "RECENT RETRIEVAL" in out
    assert "12 calls" in out
    assert "18 delivered memory rows" in out
    assert "6 distinct records" in out
    assert "3 / 12 calls log all delivered channels" in out
    assert "9 legacy calls may omit federated memory" in out
    assert "1 / 3 memory attempts degraded" in out
    assert "0 / 3 corpus attempts degraded" in out
    assert "Storage" in out
    assert "\n    Store" not in out
    assert "\n  Storage" in out
    assert "\n  Filter records" in out
    assert "daecore memory map --flagged" in out
    assert "daecore memory map --type trap --limit 20" in out


def test_inventory_dashboard_wraps_within_narrow_terminal(monkeypatch):
    monkeypatch.setattr(memory.term, "term_width", lambda *_args, **_kwargs: 50)
    stream = io.StringIO()

    memory._render_memory_inventory(_dashboard_inventory_report(), stream=stream)

    lines = stream.getvalue().splitlines()
    assert max(map(len, lines)) <= 50
    assert "workspace-with-a-long-display-name" in stream.getvalue()
    assert "daecore memory map --type trap --limit 20" in stream.getvalue()


def test_inventory_dashboard_has_plain_ascii_status_and_bars(monkeypatch):
    class _AsciiStream(io.StringIO):
        encoding = "ascii"

    monkeypatch.setattr(memory.term, "term_width", lambda *_args, **_kwargs: 80)
    stream = _AsciiStream()

    memory._render_memory_inventory(_dashboard_inventory_report(), stream=stream)

    out = stream.getvalue()
    assert "✓" not in out
    assert "▲" not in out
    assert "▮" not in out
    assert "+ Projection" in out
    assert "! Safety" in out
    candidate_line = next(line for line in out.splitlines() if "candidate" in line)
    assert "############" in candidate_line


def test_inventory_restamp_row_names_its_repair_command(capsys):
    # Every actionable inventory row names the verb that repairs it; the
    # Safety row already does, so the restamp row must too.
    memory._render_memory_inventory(
        _inventory_report(classification_pending=3), stream=sys.stdout,
    )

    out = capsys.readouterr().out
    assert "3 restamp pending" in out
    assert "daecore memory reclassify" in out


def test_inventory_reports_legacy_truncation_as_unrecoverable_only_when_present(capsys):
    # Legacy truncated bodies are permanent loss, not a work queue, so the row
    # says so — and stays off a store that never had one.
    memory._render_memory_inventory(
        _inventory_report(legacy_content_truncated=2), stream=sys.stdout,
    )
    present = capsys.readouterr().out

    memory._render_memory_inventory(_inventory_report(), stream=sys.stdout)
    absent = capsys.readouterr().out

    assert "Legacy content" in present
    assert "2 truncated" in present
    assert "no recovery source" in present
    assert "Legacy content" not in absent


def test_remember_over_ceiling_is_a_designed_refusal_not_a_crash(monkeypatch, capsys):
    # Oversize content is a declared policy outcome, so it must render as a
    # designed failure with a fix hint — not escape to the global exception
    # boundary, which reserves its frame ("unexpected error" + crash log) for
    # defects.
    from daecore.memory.schema import MAX_MEMORY_CONTENT_BYTES, validate_memory_content

    def _refuse(content, *_args, **_kwargs):
        return validate_memory_content(content)

    store = SimpleNamespace(remember=_refuse)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_remember(
        SimpleNamespace(
            content="x" * (MAX_MEMORY_CONTENT_BYTES + 1),
            tier="short",
            source="operator",
            format="markdown",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "memory content limit" in captured.err
    assert "unexpected error" not in captured.err
    assert "Traceback" not in captured.err


def test_capture_context_missing_index_names_refresh_prerequisite(
    monkeypatch, tmp_path, capsys,
):
    config = SimpleNamespace(index_path=tmp_path / "missing-index.db")
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: False
    )

    code = memory.cmd_memory_capture_context(SimpleNamespace())

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "\u2717 no index" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "ERROR:" not in captured.err


def test_capture_context_schema_mismatch_is_degraded(
    monkeypatch, tmp_path, capsys,
):
    from daecore import storage

    index_path = tmp_path / "index.db"
    index_path.touch()
    config = SimpleNamespace(
        index_path=index_path,
        embedder_model="test/embedder",
        reranker_model="test/reranker",
    )
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: True
    )
    monkeypatch.setattr("daecore.retrieval.indexer._index_is_stale", lambda _config: False)
    monkeypatch.setattr(
        "daecore.eval.memory.load_memory_golden_set", lambda _path: []
    )

    class _SchemaMismatchSearcher:
        def __init__(self, *_args, **_kwargs):
            raise storage.SchemaMismatchError("schema is stale")

    monkeypatch.setattr(
        "daecore.retrieval.searcher.SemanticSearcher", _SchemaMismatchSearcher
    )

    code = memory.cmd_memory_capture_context(
        SimpleNamespace(golden=str(tmp_path / "golden.jsonl"))
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DRIFT
    assert captured.out == ""
    assert "\u25b2 index schema mismatch" in captured.err
    assert "schema is stale" in captured.err
    assert "fix: daecore refresh" in captured.err


def test_capture_context_stale_index_warns_without_forcing_auto_refresh(
    monkeypatch, tmp_path, capsys,
):
    index_path = tmp_path / "index.db"
    index_path.touch()
    config = SimpleNamespace(index_path=index_path)
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: True
    )
    monkeypatch.setattr("daecore.retrieval.indexer._index_is_stale", lambda _config: True)
    monkeypatch.setattr(memory.envconf, "get", lambda _name: False)
    monkeypatch.setattr(
        "daecore.retrieval.indexer.build_index",
        lambda _config: (_ for _ in ()).throw(
            AssertionError("stale warning must not auto-refresh without opt-in")
        ),
    )
    monkeypatch.setattr(
        "daecore.eval.memory.load_memory_golden_set",
        lambda _path: (_ for _ in ()).throw(OSError("golden missing")),
    )

    code = memory.cmd_memory_capture_context(
        SimpleNamespace(golden=str(tmp_path / "missing-golden.jsonl"))
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "index is stale" in captured.err
    assert "captured context metrics may not reflect current sources" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "memory golden set missing or invalid" in captured.err


def test_capture_context_auto_refresh_refuses_resource_escalation_neutrally(
    monkeypatch, tmp_path, capsys,
):
    from daecore.inference.residency import ResidencyEscalationRequired

    index_path = tmp_path / "index.db"
    index_path.touch()
    config = SimpleNamespace(index_path=index_path)
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: True,
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer._index_is_stale", lambda _config: True,
    )
    monkeypatch.setattr(
        memory.envconf, "get", lambda name: name == "DAECORE_AUTO_REFRESH_ON_STALE",
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer.build_index",
        lambda _config: (_ for _ in ()).throw(
            ResidencyEscalationRequired(
                SimpleNamespace(reason="the rebuild requires exclusive maintenance")
            )
        ),
    )

    code = memory.cmd_memory_capture_context(
        SimpleNamespace(golden=str(tmp_path / "golden.jsonl")),
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "refresh requires exclusive maintenance" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "Traceback" not in captured.err


def test_bootstrap_golden_empty_store_names_remember_prerequisite(
    monkeypatch, tmp_path, capsys,
):
    config = SimpleNamespace(repo_root=tmp_path)
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.eval.memory.build_memory_golden_cases",
        lambda *_args, **_kwargs: [],
    )

    code = memory.cmd_memory_bootstrap_golden(
        SimpleNamespace(output=None, target_per_type=2, force=False, format="markdown")
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "\u2717 no generated-memory records" in captured.err
    assert "fix: daecore remember" in captured.err
    assert "ERROR:" not in captured.err


def test_eval_context_cases_name_eval_context_prerequisite(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setattr(
        "daecore.eval.memory.load_memory_golden_set",
        lambda _path: [{"id": "context-only", "query": "why?"}],
    )

    code = memory.cmd_memory_eval(
        SimpleNamespace(
            golden=str(tmp_path / "golden.jsonl"),
            min_recall_at_k=1.0,
            max_forbidden_hit_rate=0.0,
            max_stale_hit_rate=0.0,
            max_overload_hit_rate=None,
            max_candidate_hit_rate=None,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "\u2717 context-composition cases are not supported" in captured.err
    assert "context-only" in captured.err
    assert "fix: daecore memory eval-context" in captured.err
    assert "ERROR:" not in captured.err


@pytest.mark.parametrize(
    "leaf", ["baseline", "eval", "capture-context", "eval-context"]
)
@pytest.mark.parametrize("input_state", ["missing", "invalid"])
def test_memory_golden_input_names_bootstrap_prerequisite(
    monkeypatch, tmp_path, capsys, leaf, input_state,
):
    golden = tmp_path / "golden.jsonl"
    if input_state == "invalid":
        golden.write_text("not-json\n", encoding="utf-8")
    bundle = tmp_path / "bundle.json"
    bundle.write_text("[]", encoding="utf-8")

    if leaf == "baseline":
        handler = memory.cmd_memory_baseline
        args = SimpleNamespace(
            golden=str(golden), output=None, strict=False, min_training_examples=1,
            min_recall_at_k=1.0, max_forbidden_hit_rate=0.0,
            max_stale_hit_rate=0.0, max_overload_hit_rate=None,
            max_candidate_hit_rate=None,
        )
    elif leaf == "eval":
        handler = memory.cmd_memory_eval
        args = SimpleNamespace(
            golden=str(golden), min_recall_at_k=1.0,
            max_forbidden_hit_rate=0.0, max_stale_hit_rate=0.0,
            max_overload_hit_rate=None, max_candidate_hit_rate=None,
        )
    elif leaf == "capture-context":
        index_path = tmp_path / "index.db"
        index_path.touch()
        monkeypatch.setattr(
            memory, "_load_config", lambda _args: SimpleNamespace(index_path=index_path)
        )
        monkeypatch.setattr(
            "daecore.storage.index_generations.index_exists", lambda _path: True
        )
        monkeypatch.setattr(
            "daecore.retrieval.indexer._index_is_stale", lambda _config: False
        )
        handler = memory.cmd_memory_capture_context
        args = SimpleNamespace(golden=str(golden))
    else:
        handler = memory.cmd_memory_eval_context
        args = SimpleNamespace(golden=str(golden), bundle=str(bundle), case_id=None)

    try:
        code = handler(args)
    except (OSError, ValueError):
        code = None

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "memory golden set missing or invalid" in captured.err
    assert "fix: daecore memory bootstrap-golden" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("destination_exists", [False, True])
def test_bootstrap_golden_command_handles_populated_and_existing_output(
    monkeypatch, tmp_path, capsys, destination_exists,
):
    output = tmp_path / "golden.jsonl"
    if destination_exists:
        output.write_text('{"prior": true}\n', encoding="utf-8")
    cases = [{"id": "case-1", "query": "transfer", "expected_ids": ["mem_1"]}]
    monkeypatch.setattr(memory, "_load_config", lambda _args: SimpleNamespace(repo_root=tmp_path))
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.eval.memory.build_memory_golden_cases",
        lambda *_args, **_kwargs: cases,
    )

    def _write(path, payload, *, overwrite):
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.write_text("\n".join(json.dumps(case) for case in payload) + "\n", encoding="utf-8")

    monkeypatch.setattr("daecore.eval.memory.write_memory_golden_set", _write)

    code = memory.cmd_memory_bootstrap_golden(
        SimpleNamespace(
            output=str(output), target_per_type=1, force=False, format="json",
        )
    )

    captured = capsys.readouterr()
    if destination_exists:
        assert code == exit_codes.FAILED
        assert output.read_text(encoding="utf-8") == '{"prior": true}\n'
        assert "--force" in captured.err
    else:
        assert code == exit_codes.OK
        assert json.loads(captured.out)["case_count"] == 1
        assert output.is_file()


def test_bootstrap_golden_command_concurrent_create_has_one_atomic_winner(
    monkeypatch, tmp_path,
):
    output = tmp_path / "golden.jsonl"
    cases = [{"id": "case-1", "query": "transfer", "expected_ids": ["mem_1"]}]
    monkeypatch.setattr(memory, "_load_config", lambda _args: SimpleNamespace(repo_root=tmp_path))
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.eval.memory.build_memory_golden_cases",
        lambda *_args, **_kwargs: cases,
    )
    monkeypatch.setattr(memory.data, "emit_json", lambda _value: None)
    args = SimpleNamespace(
        output=str(output), target_per_type=1, force=False, format="json",
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(lambda _index: memory.cmd_memory_bootstrap_golden(args), range(2)))

    assert sorted(codes) == [exit_codes.OK, exit_codes.FAILED]
    assert [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()] == cases


def test_bootstrap_golden_interrupt_preserves_prior_and_cleans_temp(
    monkeypatch, tmp_path, capsys,
):
    output = tmp_path / "golden.jsonl"
    output.write_text('{"prior": true}\n', encoding="utf-8")
    cases = [{"id": "case-1", "query": "transfer", "expected_ids": ["mem_1"]}]
    monkeypatch.setattr(memory, "_load_config", lambda _args: SimpleNamespace(repo_root=tmp_path))
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.eval.memory.build_memory_golden_cases",
        lambda *_args, **_kwargs: cases,
    )
    real_fdopen = os.fdopen

    def _fdopen(*fd_args, **fd_kwargs):
        return _InterruptedOutputWrite(
            real_fdopen(*fd_args, **fd_kwargs), KeyboardInterrupt()
        )

    monkeypatch.setattr(os, "fdopen", _fdopen)

    code = memory.cmd_memory_bootstrap_golden(
        SimpleNamespace(
            output=str(output), target_per_type=1, force=True, format="json",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert output.read_text(encoding="utf-8") == '{"prior": true}\n'
    assert list(tmp_path.glob(f".{output.name}.*.tmp")) == []
    assert "prior output preserved" in captured.err


@pytest.mark.parametrize("publication_state", ["unknown", "published"])
def test_bootstrap_golden_post_publication_interrupt_requires_inspection(
    monkeypatch, tmp_path, capsys, publication_state,
):
    output = tmp_path / "golden.jsonl"
    cases = [{"id": "case-1", "query": "transfer", "expected_ids": ["mem_1"]}]
    monkeypatch.setattr(memory, "_load_config", lambda _args: SimpleNamespace(repo_root=tmp_path))
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.eval.memory.build_memory_golden_cases",
        lambda *_args, **_kwargs: cases,
    )

    def _interrupt(_path, _text, **_kwargs):
        raise memory.data.AtomicWriteInterrupted(
            target=output,
            phase="publication" if publication_state == "unknown" else "directory_sync",
            publication_state=publication_state,
            cleanup_complete=True,
        )

    monkeypatch.setattr(memory.data, "write_text_atomic", _interrupt)

    code = memory.cmd_memory_bootstrap_golden(
        SimpleNamespace(
            output=str(output), target_per_type=1, force=True, format="json",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert "prior output preserved" not in captured.err
    assert (
        "publication state unknown" in captured.err
        if publication_state == "unknown"
        else "golden set published" in captured.err
    )
    assert f"inspect {output} before retrying" in captured.err


def test_bootstrap_golden_cleanup_permission_error_reports_published_state(
    monkeypatch, tmp_path, capsys,
):
    output = tmp_path / "golden.jsonl"
    cases = [{"id": "case-1", "query": "transfer", "expected_ids": ["mem_1"]}]
    monkeypatch.setattr(memory, "_load_config", lambda _args: SimpleNamespace(repo_root=tmp_path))
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.eval.memory.build_memory_golden_cases",
        lambda *_args, **_kwargs: cases,
    )
    monkeypatch.setattr(
        memory.data,
        "write_text_atomic",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            memory.data.AtomicPublishCleanupError("temp unlink denied")
        ),
    )

    code = memory.cmd_memory_bootstrap_golden(
        SimpleNamespace(
            output=str(output), target_per_type=1, force=False, format="json",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "golden set published but temporary-file cleanup failed" in captured.err
    assert f"inspect {output} before retrying" in captured.err


def test_bootstrap_golden_publication_busy_has_exact_retry(
    monkeypatch, tmp_path, capsys,
):
    output = tmp_path / "golden.jsonl"
    cases = [{"id": "case-1", "query": "transfer", "expected_ids": ["mem_1"]}]
    monkeypatch.setattr(memory, "_load_config", lambda _args: SimpleNamespace(repo_root=tmp_path))
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.eval.memory.build_memory_golden_cases",
        lambda *_args, **_kwargs: cases,
    )
    monkeypatch.setattr(
        memory.data,
        "write_text_atomic",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            memory.data.AtomicPublishBusyError("publisher busy")
        ),
    )

    code = memory.cmd_memory_bootstrap_golden(
        SimpleNamespace(
            output=str(output), target_per_type=1, force=True, format="json",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "golden set publication busy" in captured.err
    assert f"daecore memory bootstrap-golden --output {output} --force" in captured.err
    assert "Traceback" not in captured.err


def test_bootstrap_golden_directory_sync_failure_reports_published_state(
    monkeypatch, tmp_path, capsys,
):
    output = tmp_path / "golden.jsonl"
    cases = [{"id": "case-1", "query": "transfer", "expected_ids": ["mem_1"]}]
    monkeypatch.setattr(memory, "_load_config", lambda _args: SimpleNamespace(repo_root=tmp_path))
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.eval.memory.build_memory_golden_cases",
        lambda *_args, **_kwargs: cases,
    )

    def _publish_then_fail(path, text, **_kwargs):
        Path(path).write_text(text, encoding="utf-8")
        raise memory.data.DirectorySyncError("directory fsync failed")

    monkeypatch.setattr(memory.data, "write_text_atomic", _publish_then_fail)

    code = memory.cmd_memory_bootstrap_golden(
        SimpleNamespace(
            output=str(output), target_per_type=1, force=False, format="json",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert output.is_file()
    assert "golden set published but directory sync failed" in captured.err
    assert f"inspect {output} before retrying" in captured.err


@pytest.mark.parametrize("input_state", ["missing", "invalid"])
def test_eval_context_bundle_names_capture_context_prerequisite(
    tmp_path, capsys, input_state,
):
    golden = tmp_path / "golden.jsonl"
    golden.write_text("", encoding="utf-8")
    bundle = tmp_path / "bundle.json"
    if input_state == "invalid":
        bundle.write_text("not-json", encoding="utf-8")

    try:
        code = memory.cmd_memory_eval_context(
            SimpleNamespace(
                golden=str(golden), bundle=str(bundle), case_id=None,
            )
        )
    except (OSError, ValueError):
        code = None

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "context bundle missing or invalid" in captured.err
    assert "fix: daecore memory capture-context" in captured.err
    assert "Traceback" not in captured.err


def test_eval_context_empty_inputs_emit_parseable_zero_state(tmp_path, capsys):
    golden = tmp_path / "golden.jsonl"
    golden.write_text("", encoding="utf-8")
    bundle = tmp_path / "bundle.json"
    bundle.write_text("[]", encoding="utf-8")

    code = memory.cmd_memory_eval_context(
        SimpleNamespace(golden=str(golden), bundle=str(bundle), case_id=None)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert isinstance(json.loads(captured.out), dict)
    assert captured.err == ""


def test_eval_context_saved_nonempty_inputs_emit_complete_result(tmp_path, capsys):
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps({
            "id": "case-1",
            "query": "transfer rule",
            "expected_corpus_contains": ["canonical transfer rule"],
        }) + "\n",
        encoding="utf-8",
    )
    bundle = tmp_path / "bundle.json"
    bundle.write_text(
        json.dumps({
            "bundles": {
                "case-1": {
                    "query": "transfer rule",
                    "sections": [
                        {
                            "channel": "corpus",
                            "items": [{"text": "canonical transfer rule"}],
                        },
                        {"channel": "generated_memory", "items": []},
                    ],
                }
            }
        }),
        encoding="utf-8",
    )

    code = memory.cmd_memory_eval_context(
        SimpleNamespace(golden=str(golden), bundle=str(bundle), case_id=None)
    )

    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert code == exit_codes.OK
    assert result["case_count"] == 1
    assert result["cases"][0]["expected_corpus_found"] is True
    assert captured.err == ""


def test_memory_synthesize_empty_graph_emits_empty_data(monkeypatch, tmp_path, capsys):
    store = _real_memory_store(tmp_path)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_memory_synthesize(SimpleNamespace(threshold=2, apply=False))

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert json.loads(captured.out) == []
    assert captured.err == ""


@pytest.mark.parametrize(
    "leaf",
    [
        "remember", "search", "budget", "graph", "map", "compact",
        "decay", "synthesize",
    ],
)
@_STORE_WRITE_AUTHORITY
def test_memory_leaf_real_zero_state_is_designed(monkeypatch, tmp_path, capsys, leaf):
    store = _real_memory_store(tmp_path)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)
    handlers = {
        "remember": (
            memory.cmd_remember,
            SimpleNamespace(
                content="first record", tier="short", source="operator",
                format="json",
            ),
        ),
        "search": (
            memory.cmd_memory_search,
            SimpleNamespace(query="missing", tier=None, limit=5, format="json"),
        ),
        "budget": (memory.cmd_memory_budget, SimpleNamespace(format="json")),
        "graph": (memory.cmd_memory_graph, SimpleNamespace(format="json")),
        "map": (
            memory.cmd_memory_map,
            SimpleNamespace(
                json=True, type=None, tier=None, attention=None, workspace=None,
                flagged=False, all=False, limit=50,
            ),
        ),
        "compact": (
            memory.cmd_memory_compact, SimpleNamespace(apply=False, format="json"),
        ),
        "decay": (memory.cmd_memory_decay, SimpleNamespace(apply=False)),
        "synthesize": (
            memory.cmd_memory_synthesize, SimpleNamespace(threshold=2, apply=False),
        ),
    }
    handler, args = handlers[leaf]

    code = handler(args)

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == exit_codes.OK
    assert captured.err == ""
    if leaf == "remember":
        records = store.list_records(include_inactive=True)
        assert len(records) == 1
        assert records[0].content == "first record"
        assert payload["id"] == records[0].id
    elif leaf in {"search", "synthesize"}:
        assert payload == []
    elif leaf == "budget":
        assert payload["total_records"] == 0
        assert payload["working_records"] == 0
        assert payload["total_edges"] == 0
        assert payload["dormancy_candidates"] == []
        assert all(tier["total_count"] == 0 for tier in payload["tiers"].values())
    elif leaf == "graph":
        assert payload == {"edge_count": 0, "edges": [], "clusters": []}
    elif leaf == "map":
        assert payload["ok"] is True
        assert payload["schema_version"] == 1
        assert payload["totals"] == {
            "total_records": 0,
            "current_records": 0,
            "working_records": 0,
        }
        assert payload["by_type"] == {}
        assert payload["safety"] == {
            "flagged": 0,
            "unavailable": 0,
            "classification_pending": 0,
            "legacy_content_truncated": 0,
        }
    elif leaf == "compact":
        assert payload["applied"] is False
        assert payload["budget"]["total_records"] == 0
        assert payload["dormancy_candidates"] == []
        assert payload["synthesis_candidates"] == []
        assert payload["dormant_ids"] == []
    elif leaf == "decay":
        assert payload == {"checked": 0, "decayed": 0, "applied": False}


@pytest.mark.parametrize(
    "leaf",
    [
        "remember", "search", "budget", "graph", "map", "compact",
        "decay", "synthesize",
    ],
)
@_STORE_WRITE_AUTHORITY
def test_memory_leaf_real_populated_store_state_is_designed(
    monkeypatch, tmp_path, capsys, leaf,
):
    from daecore.memory import MemoryTier

    store = _real_memory_store(tmp_path)
    store.remember("Populated transfer memory record.", tier=MemoryTier.SHORT)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)
    handlers = {
        "remember": (
            memory.cmd_remember,
            SimpleNamespace(
                content="Populated transfer memory record.", tier="short",
                source="operator", format="json",
            ),
        ),
        "search": (
            memory.cmd_memory_search,
            SimpleNamespace(query="populated transfer", tier=None, limit=5, format="json"),
        ),
        "budget": (memory.cmd_memory_budget, SimpleNamespace(format="json")),
        "graph": (memory.cmd_memory_graph, SimpleNamespace(format="json")),
        "map": (
            memory.cmd_memory_map,
            SimpleNamespace(
                json=True, type=None, tier=None, attention=None, workspace=None,
                flagged=False, all=False, limit=50,
            ),
        ),
        "compact": (
            memory.cmd_memory_compact, SimpleNamespace(apply=False, format="json"),
        ),
        "decay": (memory.cmd_memory_decay, SimpleNamespace(apply=False)),
        "synthesize": (
            memory.cmd_memory_synthesize, SimpleNamespace(threshold=2, apply=False),
        ),
    }
    handler, args = handlers[leaf]

    code = handler(args)

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == exit_codes.OK
    assert captured.err == ""
    records = store.list_records(include_inactive=True)
    assert len(records) == 1
    if leaf == "remember":
        assert records[0].content == "Populated transfer memory record."
        assert records[0].activation_count == 1
        assert payload["id"] == records[0].id
    elif leaf == "search":
        assert len(payload) == 1
        assert payload[0]["id"] == records[0].id
        assert payload[0]["record"]["content"] == records[0].content
    elif leaf == "budget":
        assert payload["total_records"] == 1
        assert payload["working_records"] == 1
        assert sum(tier["total_count"] for tier in payload["tiers"].values()) == 1
        assert payload["dormancy_candidates"] == []
    elif leaf == "graph":
        assert payload == {"edge_count": 0, "edges": [], "clusters": []}
    elif leaf == "map":
        assert payload["ok"] is True
        assert payload["totals"] == {
            "total_records": 1,
            "current_records": 1,
            "working_records": 1,
        }
        assert sum(payload["by_type"].values()) == 1
        assert payload["by_tier"] == {"short": 1}
        assert payload["by_attention"] == {"candidate": 1}
        assert payload["by_origin"] == {"authored": 1}
        assert payload["by_governance"] == {"owned": 1}
        assert payload["safety"] == {
            "flagged": 0,
            "unavailable": 0,
            "classification_pending": 1,
            "legacy_content_truncated": 0,
        }
    elif leaf == "compact":
        assert payload["applied"] is False
        assert payload["budget"]["total_records"] == 1
        assert payload["dormancy_candidates"] == []
        assert payload["synthesis_candidates"] == []
        assert payload["dormant_ids"] == []
    elif leaf == "decay":
        assert payload["checked"] == 1
        assert payload["applied"] is False
        assert payload["decayed"] in {0, 1}
    elif leaf == "synthesize":
        assert payload == []


def test_memory_activate_existing_record_emits_updated_data(
    monkeypatch, tmp_path, capsys,
):
    from daecore.memory import MemoryTier

    store = _real_memory_store(tmp_path)
    record = store.remember("Activation target.", tier=MemoryTier.SHORT)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_memory_activate(
        SimpleNamespace(
            id=record.id, event="used", reason="used in task", coactivate=[],
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert json.loads(captured.out)["activation_count"] == 1
    assert captured.err == ""


def test_sync_native_external_failure_has_detail_and_exact_retry(
    monkeypatch, capsys,
):
    config = SimpleNamespace(repo_root=Path("repo"))
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.memory.native_import.sync_native_memory_sources",
        lambda *_args, **_kwargs: _sync_report(errors=("codex import failed",)),
    )

    code = memory.cmd_memory_sync_native(
        SimpleNamespace(confirm_detected=True, format="markdown")
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out.count("lifecycle: Native memory sync") == 1
    assert captured.out.count("  Failed —") == 1
    assert "\u2717 native memory sync failed" in captured.err
    assert "codex import failed" in captured.err
    assert "fix: daecore memory sync-native" in captured.err
    assert "ERROR:" not in captured.err


def test_sync_native_command_no_sources_is_zero_state(monkeypatch, capsys):
    config = SimpleNamespace(repo_root=Path("repo"))
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.memory.native_import.sync_native_memory_sources",
        lambda *_args, **_kwargs: SimpleNamespace(
            sources_detected=0,
            sources_selected=0,
            files_seen=0,
            records_imported=0,
            records_updated=0,
            records_withdrawn=0,
            records_pending_removal=0,
            transient_unavailable_sources=0,
            skipped_unchanged=0,
            skipped_tombstoned=0,
            skipped_oversize=0,
            scanner_flagged=0,
            scanner_unavailable=0,
            errors=(),
        ),
    )

    code = memory.cmd_memory_sync_native(
        SimpleNamespace(confirm_detected=False, format="json")
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert json.loads(captured.out)["sources_detected"] == 0
    assert captured.err == ""


@_STORE_WRITE_AUTHORITY
@_STORE_WRITE_AUTHORITY
def test_sync_native_command_concurrent_reruns_are_idempotent(
    monkeypatch, tmp_path,
):
    from daecore.memory import MemoryStore

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    daecore_home = fake_home / ".daecore"
    codex_home = fake_home / ".codex"
    codex_memory = codex_home / "memories"
    codex_memory.mkdir(parents=True)
    (codex_memory / "memory_summary.md").write_text(
        "Use exact decimal arithmetic for transfers.", encoding="utf-8"
    )
    project = tmp_path / "project"
    project.mkdir()
    config = SimpleNamespace(
        repo_root=project,
        memory_root=daecore_home / "memory",
    )
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("DAECORE_HOME", str(daecore_home))
    monkeypatch.setenv("DAECORE_MEMORY_HOME", str(config.memory_root))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default", lambda: None
    )
    monkeypatch.setattr(memory.data, "emit_json", lambda _value: None)

    seed_args = SimpleNamespace(confirm_detected=True, format="json")
    assert memory.cmd_memory_sync_native(seed_args) == exit_codes.OK
    rerun_args = SimpleNamespace(confirm_detected=False, format="json")
    overlap = threading.Barrier(2)

    def _overlapping_config(_args):
        overlap.wait(timeout=5)
        return config

    monkeypatch.setattr(memory, "_load_config", _overlapping_config)

    # Carry the admitted operation scope (a contextvar) into the pool
    # workers — real CLI reruns each admit their own scope at dispatch.
    import contextvars

    contexts = [contextvars.copy_context() for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(
            pool.map(
                lambda ctx: ctx.run(memory.cmd_memory_sync_native, rerun_args),
                contexts,
            )
        )

    records = MemoryStore(config).list_records(include_inactive=True)
    assert codes == [exit_codes.OK, exit_codes.OK]
    assert len(records) == 1
    assert records[0].content.endswith("Use exact decimal arithmetic for transfers.")


@_STORE_WRITE_AUTHORITY
def test_sync_native_command_real_store_lock_contention_is_designed_failure(
    monkeypatch, tmp_path, capsys,
):
    from daecore.memory import MemoryStore

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    daecore_home = fake_home / ".daecore"
    codex_home = fake_home / ".codex"
    codex_memory = codex_home / "memories"
    codex_memory.mkdir(parents=True)
    (codex_memory / "memory_summary.md").write_text(
        "Use exact decimal arithmetic for transfers.", encoding="utf-8"
    )
    project = tmp_path / "project"
    project.mkdir()
    config = SimpleNamespace(
        repo_root=project,
        memory_root=daecore_home / "memory",
        lock_timeout_seconds=0.02,
        lock_retry_interval_seconds=0.001,
    )
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("DAECORE_HOME", str(daecore_home))
    monkeypatch.setenv("DAECORE_MEMORY_HOME", str(config.memory_root))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default", lambda: None
    )
    held_store = MemoryStore(config)

    with held_store._locked():
        code = memory.cmd_memory_sync_native(
            SimpleNamespace(confirm_detected=True, format="markdown")
        )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "MemoryStoreLockTimeout" in captured.err
    assert "fix: daecore memory sync-native" in captured.err
    assert held_store.list_records(include_inactive=True) == []


def test_sync_native_interrupt_states_safe_rerun(monkeypatch, capsys):
    config = SimpleNamespace(repo_root=Path("repo"))
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)

    def _interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "daecore.memory.native_import.sync_native_memory_sources", _interrupt
    )

    try:
        code = memory.cmd_memory_sync_native(
            SimpleNamespace(confirm_detected=True, format="markdown")
        )
    except KeyboardInterrupt:
        code = None

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert captured.out.count("Cancelled") == 1
    assert "safe to re-run" in captured.out
    assert "aborted" not in captured.out + captured.err


@pytest.mark.parametrize(
    ("leaf", "expected_note"),
    [
        ("brief", "brief interrupted before rendering"),
        ("remember", "write outcome is unknown"),
        ("activate", "completed activation may remain"),
        ("clear-flag", "completed flag-clear may remain"),
        ("compact", "completed dormancy changes may remain"),
        ("decay", "completed attention changes may remain"),
        ("revert-correction", "completed revert may remain"),
        ("synthesize", "completed synthesis candidate may remain"),
    ],
)
def test_mutating_memory_handler_interrupt_reports_honest_state(
    monkeypatch, tmp_path, capsys, leaf, expected_note,
):
    handler, args = _configure_mutation_leaf_failure(
        monkeypatch, tmp_path, leaf, KeyboardInterrupt()
    )

    try:
        code = handler(args)
    except KeyboardInterrupt:
        code = None

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert "aborted" in captured.err
    assert expected_note in captured.err
    assert "safe to re-run" not in captured.err


@pytest.mark.parametrize(
    "leaf",
    [
        "brief", "remember", "activate", "clear-flag", "compact", "decay",
        "revert-correction", "synthesize",
    ],
)
def test_mutating_memory_handler_lock_contention_is_designed_failure(
    monkeypatch, tmp_path, capsys, leaf,
):
    from daecore.memory import MemoryStoreLockTimeout

    handler, args = _configure_mutation_leaf_failure(
        monkeypatch, tmp_path, leaf, MemoryStoreLockTimeout("store lock busy")
    )

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "memory store busy" in captured.err
    assert "fix: daecore" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    "leaf",
    [
        "remember", "activate", "clear-flag", "compact", "decay",
        "revert-correction", "synthesize",
    ],
)
def test_mutating_memory_handler_disk_full_reports_partial_write_semantics(
    monkeypatch, tmp_path, capsys, leaf,
):
    handler, args = _configure_mutation_leaf_failure(
        monkeypatch, tmp_path, leaf, OSError("disk full")
    )

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "memory store I/O failed" in captured.err
    assert "write outcome may be partial" in captured.err
    assert "disk full" in captured.err
    assert "fix: daecore" in captured.err
    assert "Traceback" not in captured.err


def test_brief_disk_full_reports_read_only_no_state_change(
    monkeypatch, tmp_path, capsys,
):
    # brief is read-only: an I/O failure must state that no state changed,
    # never the partial-write wording the mutating handlers use.
    handler, args = _configure_mutation_leaf_failure(
        monkeypatch, tmp_path, "brief", OSError("disk full")
    )

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "memory store I/O failed" in captured.err
    assert "brief is read-only — no state changed" in captured.err
    assert "write outcome may be partial" not in captured.err
    assert "fix: daecore brief" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("leaf", "expected_retry"),
    [
        ("compact", "daecore memory compact --format json"),
        ("decay", "daecore memory decay"),
        ("synthesize", "daecore memory synthesize --threshold 7"),
    ],
)
def test_preview_memory_handler_disk_full_reports_read_only_exact_retry(
    monkeypatch, tmp_path, capsys, leaf, expected_retry,
):
    handler, args = _configure_mutation_leaf_failure(
        monkeypatch, tmp_path, leaf, OSError("preview disk full")
    )
    args.apply = False
    if leaf == "synthesize":
        args.threshold = 7

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "memory preview I/O failed" in captured.err
    assert "preview requested no state changes" in captured.err
    assert "write outcome may be partial" not in captured.err
    assert "--apply" not in captured.err
    assert f"fix: {expected_retry}" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("state", ["unknown", "success"])
def test_revert_correction_command_unknown_and_success_states(
    monkeypatch, capsys, state,
):
    from daecore.memory.correction import CorrectionError

    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    if state == "unknown":
        def _revert(*_args, **_kwargs):
            raise CorrectionError("unknown correction corr_1")
    else:
        def _revert(*_args, **_kwargs):
            return {"correction_id": "corr_1", "reverted": True}
    monkeypatch.setattr("daecore.memory.correction.revert_correction", _revert)

    code = memory.cmd_correction_revert(
        SimpleNamespace(correction_id="corr_1", reason=None)
    )

    captured = capsys.readouterr()
    if state == "unknown":
        assert code == exit_codes.FAILED
        assert "unknown correction" in captured.err
        assert captured.out == ""
    else:
        assert code == exit_codes.OK
        assert json.loads(captured.out)["reverted"] is True
        assert "fix: daecore refresh" in captured.err


def test_brief_json_body_remains_plain_pipe_safe_data(monkeypatch, capsys):
    record = SimpleNamespace(
        id="mem_123",
        to_dict=lambda: {"id": "mem_123", "content": "plain body"},
    )
    hit = SimpleNamespace(record=record, score=0.9, reasons=["semantic"])
    store = SimpleNamespace(activate=lambda *_args, **_kwargs: None)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)
    monkeypatch.setattr(
        "daecore.memory.search_memory", lambda *_args, **_kwargs: [hit]
    )

    code = memory.cmd_brief(
        SimpleNamespace(query="plain", limit=5, format="json")
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert json.loads(captured.out)[0]["record"]["content"] == "plain body"
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_memory_search_hit_remains_plain_pipe_safe_data(monkeypatch, capsys):
    record = SimpleNamespace(
        id="mem_123",
        tier=SimpleNamespace(value="short"),
        attention=SimpleNamespace(value="established"),
        content="plain search body",
    )
    hit = SimpleNamespace(record=record, score=0.875, reasons=["semantic"])
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.memory.search_memory", lambda *_args, **_kwargs: [hit]
    )

    code = memory.cmd_memory_search(
        SimpleNamespace(query="plain", tier=None, limit=5, format="markdown")
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "[0.875] mem_123 (short, established)" in captured.out
    assert "plain search body" in captured.out
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_memory_graph_markdown_body_remains_plain_pipe_safe_data(
    monkeypatch, capsys,
):
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.memory.memory_graph_report",
        lambda _store: {
            "edge_count": 1,
            "clusters": [{"size": 2, "record_ids": ["mem_a", "mem_b"]}],
        },
    )

    code = memory.cmd_memory_graph(SimpleNamespace(format="markdown"))

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.out == (
        "# Memory graph\n"
        "- edge_count: 1\n"
        "- cluster size=2 records=mem_a, mem_b\n"
    )
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_memory_eval_json_body_remains_plain_pipe_safe_data(
    monkeypatch, tmp_path, capsys,
):
    lifecycle_result = {
        "schema_version": 2,
        "metrics": {
            "recall_at_k": 1.0,
            "forbidden_hit_rate": 0.0,
            "stale_hit_rate": 0.0,
            "overload_hit_rate": 0.0,
            "candidate_hit_rate": 0.0,
        },
        "gates": {
            "max_forbidden_hit_rate": {"actual": 0.0, "passed": True},
            "max_stale_hit_rate": {"actual": 0.0, "passed": True},
            "max_overload_hit_rate": {"actual": 0.0, "passed": True},
            "max_candidate_hit_rate": {"actual": 0.0, "passed": True},
        },
        "passed": True,
    }
    received_gates = []
    monkeypatch.setattr(
        "daecore.eval.memory.load_memory_golden_set",
        lambda _path: [{"id": "generated", "expected_ids": ["mem_1"]}],
    )

    def _evaluate(*_args, **kwargs):
        received_gates.append(kwargs["gates"])
        return lifecycle_result

    monkeypatch.setattr(
        "daecore.eval.memory.evaluate_memory_cases",
        _evaluate,
    )
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())

    code = memory.cmd_memory_eval(
        SimpleNamespace(
            golden=str(tmp_path / "golden.jsonl"),
            min_recall_at_k=1.0,
            max_forbidden_hit_rate=0.0,
            max_stale_hit_rate=0.0,
            max_overload_hit_rate=None,
            max_candidate_hit_rate=None,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert json.loads(captured.out) == lifecycle_result
    assert received_gates == [{
        "min_recall_at_k": 1.0,
        "max_forbidden_hit_rate": 0.0,
        "max_stale_hit_rate": 0.0,
        "max_overload_hit_rate": None,
        "max_candidate_hit_rate": None,
    }]
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_memory_eval_real_empty_store_and_golden_emit_zero_case_result(
    monkeypatch, tmp_path, capsys,
):
    golden = tmp_path / "golden.jsonl"
    golden.write_text("", encoding="utf-8")
    store = _real_memory_store(tmp_path)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_memory_eval(
        SimpleNamespace(
            golden=str(golden),
            min_recall_at_k=1.0,
            max_forbidden_hit_rate=0.0,
            max_stale_hit_rate=0.0,
            max_overload_hit_rate=None,
            max_candidate_hit_rate=None,
        )
    )

    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert code == exit_codes.OK
    assert result["case_count"] == 0
    assert result["cases"] == []
    assert captured.err == ""


def test_memory_export_training_jsonl_remains_plain_pipe_safe_data(
    monkeypatch, capsys,
):
    monkeypatch.setattr(memory, "_memory_store", lambda _args: object())
    monkeypatch.setattr(
        "daecore.memory.build_training_examples",
        lambda _store: [{"memory_id": "mem_1", "label": "used"}],
    )

    code = memory.cmd_memory_export_training(
        SimpleNamespace(
            dataset=False,
            output=None,
            split_seed=0,
            validation_fraction=0.2,
            holdout_fraction=0.2,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert json.loads(captured.out) == {"label": "used", "memory_id": "mem_1"}
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_memory_export_training_real_empty_store_emits_empty_jsonl(
    monkeypatch, tmp_path, capsys,
):
    store = _real_memory_store(tmp_path)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_memory_export_training(
        SimpleNamespace(
            dataset=False,
            output=None,
            split_seed=0,
            validation_fraction=0.2,
            holdout_fraction=0.2,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.out == ""
    assert captured.err == ""


def test_memory_baseline_real_empty_store_and_golden_emit_complete_payload(
    monkeypatch, tmp_path, capsys,
):
    golden = tmp_path / "golden.jsonl"
    golden.write_text("", encoding="utf-8")
    store = _real_memory_store(tmp_path)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_memory_baseline(
        SimpleNamespace(
            golden=str(golden),
            output=None,
            strict=False,
            min_training_examples=1,
            min_recall_at_k=1.0,
            max_forbidden_hit_rate=0.0,
            max_stale_hit_rate=0.0,
            max_overload_hit_rate=None,
            max_candidate_hit_rate=None,
        )
    )

    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert code == exit_codes.OK
    assert result["golden"]["case_count"] == 0
    assert result["store_snapshot"]["record_count"] == 0
    assert captured.err == ""


def test_memory_baseline_real_populated_memory_only_store_emits_snapshot(
    monkeypatch, tmp_path, capsys,
):
    from daecore.memory import MemoryTier

    golden = tmp_path / "golden.jsonl"
    golden.write_text("", encoding="utf-8")
    store = _real_memory_store(tmp_path)
    record = store.remember("Memory-only baseline record.", tier=MemoryTier.SHORT)
    monkeypatch.setattr(memory, "_memory_store", lambda _args: store)

    code = memory.cmd_memory_baseline(
        SimpleNamespace(
            golden=str(golden),
            output=None,
            strict=False,
            min_training_examples=1,
            min_recall_at_k=1.0,
            max_forbidden_hit_rate=0.0,
            max_stale_hit_rate=0.0,
            max_overload_hit_rate=None,
            max_candidate_hit_rate=None,
        )
    )

    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert code == exit_codes.OK
    assert result["store_snapshot"]["record_count"] == 1
    assert result["store_snapshot"]["attention_counts"] == {
        record.attention.value: 1
    }
    assert not (tmp_path / "index.db").exists()
    assert captured.err == ""


@pytest.mark.parametrize("leaf", ["baseline", "capture-context", "export-training"])
def test_explicit_output_concurrent_same_path_is_one_complete_payload(
    monkeypatch, tmp_path, leaf,
):
    handler, args = _configure_explicit_output_leaf(monkeypatch, tmp_path, leaf)
    destination = tmp_path / f"{leaf}.json"
    args.output = str(destination)
    barrier = threading.Barrier(2)
    real_fsync = os.fsync
    real_replace = os.replace
    replace_sources: list[Path] = []
    replace_lock = threading.Lock()

    def _fsync(fd):
        real_fsync(fd)
        barrier.wait(timeout=5)

    def _replace(source, target):
        if Path(target) == destination:
            with replace_lock:
                replace_sources.append(Path(source))
        real_replace(source, target)

    monkeypatch.setattr(os, "fsync", _fsync)
    monkeypatch.setattr(os, "replace", _replace)
    monkeypatch.setattr(
        memory.data,
        "_cross_process_publish_guard",
        lambda _path: nullcontext(),
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(lambda _index: handler(args), range(2)))

    assert codes == [exit_codes.OK, exit_codes.OK]
    assert len(replace_sources) == 2
    assert replace_sources[0] != replace_sources[1]
    assert _read_explicit_output(destination, leaf)["marker"]
    assert list(tmp_path.glob(f".{destination.name}.*.tmp")) == []


@pytest.mark.parametrize("leaf", ["baseline", "capture-context", "export-training"])
@pytest.mark.parametrize("stage", ["write", "replace"])
def test_explicit_output_failure_preserves_prior_destination(
    monkeypatch, tmp_path, capsys, leaf, stage,
):
    handler, args = _configure_explicit_output_leaf(monkeypatch, tmp_path, leaf)
    destination = tmp_path / f"{leaf}.json"
    destination.write_text('{"prior": true}\n', encoding="utf-8")
    args.output = str(destination)

    if stage == "write":
        real_fdopen = os.fdopen

        def _fdopen(*fd_args, **fd_kwargs):
            return _InterruptedOutputWrite(
                real_fdopen(*fd_args, **fd_kwargs), OSError("disk full")
            )

        monkeypatch.setattr(os, "fdopen", _fdopen)
    else:
        monkeypatch.setattr(
            os, "replace", lambda *_args: (_ for _ in ()).throw(OSError("replace denied"))
        )

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert destination.read_text(encoding="utf-8") == '{"prior": true}\n'
    assert list(tmp_path.glob(f".{destination.name}.*.tmp")) == []
    assert "output could not be written" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("leaf", ["baseline", "capture-context", "export-training"])
def test_explicit_output_interrupt_preserves_prior_and_cleans_temp(
    monkeypatch, tmp_path, capsys, leaf,
):
    handler, args = _configure_explicit_output_leaf(monkeypatch, tmp_path, leaf)
    destination = tmp_path / f"{leaf}.json"
    destination.write_text('{"prior": true}\n', encoding="utf-8")
    args.output = str(destination)
    real_fdopen = os.fdopen

    def _fdopen(*fd_args, **fd_kwargs):
        return _InterruptedOutputWrite(
            real_fdopen(*fd_args, **fd_kwargs), KeyboardInterrupt()
        )

    monkeypatch.setattr(os, "fdopen", _fdopen)

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert destination.read_text(encoding="utf-8") == '{"prior": true}\n'
    assert list(tmp_path.glob(f".{destination.name}.*.tmp")) == []
    assert "aborted" in captured.err
    assert "prior output preserved" in captured.err


@pytest.mark.parametrize("leaf", ["baseline", "capture-context", "export-training"])
@pytest.mark.parametrize("publication_state", ["unknown", "published"])
def test_explicit_output_post_publication_interrupt_requires_inspection(
    monkeypatch, tmp_path, capsys, leaf, publication_state,
):
    handler, args = _configure_explicit_output_leaf(monkeypatch, tmp_path, leaf)
    destination = tmp_path / f"{leaf}.json"
    args.output = str(destination)

    def _interrupt(_path, _text, **_kwargs):
        raise memory.data.AtomicWriteInterrupted(
            target=destination,
            phase="publication" if publication_state == "unknown" else "directory_sync",
            publication_state=publication_state,
            cleanup_complete=True,
        )

    monkeypatch.setattr(memory.data, "write_text_atomic", _interrupt)

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert "prior output preserved" not in captured.err
    assert (
        "publication state unknown" in captured.err
        if publication_state == "unknown"
        else "output published" in captured.err
    )
    assert f"inspect {destination} before retrying" in captured.err


@pytest.mark.parametrize("leaf", ["baseline", "capture-context", "export-training"])
def test_explicit_output_cleanup_permission_error_reports_published_state(
    monkeypatch, tmp_path, capsys, leaf,
):
    handler, args = _configure_explicit_output_leaf(monkeypatch, tmp_path, leaf)
    destination = tmp_path / f"{leaf}.json"
    args.output = str(destination)
    monkeypatch.setattr(
        memory.data,
        "write_text_atomic",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            memory.data.AtomicPublishCleanupError("temp unlink denied")
        ),
    )

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "output published but temporary-file cleanup failed" in captured.err
    assert f"inspect {destination} before retrying" in captured.err
    assert "prior output preserved" not in captured.err


@pytest.mark.parametrize("leaf", ["baseline", "capture-context", "export-training"])
def test_explicit_output_publication_busy_has_caller_specific_retry(
    monkeypatch, tmp_path, capsys, leaf,
):
    handler, args = _configure_explicit_output_leaf(monkeypatch, tmp_path, leaf)
    destination = tmp_path / f"{leaf}.json"
    args.output = str(destination)
    monkeypatch.setattr(
        memory.data,
        "write_text_atomic",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            memory.data.AtomicPublishBusyError("publisher busy")
        ),
    )

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "output publication busy" in captured.err
    assert f"daecore memory {leaf} --help" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("leaf", ["baseline", "capture-context", "export-training"])
def test_explicit_output_directory_sync_failure_reports_published_state(
    monkeypatch, tmp_path, capsys, leaf,
):
    handler, args = _configure_explicit_output_leaf(monkeypatch, tmp_path, leaf)
    destination = tmp_path / f"{leaf}.json"
    args.output = str(destination)

    def _publish_then_fail(path, text, **_kwargs):
        Path(path).write_text(text, encoding="utf-8")
        raise memory.data.DirectorySyncError("directory fsync failed")

    monkeypatch.setattr(memory.data, "write_text_atomic", _publish_then_fail)

    code = handler(args)

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert destination.is_file()
    assert "output published but directory sync failed" in captured.err
    assert f"inspect {destination} before retrying" in captured.err


def test_maintain_fail_on_error_is_operation_failure_not_usage(
    monkeypatch, capsys,
):
    report = {"issues": [{"severity": "error", "message": "store unreadable"}]}
    monkeypatch.setattr(memory, "_load_config", lambda _args: object())
    monkeypatch.setattr(
        "daecore.agentic.maintenance_report", lambda *_args, **_kwargs: report
    )
    monkeypatch.setattr(
        "daecore.agentic.render_maintenance_markdown",
        lambda _report: "# Maintenance\n- store unreadable",
    )

    code = memory.cmd_maintain(
        SimpleNamespace(
            query_limit=20,
            candidate_stale_days=30,
            candidate_min_keep_confidence=0.5,
            candidate_hygiene_limit=100,
            apply_safe=False,
            candidate_limit=50,
            format="markdown",
            fail_on_error=True,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == "# Maintenance\n- store unreadable\n"
    assert captured.err == ""


@pytest.mark.parametrize("apply_safe", [False, True])
def test_maintain_command_emits_complete_report_and_optional_safe_artifacts(
    monkeypatch, capsys, apply_safe, registered_maintenance_workspace,
):
    from contextlib import nullcontext

    report = {"issues": [], "candidates": [], "_private": "excluded"}
    monkeypatch.setattr(
        memory, "_load_config", lambda _args: SimpleNamespace(repo_root=Path("repo"))
    )
    monkeypatch.setattr(
        "daecore.agentic.maintenance_report", lambda *_args, **_kwargs: report
    )
    monkeypatch.setattr(
        "daecore.agentic.write_safe_artifacts",
        lambda *_args, **_kwargs: {"written": ["derived.json"]},
    )
    monkeypatch.setattr(
        "daecore.daemon.filelock.acquire_held_lock",
        lambda _path: nullcontext(),
    )

    code = memory.cmd_maintain(
        SimpleNamespace(
            query_limit=20,
            candidate_stale_days=30,
            candidate_min_keep_confidence=0.5,
            candidate_hygiene_limit=100,
            apply_safe=apply_safe,
            candidate_limit=50,
            format="json",
            fail_on_error=False,
        )
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == exit_codes.OK
    assert "_private" not in payload
    assert ("safe_artifacts" in payload) is apply_safe
    assert captured.err == ""


def test_maintain_apply_safe_lock_contention_is_designed_failure(
    monkeypatch, capsys, registered_maintenance_workspace,
):
    monkeypatch.setattr(
        memory, "_load_config", lambda _args: SimpleNamespace(repo_root=Path("repo"))
    )
    monkeypatch.setattr(
        "daecore.agentic.maintenance_report",
        lambda *_args, **_kwargs: {"issues": []},
    )
    monkeypatch.setattr("daecore.daemon.filelock.acquire_held_lock", lambda _path: None)

    code = memory.cmd_maintain(
        SimpleNamespace(
            query_limit=20,
            candidate_stale_days=30,
            candidate_min_keep_confidence=0.5,
            candidate_hygiene_limit=100,
            apply_safe=True,
            candidate_limit=50,
            format="json",
            fail_on_error=False,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "maintenance artifact writer busy" in captured.err
    assert "fix: daecore memory maintain --apply-safe" in captured.err


def test_maintain_apply_safe_interrupt_reports_uncertain_artifact_state(
    monkeypatch, capsys, registered_maintenance_workspace,
):
    from contextlib import nullcontext

    monkeypatch.setattr(
        memory, "_load_config", lambda _args: SimpleNamespace(repo_root=Path("repo"))
    )
    monkeypatch.setattr(
        "daecore.agentic.maintenance_report",
        lambda *_args, **_kwargs: {"issues": []},
    )
    monkeypatch.setattr(
        "daecore.agentic.write_safe_artifacts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    monkeypatch.setattr(
        "daecore.daemon.filelock.acquire_held_lock",
        lambda _path: nullcontext(),
    )

    code = memory.cmd_maintain(
        SimpleNamespace(
            query_limit=20,
            candidate_stale_days=30,
            candidate_min_keep_confidence=0.5,
            candidate_hygiene_limit=100,
            apply_safe=True,
            candidate_limit=50,
            format="json",
            fail_on_error=False,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert "derived artifact outcome is unknown" in captured.err


def test_maintain_apply_safe_disk_full_reports_partial_artifact_state(
    monkeypatch, capsys, registered_maintenance_workspace,
):
    from contextlib import nullcontext

    monkeypatch.setattr(
        memory, "_load_config", lambda _args: SimpleNamespace(repo_root=Path("repo"))
    )
    monkeypatch.setattr(
        "daecore.agentic.maintenance_report",
        lambda *_args, **_kwargs: {"issues": []},
    )
    monkeypatch.setattr(
        "daecore.agentic.write_safe_artifacts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    monkeypatch.setattr(
        "daecore.daemon.filelock.acquire_held_lock",
        lambda _path: nullcontext(),
    )

    code = memory.cmd_maintain(
        SimpleNamespace(
            query_limit=20,
            candidate_stale_days=30,
            candidate_min_keep_confidence=0.5,
            candidate_hygiene_limit=100,
            apply_safe=True,
            candidate_limit=50,
            format="json",
            fail_on_error=False,
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "maintenance artifact write failed" in captured.err
    assert "artifact outcome may be partial" in captured.err
    assert "disk full" in captured.err
    assert "fix: daecore memory maintain --apply-safe" in captured.err
    assert "safe to re-run" not in captured.err


def test_maintain_apply_safe_concurrent_commands_do_not_overlap(
    monkeypatch, tmp_path, registered_maintenance_workspace,
):
    config = SimpleNamespace(repo_root=tmp_path)
    started = threading.Event()
    release = threading.Event()
    active = 0
    max_active = 0
    active_guard = threading.Lock()
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.agentic.maintenance_report",
        lambda *_args, **_kwargs: {"issues": []},
    )
    monkeypatch.setattr(memory.data, "emit_json", lambda _value: None)

    def _write(*_args, **_kwargs):
        nonlocal active, max_active
        with active_guard:
            active += 1
            max_active = max(max_active, active)
        started.set()
        release.wait(timeout=5)
        with active_guard:
            active -= 1
        return {"written": []}

    monkeypatch.setattr("daecore.agentic.write_safe_artifacts", _write)
    args = SimpleNamespace(
        query_limit=20,
        candidate_stale_days=30,
        candidate_min_keep_confidence=0.5,
        candidate_hygiene_limit=100,
        apply_safe=True,
        candidate_limit=50,
        format="json",
        fail_on_error=False,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(memory.cmd_maintain, args)
        assert started.wait(timeout=5)
        second = pool.submit(memory.cmd_maintain, args)
        second_code = second.result(timeout=5)
        release.set()
        first_code = first.result(timeout=5)

    assert sorted([first_code, second_code]) == [exit_codes.OK, exit_codes.FAILED]
    assert max_active == 1


def test_reclassify_interrupt_names_backup_and_safe_rerun(
    monkeypatch, tmp_path, capsys,
):
    config = SimpleNamespace(index_path=tmp_path / "missing-index.db")
    record = SimpleNamespace(content_type="observation")
    store = SimpleNamespace(
        memory_dir=tmp_path / "memory",
        list_records=lambda include_inactive: [record],
    )
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(memory, "_memory_store", lambda _args, _config=None: store)
    monkeypatch.setattr(memory, "_corpus_reclassify_scope", lambda *_args, **_kwargs: ([], 0))
    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: False
    )
    monkeypatch.setattr(
        "daecore.memory.facet_restamp.needs_facet_restamp",
        lambda _record: False,
    )
    monkeypatch.setattr(
        "daecore.memory.facet_restamp.backup_store",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda: SimpleNamespace(version="test"),
    )
    monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)

    class _Progress:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return SimpleNamespace(update=lambda _done: None)

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr("daecore.term.Progress", _Progress)

    def _interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "daecore.memory.facet_restamp.restamp_records", _interrupt
    )

    try:
        code = memory.cmd_reclassify(
            SimpleNamespace(all_workspaces=True, dry_run=False)
        )
    except KeyboardInterrupt:
        code = None

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert captured.out.count("Cancelled") == 1
    assert "backup" in captured.out
    assert "safe to re-run" in captured.out
    assert "aborted" not in captured.out + captured.err


@pytest.mark.parametrize(
    ("stage", "expected_note"),
    [
        ("classifier", "no backup created and no records changed"),
        ("backup", "no reclassification started; inspect partial backup"),
    ],
)
def test_reclassify_early_interrupt_reports_stage_accurate_state(
    monkeypatch, tmp_path, capsys, stage, expected_note,
):
    config = SimpleNamespace(index_path=tmp_path / "missing-index.db")
    record = SimpleNamespace(content_type="observation")
    store = SimpleNamespace(
        memory_dir=tmp_path / "memory",
        list_records=lambda include_inactive: [record],
    )
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(memory, "_memory_store", lambda _args, _config=None: store)
    monkeypatch.setattr(
        memory, "_corpus_reclassify_scope", lambda *_args, **_kwargs: ([], 0)
    )
    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: False
    )
    monkeypatch.setattr(
        "daecore.memory.facet_restamp.needs_facet_restamp",
        lambda _record: False,
    )
    monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)

    def _interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    if stage == "classifier":
        monkeypatch.setattr(
            "daecore.inference.comprehension_classifier.load_default", _interrupt
        )
    else:
        monkeypatch.setattr(
            "daecore.inference.comprehension_classifier.load_default",
            lambda: SimpleNamespace(version="test"),
        )
        monkeypatch.setattr(
            "daecore.memory.facet_restamp.backup_store", _interrupt
        )

    try:
        code = memory.cmd_reclassify(
            SimpleNamespace(all_workspaces=True, dry_run=False)
        )
    except KeyboardInterrupt:
        code = None

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert captured.out.count("Cancelled") == 1
    assert expected_note in captured.out
    assert "aborted" not in captured.out + captured.err


def test_reclassify_missing_classifier_names_runtime_warm_prerequisite(
    monkeypatch, tmp_path, capsys,
):
    config = SimpleNamespace(index_path=tmp_path / "missing-index.db")
    record = SimpleNamespace(content_type="observation")
    store = SimpleNamespace(
        memory_dir=tmp_path / "memory",
        list_records=lambda include_inactive: [record],
    )
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(memory, "_memory_store", lambda _args, _config=None: store)
    monkeypatch.setattr(
        memory, "_corpus_reclassify_scope", lambda *_args, **_kwargs: ([], 0)
    )
    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: False
    )
    monkeypatch.setattr(
        "daecore.memory.facet_restamp.needs_facet_restamp",
        lambda _record: False,
    )
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default", lambda: None
    )

    code = memory.cmd_reclassify(
        SimpleNamespace(all_workspaces=True, dry_run=False)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "\u2717 load classifier" in captured.out
    assert "fix: daecore runtime warm" in captured.out
    assert "Traceback" not in captured.out


def _reclassify_real_state(
    monkeypatch, tmp_path, *, populated, workspace_id=None,
):
    from daecore.memory import MemoryTier

    config = SimpleNamespace(
        repo_root=tmp_path,
        memory_root=tmp_path / "memory",
        index_path=tmp_path / "missing-index.db",
    )
    store = _real_memory_store(tmp_path)
    if populated:
        remember_kwargs = {}
        if workspace_id is not None:
            remember_kwargs["workspace_id"] = workspace_id
        store.remember(
            "Reclassify concurrency record.",
            tier=MemoryTier.SHORT,
            **remember_kwargs,
        )
    else:
        # Reclassification operates on an installed store. Materialize the
        # empty encrypted schema before the command enters its offline fence;
        # provisioning itself is a separate install concern.
        assert store.list_records(include_inactive=True) == []
    monkeypatch.setattr(memory, "_load_config", lambda _args: config)
    monkeypatch.setattr(memory, "_memory_store", lambda _args, _config=None: store)
    monkeypatch.setattr(
        "daecore.storage.index_generations.index_exists", lambda _path: False
    )
    return config, store


def test_reclassify_command_real_empty_state_exits_zero(
    monkeypatch, tmp_path, capsys,
):
    from daecore.inference.comprehension_classifier import CLASSIFIER_BUNDLE
    from daecore.memory.facet_restamp import read_store_meta

    _config, store = _reclassify_real_state(monkeypatch, tmp_path, populated=False)

    code = memory.cmd_reclassify(
        SimpleNamespace(all_workspaces=True, dry_run=False)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK, (captured.out, captured.err)
    assert "nothing to reclassify" in captured.out
    assert store.list_records(include_inactive=True) == []
    assert read_store_meta(store).get("classifier_version") == (
        CLASSIFIER_BUNDLE.classifier_version
    )


def test_classifier_anchor_always_writes_the_package_version(
    monkeypatch,
    tmp_path,
):
    """The anchor speaks the reconcile registry's package vocabulary.

    `plan_reconciliations` fires the classifier rule whenever the stored
    anchor differs from `CLASSIFIER_BUNDLE.classifier_version` — anchoring the
    loaded artifact's derived `<dir>@<sha8>` tag could never satisfy it, so a
    populated store re-planned `reclassify --all` on every `daecore update`
    forever (minting a fresh store backup each time). Per-record artifact
    provenance still rides on each re-stamped record's own
    `classifier_version` field.
    """
    from daecore.inference.comprehension_classifier import CLASSIFIER_BUNDLE

    config, store = _reclassify_real_state(
        monkeypatch,
        tmp_path,
        populated=False,
    )
    anchored = {}
    monkeypatch.setattr(
        "daecore.memory.facet_restamp.write_store_meta",
        lambda _store, key, value: anchored.update({key: value}),
    )

    memory._anchor_classifier_version(config, store)

    assert anchored["classifier_version"] == CLASSIFIER_BUNDLE.classifier_version

    from daecore.cli.drift_planner import (
        RECONCILE_RULES,
        plan_reconciliations,
    )
    required = plan_reconciliations(
        {"classifier_version": anchored["classifier_version"]},
        {"classifier_version": CLASSIFIER_BUNDLE.classifier_version},
        rules=tuple(r for r in RECONCILE_RULES if r.name == "classifier"),
    )
    assert required == [], "an anchored store must read as converged"


@pytest.mark.parametrize(
    ("all_workspaces", "workspace_id", "expected_retry"),
    [
        (False, "ws-test", "daecore memory reclassify"),
        (True, None, "daecore memory reclassify --all"),
    ],
    ids=["scoped", "all-workspaces"],
)
def test_reclassify_backup_disk_full_prevents_reclassification_and_preserves_scope(
    monkeypatch, tmp_path, capsys, all_workspaces, workspace_id, expected_retry,
):
    _config, store = _reclassify_real_state(
        monkeypatch,
        tmp_path,
        populated=True,
        workspace_id=workspace_id,
    )
    before = store.list_records(include_inactive=True)[0].to_dict()
    if not all_workspaces:
        from daecore.workspace.registry import WorkspaceEntry, register_workspace

        register_workspace(WorkspaceEntry(
            workspace_id=workspace_id,
            display_name="test workspace",
            root_path=str(Path.cwd()),
        ))
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda: SimpleNamespace(version="test"),
    )
    monkeypatch.setattr("daecore.paths.home", lambda: tmp_path / "home")
    monkeypatch.setattr(
        "daecore.memory.facet_restamp.backup_store",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )

    code = memory.cmd_reclassify(
        SimpleNamespace(all_workspaces=all_workspaces, dry_run=False)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert store.list_records(include_inactive=True)[0].to_dict() == before
    assert "backup creation failed" in captured.err
    assert "no reclassification started" in captured.err
    assert "inspect partial backup" in captured.err
    assert f"fix: {expected_retry}" in captured.err
    if not all_workspaces:
        assert "--all" not in captured.err
    assert "reclassified" not in captured.out


@pytest.mark.parametrize("populated", [False, True], ids=["empty", "populated"])
def test_reclassify_anchor_oserror_reports_completed_data_split_and_backup_state(
    monkeypatch, tmp_path, capsys, populated,
):
    _config, _store = _reclassify_real_state(
        monkeypatch, tmp_path, populated=populated,
    )
    if populated:
        monkeypatch.setattr(
            "daecore.inference.comprehension_classifier.load_default",
            lambda: SimpleNamespace(version="test"),
        )
        monkeypatch.setattr(
            "daecore.memory.facet_restamp.restamp_records",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path / "home")
    monkeypatch.setattr(
        memory,
        "_anchor_classifier_version",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("anchor disk full")),
    )

    code = memory.cmd_reclassify(
        SimpleNamespace(all_workspaces=True, dry_run=False)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "data reclassification completed" in captured.err
    assert "classifier anchor update failed" in captured.err
    assert "classifier anchors may be split" in captured.err
    if populated:
        assert "backup retained at" in captured.err
    else:
        assert "backup skipped because no memory records were in scope" in captured.err
    assert "fix: daecore memory reclassify --all" in captured.err
    assert "nothing to reclassify" not in captured.out
    assert "reclassified" not in captured.out
    assert "Traceback" not in captured.err


def test_reclassify_empty_state_anchor_interrupt_has_no_success_summary(
    monkeypatch, tmp_path, capsys,
):
    _config, _store = _reclassify_real_state(monkeypatch, tmp_path, populated=False)
    monkeypatch.setattr(
        "daecore.memory.facet_restamp.write_store_meta",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    code = memory.cmd_reclassify(
        SimpleNamespace(all_workspaces=True, dry_run=False)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.INTERRUPTED
    assert "nothing to reclassify" not in captured.out
    assert "empty-state classifier anchor update interrupted" in captured.out
    assert "classifier anchors may be split" in captured.out
    assert "safe to re-run" in captured.out
    assert captured.err == ""


def test_reclassify_command_held_operation_lock_is_designed_busy(
    monkeypatch, tmp_path, capsys,
):
    from daecore.daemon.filelock import acquire_held_lock

    _config, store = _reclassify_real_state(monkeypatch, tmp_path, populated=True)
    lock = acquire_held_lock(store.memory_dir / "reclassify.lock")
    assert lock is not None
    with lock:
        code = memory.cmd_reclassify(
            SimpleNamespace(all_workspaces=True, dry_run=True)
        )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "memory reclassification busy" in captured.err
    assert "fix: daecore memory reclassify --all" in captured.err


def test_reclassify_command_concurrent_invocations_have_one_busy_response(
    monkeypatch, tmp_path,
):
    from daecore.memory.facet_restamp import backup_store as real_backup

    _config, store = _reclassify_real_state(monkeypatch, tmp_path, populated=True)
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda: SimpleNamespace(version="test"),
    )
    monkeypatch.setattr("daecore.paths.home", lambda: tmp_path / "home")
    monkeypatch.setattr(
        "daecore.memory.facet_restamp.backup_store", real_backup
    )

    def _restamp(*_args, **_kwargs):
        started.set()
        release.wait(timeout=5)
        return 0

    monkeypatch.setattr(
        "daecore.memory.facet_restamp.restamp_records", _restamp
    )
    monkeypatch.setattr(memory, "_anchor_classifier_version", lambda *_args: None)
    args = SimpleNamespace(all_workspaces=True, dry_run=False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(memory.cmd_reclassify, args)
        assert started.wait(timeout=5)
        second = pool.submit(memory.cmd_reclassify, args)
        try:
            for _attempt in range(50):
                if second.done():
                    break
                threading.Event().wait(0.01)
            assert second.done()
            second_code = second.result(timeout=0.1)
        finally:
            release.set()
        first_code = first.result(timeout=5)

    assert sorted([first_code, second_code]) == [exit_codes.OK, exit_codes.FAILED]
    assert len(store.list_records(include_inactive=True)) == 1


@pytest.mark.parametrize(
    ("argv", "handler_name"),
    [
        (["daecore", "brief", "query"], "cmd_brief"),
        (["daecore", "remember", "note"], "cmd_remember"),
        (["daecore", "memory", "activate", "mem_1"], "cmd_memory_activate"),
        (["daecore", "memory", "compact", "--apply"], "cmd_memory_compact"),
        (["daecore", "memory", "decay", "--apply"], "cmd_memory_decay"),
        (["daecore", "memory", "synthesize", "--apply"], "cmd_memory_synthesize"),
        (
            ["daecore", "memory", "revert-correction", "corr_1"],
            "cmd_correction_revert",
        ),
    ],
)
def test_mutating_memory_leaf_interrupts_render_abort(
    monkeypatch, capsys, argv, handler_name,
):
    def _interrupt(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, handler_name, _interrupt)
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    captured = capsys.readouterr()
    assert exc.value.code == exit_codes.INTERRUPTED
    assert "aborted" in captured.err
    assert "Traceback" not in captured.err


def test_memory_commands_have_no_direct_output_calls():
    pkg_dir = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "daecore"
        / "cli"
        / "memory_commands"
    )
    offenders: list[str] = []
    for path in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                offenders.append(f"{path.name}:{node.lineno}:print")
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "write":
                owner = node.func.value
                if (
                    isinstance(owner, ast.Attribute)
                    and isinstance(owner.value, ast.Name)
                    and owner.value.id == "sys"
                    and owner.attr in {"stdout", "stderr"}
                ):
                    offenders.append(f"{path.name}:{node.lineno}:sys.{owner.attr}.write")
    assert not offenders, "direct output calls require classification:\n" + "\n".join(
        offenders
    )
