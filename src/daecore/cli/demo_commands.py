"""`daecore demo` command — substantive 7-subsystem moat demonstration.

Pre-loads 30 records (3 per content_type) into a sandboxed
``DAECORE_HOME`` and exercises 7 subsystems in order: remember, recall,
supersede, annotate, forget, audit_dump, doctor. Prints a per-step ASCII
table (step name | records affected | latency_ms | sample IDs) and tears
the sandbox down on exit unless ``--keep`` is set.

Never touches the operator's real ``~/.daecore``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

from daecore import term
from daecore.demo.scripted_flow import (
    DEMO_SUBSYSTEM_META_KEY,
    build_demo_plan,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_home(args) -> Path:
    """Return the sandbox path. Uses ``--ts`` if provided, else millis-since-epoch.

    The path is deterministic when ``--ts`` is set so tests can predict it.
    """
    ts = getattr(args, 'ts', None)
    if ts is None or ts == '':
        ts = str(int(time.time() * 1000))
    return Path(tempfile.gettempdir()) / f"daecore-demo-{ts}"


def _build_store(home: Path):
    """Construct a ``MemoryStore`` rooted at the sandbox ``home``.

    Uses the ``memory_root=<home>/memory`` shape so JsonlBackend lays out
    records.jsonl / events.jsonl / edges.jsonl directly under
    ``<home>/memory`` — predictable for both manual inspection and tests.
    """
    from daecore.memory import MemoryStore

    memory_root = home / 'memory'
    memory_root.mkdir(parents=True, exist_ok=True)
    config = types.SimpleNamespace(memory_root=memory_root, repo_root=home)
    return MemoryStore(config)


def _mark_subsystem(store, subsystem: str, *, record_id: str | None = None, payload: dict[str, Any] | None = None) -> None:
    """Append a synthetic USED event tagged with ``demo_subsystem=<name>``.

    Gives every one of the seven subsystems a visible row in events.jsonl,
    even the two (audit_dump, doctor) that don't naturally emit one.
    """
    from daecore.memory.schema import MemoryEvent, MemoryEventType

    metadata: dict[str, Any] = {DEMO_SUBSYSTEM_META_KEY: subsystem}
    if payload:
        metadata.update(payload)
    store.append_event(
        MemoryEvent(
            record_id=record_id or 'demo-marker',
            event_type=MemoryEventType.USED,
            reason=f"demo_step:{subsystem}",
            metadata=metadata,
        )
    )


def _render_table(rows: list[dict[str, Any]]) -> str:
    """ASCII table with columns: step | records | latency_ms | sample_ids."""
    headers = ('step', 'records', 'latency_ms', 'sample_ids')
    widths = {h: len(h) for h in headers}
    for row in rows:
        for h in headers:
            widths[h] = max(widths[h], len(str(row.get(h, ''))))
    sep = '+' + '+'.join('-' * (widths[h] + 2) for h in headers) + '+'
    out = [sep]
    out.append(
        '| ' + ' | '.join(h.ljust(widths[h]) for h in headers) + ' |'
    )
    out.append(sep)
    for row in rows:
        out.append(
            '| ' + ' | '.join(str(row.get(h, '')).ljust(widths[h]) for h in headers) + ' |'
        )
    out.append(sep)
    return '\n'.join(out)


# ---------------------------------------------------------------------------
# Per-subsystem steps
# ---------------------------------------------------------------------------


def _step_remember(store, plan) -> tuple[int, list[str]]:
    """Load the 30 seed records, then write 3 fresh records with provenance."""
    from daecore.memory.schema import MemoryTier

    seed_ids: list[str] = []
    for seed in plan.seed_records:
        rec = store.remember(
            seed['content'],
            source=seed.get('source', 'demo-seed'),
            content_type=seed['content_type'],
            scope='demo',
            confidence=0.72,
            metadata={'demo_seed_id': seed['id']},
            tier=MemoryTier.SHORT,
        )
        seed_ids.append(rec.id)

    # Add 3 fresh agent-authored records — these carry provenance metadata
    # and exercise the same remember() path agents call at runtime.
    fresh_ids: list[str] = []
    for index in range(1, 4):
        rec = store.remember(
            f"Demo fresh-write #{index}: agent observation captured during the demo flow.",
            source='demo-agent',
            content_type='observation',
            scope='demo',
            confidence=0.65,
            metadata={
                'provenance': 'demo-cli',
                'demo_step': 'remember',
                'index': index,
            },
            tier=MemoryTier.SHORT,
        )
        fresh_ids.append(rec.id)

    all_ids = seed_ids + fresh_ids
    _mark_subsystem(store, 'remember', record_id=all_ids[0], payload={
        'seed_count': len(seed_ids),
        'fresh_count': len(fresh_ids),
    })
    return len(all_ids), all_ids[:3]


def _step_recall(store) -> tuple[int, list[str]]:
    """Search the corpus, then activate top-K hits so RECALLED lands in events."""
    from daecore.memory import search_memory
    from daecore.memory.schema import MemoryEventType

    query = "supersede demo audit sandbox"
    hits = search_memory(store, query, limit=5)
    hit_ids = [h.record.id for h in hits]
    for rid in hit_ids:
        store.activate(rid, MemoryEventType.RECALLED, query=query, reason='demo:recall')
    _mark_subsystem(
        store,
        'recall',
        record_id=hit_ids[0] if hit_ids else None,
        payload={'query': query, 'hit_count': len(hit_ids)},
    )
    return len(hit_ids), hit_ids[:3]


def _step_supersede(store) -> tuple[int, list[str]]:
    """Mark one seed record SUPERSEDED by a freshly-remembered replacement.

    Mirrors ``resolver.py::apply_agent_resolution`` semantics: mutate the loser
    in place, link from the winner, persist atomically via update_many with
    ``event_type=CONTRADICTED``.
    """
    from daecore.memory.schema import MemoryEventType, MemoryState, utc_now

    records = store.list_records()
    if not records:
        _mark_subsystem(store, 'supersede')
        return 0, []
    loser = records[0]

    winner = store.remember(
        f"Demo supersedes {loser.id}: corrected guidance is canonical from now on.",
        source='demo-agent',
        content_type=loser.content_type or 'pattern',
        scope='demo',
        confidence=0.80,
        metadata={'demo_step': 'supersede', 'supersedes': loser.id},
    )

    now = utc_now()
    loser.state = MemoryState.SUPERSEDED
    loser.superseded_by = winner.id
    loser.conflict_count += 1
    loser.updated_at = now
    winner.linked_memory_ids = sorted(set(winner.linked_memory_ids).union([loser.id]))
    winner.updated_at = now
    store.update_many(
        [winner, loser],
        event_type=MemoryEventType.CONTRADICTED,
        reason='demo:supersede',
    )

    _mark_subsystem(
        store,
        'supersede',
        record_id=winner.id,
        payload={'winner_id': winner.id, 'loser_id': loser.id},
    )
    return 2, [winner.id, loser.id]


def _step_annotate(store) -> tuple[int, list[str]]:
    """Attach an annotation child record to an active record.

    Annotation is realized as a fresh memory linked to its target via
    ``linked_memory_ids`` + ``metadata.annotation_for``. The link makes the
    annotation audit-traceable without inventing a new MemoryEventType.
    """
    active = [r for r in store.list_records() if r.state.value == 'active']
    if not active:
        _mark_subsystem(store, 'annotate')
        return 0, []
    target = active[0]
    annotation = store.remember(
        f"Annotation for {target.id}: operator note added during the demo run.",
        source='demo-operator',
        content_type='observation',
        scope='demo',
        confidence=0.55,
        linked_memory_ids=[target.id],
        metadata={
            'demo_step': 'annotate',
            'annotation_for': target.id,
            'note': 'demo-time-operator-annotation',
        },
    )
    _mark_subsystem(
        store,
        'annotate',
        record_id=annotation.id,
        payload={'target_id': target.id, 'annotation_id': annotation.id},
    )
    return 1, [annotation.id]


def _step_forget(store) -> tuple[int, list[str]]:
    """Mark one record DECAYED to demonstrate the forgetting lifecycle.

    Mutates state directly + persists via update_many with event_type=DECAYED
    rather than going through the full ``forget`` scheduler (which writes
    operator ops-files and schedules delayed deletion — overkill for a demo).
    """
    from daecore.memory.schema import MemoryEventType, MemoryState, utc_now

    candidates = [
        r for r in store.list_records()
        if r.state == MemoryState.ACTIVE and r.scope == 'demo'
    ]
    if not candidates:
        _mark_subsystem(store, 'forget')
        return 0, []
    # Pick something from the *back* of the list to avoid colliding with the
    # supersede/annotate targets at the head.
    victim = candidates[-1]
    victim.state = MemoryState.DECAYED
    victim.updated_at = utc_now()
    store.update_many(
        [victim],
        event_type=MemoryEventType.DECAYED,
        reason='demo:forget',
    )
    _mark_subsystem(
        store,
        'forget',
        record_id=victim.id,
        payload={'victim_id': victim.id},
    )
    return 1, [victim.id]


def _step_audit_dump(store) -> tuple[int, list[str]]:
    """Print the last 10 events from the demo's audit log."""
    events = store.list_events()
    tail = events[-10:]
    print()
    print(f"audit log tail (last {len(tail)} of {len(events)} events):")
    for ev in tail:
        meta = ev.metadata or {}
        subsystem = meta.get(DEMO_SUBSYSTEM_META_KEY, '-')
        print(
            f"  {ev.created_at.isoformat()} "
            f"{ev.event_type.value:14} "
            f"{ev.record_id:42} "
            f"subsystem={subsystem}"
        )
    _mark_subsystem(
        store,
        'audit_dump',
        payload={'dumped_count': len(tail), 'total_events': len(events)},
    )
    return len(tail), [ev.record_id for ev in tail[:3]]


def _step_doctor(store, home: Path) -> tuple[int, list[str]]:
    """Invoke ``daecore doctor`` as a subprocess against the demo home.

    Returns the count of `[OK ]` lines for the table; never raises — a
    doctor failure is captured but doesn't abort the demo.
    """
    env = {**os.environ, 'DAECORE_HOME': str(home)}
    try:
        # The doctor subprocess (cold import + full check suite) is the one
        # genuinely perceptible blocking op in the demo flow — spin while it
        # runs so it never looks like a hang. Output is captured (not streamed),
        # so the spinner owns the line cleanly; the summary prints after.
        with term.task('running doctor', stream=sys.stdout) as t:
            result = subprocess.run(
                [sys.executable, '-m', 'daecore', 'doctor'],
                env=env,
                cwd=str(home),
                capture_output=True,
                text=True,
                timeout=60,
            )
            t.stop('ok' if result.returncode == 0 else 'fail',
                   detail=f'rc={result.returncode}')
        stdout = result.stdout or ''
        ok_count = stdout.count('[OK  ]')
        warn_count = stdout.count('[WARN]')
        print()
        print(f"doctor summary: rc={result.returncode} ok={ok_count} warn={warn_count}")
        # Print the first line per check for brevity.
        for line in stdout.splitlines()[:6]:
            print(f"  {line}")
        _mark_subsystem(
            store,
            'doctor',
            payload={
                'returncode': result.returncode,
                'ok_count': ok_count,
                'warn_count': warn_count,
            },
        )
        return ok_count, [f"doctor:rc={result.returncode}"]
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"doctor invocation failed: {exc}")
        _mark_subsystem(store, 'doctor', payload={'error': str(exc)})
        return 0, []


# ---------------------------------------------------------------------------
# Step registry + orchestration
# ---------------------------------------------------------------------------


_STEP_DISPATCH: dict[str, Any] = {
    'remember':   lambda store, plan, home: _step_remember(store, plan),
    'recall':     lambda store, plan, home: _step_recall(store),
    'supersede':  lambda store, plan, home: _step_supersede(store),
    'annotate':   lambda store, plan, home: _step_annotate(store),
    'forget':     lambda store, plan, home: _step_forget(store),
    'audit_dump': lambda store, plan, home: _step_audit_dump(store),
    'doctor':     lambda store, plan, home: _step_doctor(store, home),
}


def _run_steps(store, plan, home: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step in plan.steps:
        if step not in _STEP_DISPATCH:
            rows.append({'step': step, 'records': '-', 'latency_ms': '-', 'sample_ids': 'unregistered'})
            continue
        start = time.perf_counter()
        try:
            count, samples = _STEP_DISPATCH[step](store, plan, home)
            latency_ms = int((time.perf_counter() - start) * 1000)
            rows.append({
                'step': step,
                'records': count,
                'latency_ms': latency_ms,
                'sample_ids': ','.join(samples) if samples else '-',
            })
        except Exception as exc:  # noqa: BLE001 — demo must not die mid-flow
            latency_ms = int((time.perf_counter() - start) * 1000)
            rows.append({
                'step': step,
                'records': 'ERR',
                'latency_ms': latency_ms,
                'sample_ids': f"error:{type(exc).__name__}:{exc}"[:80],
            })
    return rows


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def cmd_demo(args) -> int:
    home = _resolve_home(args)
    home.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    exit_code = 0
    store_built = False
    try:
        store = _build_store(home)
        store_built = True
        plan = build_demo_plan(home, duration_minutes=args.duration_minutes)
        content_types = len({r['content_type'] for r in plan.seed_records})
        term.header("daecore demo", "sandboxed scripted flow", stream=sys.stdout)
        term.panel(
            "context",
            [
                ("sandbox DAECORE_HOME", str(home)),
                ("seed records", f"{len(plan.seed_records)} across {content_types} content_types"),
                ("steps", ",".join(plan.steps)),
            ],
            stream=sys.stdout,
        )
        rows = _run_steps(store, plan, home)
    except Exception as exc:  # noqa: BLE001
        print(f"daecore demo: aborted with {type(exc).__name__}: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        if rows:
            print()
            print(_render_table(rows))
        if args.keep:
            term.step("info", "--keep is set; sandbox retained",
                      detail=str(home), stream=sys.stdout)
        else:
            # Best-effort cleanup. Even if store_built is False (constructor
            # failed), the created directory is empty enough to remove.
            shutil.rmtree(home, ignore_errors=True)
            if store_built:
                term.step("ok", "sandbox cleared", detail=str(home), stream=sys.stdout)
    return exit_code


__all__ = ["cmd_demo"]
