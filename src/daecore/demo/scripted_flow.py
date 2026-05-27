"""Scripted demo content for ``daecore demo``.

Defines the seed corpus (30 high-quality records spanning the 10 content_types)
and the 7-step substrate flow surface used by ``cli.demo_commands``.

Pinned design:
- Sandboxed under a temp ``DAECORE_HOME``; never touches the operator's real
  ``~/.daecore``.
- 30 records pre-loaded, 3 per content_type, with non-trivial contents so a
  recall query produces a useful top-K.
- Steps: remember, recall, supersede, annotate, forget, audit_dump, doctor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

CONTENT_TYPES: tuple[str, ...] = (
    "trap",
    "pattern",
    "decision",
    "rule",
    "constraint",
    "observation",
    "state",
    "opportunity",
    "heuristic",
    "synthesis",
)

# 7-subsystem narrative ordering for the demo flow. The first four exercise
# memory-write semantics; the fifth exercises forgetting; the sixth dumps the
# audit log; the seventh runs ``daecore doctor`` against the demo home.
DEMO_STEPS: tuple[str, ...] = (
    "remember",
    "recall",
    "supersede",
    "annotate",
    "forget",
    "audit_dump",
    "doctor",
)

# Synthetic event-metadata key used to mark per-step boundaries in the audit
# log. Two of the seven subsystems (audit_dump, doctor) do not naturally emit
# a typed ``MemoryEvent``; the demo writes a synthetic ``USED`` event with
# ``metadata['demo_subsystem']`` set so the test suite can assert that all
# seven subsystems are represented in ``events.jsonl``.
DEMO_SUBSYSTEM_META_KEY = "demo_subsystem"

# A spread of phrasings per content_type so the recall step (TF-style scoring)
# can find a non-empty top-K against a sample query.
_SEED_TEMPLATES: dict[str, tuple[str, ...]] = {
    "trap": (
        "Trap: silent fallback to in-memory store when DAECORE_HOME is unset masks lost writes.",
        "Trap: shared lockfile across two repos causes phantom MemoryStoreLockTimeout under load.",
        "Trap: editable install plus a wheel-installed runtime double-binds the MCP launcher.",
    ),
    "pattern": (
        "Pattern: bracket every multi-record mutation with store._locked() to keep events consistent.",
        "Pattern: use update_many with event_type=CONTRADICTED to atomically persist a supersession.",
        "Pattern: stage demo writes through a sandboxed DAECORE_HOME before touching the user's home.",
    ),
    "decision": (
        "Decision: daecore demo always sandboxes under tempfile.gettempdir() so it never touches the operator's real home.",
        "Decision: MemoryStore constructor accepts either a Path repo_root or a config with memory_root.",
        "Decision: supersede semantics flow through update_many, not a dedicated public method.",
    ),
    "rule": (
        "Rule: never write to ~/.daecore from a demo or test path.",
        "Rule: every record mutation must append a MemoryEvent to keep the audit chain unbroken.",
        "Rule: synthetic demo records must clear themselves on rmtree unless --keep is set.",
    ),
    "constraint": (
        "Constraint: pytest basetemp must live under C:\\tmp\\daecore-pytest on Windows.",
        "Constraint: heavy embedder imports inflate ~8.5x under OneDrive cldflt.sys filter driver.",
        "Constraint: MemoryEventType is a closed enum; new event semantics ride metadata, not new types.",
    ),
    "observation": (
        "Observation: daecore doctor honors DAECORE_HOME env var for pidfile/index path resolution.",
        "Observation: store.append_event accepts arbitrary metadata dicts on USED events.",
        "Observation: search_memory does not emit RECALLED events; the caller must activate().",
    ),
    "state": (
        "State: demo run in-flight under sandbox home; cleanup pending finalization.",
        "State: 30 seed records loaded across 10 content_types, 3 per type.",
        "State: subsystem ledger marker recorded for each of the seven demo steps.",
    ),
    "opportunity": (
        "Opportunity: surface a substrate moat trailer in the demo output so operators see all seven steps.",
        "Opportunity: extend the demo with a streaming variant once streaming support lands.",
        "Opportunity: publish the demo corpus as a benchmark fixture for LongMemEval comparisons.",
    ),
    "heuristic": (
        "Heuristic: if the recall step returns zero hits, the seed corpus is mis-tokenized for the query.",
        "Heuristic: per-step latency above 200ms in the demo signals an unhealthy local index.",
        "Heuristic: prefer activating top-K hits over reranking-on-the-fly during the demo recall step.",
    ),
    "synthesis": (
        "Synthesis: demo unifies remember, recall, supersede, annotate, forget, audit, and doctor as one substrate.",
        "Synthesis: the audit log is the operator's single source of truth across all seven subsystems.",
        "Synthesis: sandboxed DAECORE_HOME plus rmtree cleanup gives a reproducible, side-effect-free demo.",
    ),
}


@dataclass(frozen=True)
class DemoPlan:
    home: Path
    duration_minutes: int
    seed_records: list[dict[str, str]]
    steps: list[str] = field(default_factory=lambda: list(DEMO_STEPS))


def build_demo_plan(home: Path, *, duration_minutes: int = 10) -> DemoPlan:
    """Build the seed-record + step plan for a sandboxed demo at ``home``.

    Exactly 30 records (3 per content_type), spanning all 10 content_types,
    each with a non-trivial body so the recall step produces a useful top-K.
    """

    records: list[dict[str, str]] = []
    for content_type in CONTENT_TYPES:
        for offset, body in enumerate(_SEED_TEMPLATES[content_type], start=1):
            records.append(
                {
                    "id": f"demo-{content_type}-{offset:02d}",
                    "content_type": content_type,
                    "content": body,
                    "source": "demo-seed",
                }
            )
    assert len(records) == 30, f"seed corpus must be exactly 30 records, got {len(records)}"
    return DemoPlan(
        home=home,
        duration_minutes=duration_minutes,
        seed_records=records,
        steps=list(DEMO_STEPS),
    )


__all__ = [
    "CONTENT_TYPES",
    "DEMO_STEPS",
    "DEMO_SUBSYSTEM_META_KEY",
    "DemoPlan",
    "build_demo_plan",
]
