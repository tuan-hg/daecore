"""CLI command for memory provenance explain payloads."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.common import _load_config


def cmd_explain_memory(args) -> int:
    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        abbreviate,
    )
    from daecore.memory.explain import MemoryExplainError, explain_memory_record
    from daecore.memory.reference import resolve_record_reference
    from daecore.memory.store import MemoryStore

    config = _load_config(args)
    store = MemoryStore(config)
    try:
        # Accept the abbreviation Daecore printed, not only the full digest.
        reference = resolve_record_reference(
            store,
            args.query,
            expected=(EvidenceKind.MEMORY, EvidenceKind.IMPORTED),
            operation='provenance inspection',
        )
    except EvidenceIdentityError as exc:
        from daecore.cli.common import render_reference_refusal

        return render_reference_refusal(exc, command='daecore reports explain')
    try:
        payload = explain_memory_record(store, reference)
    except MemoryExplainError as exc:
        term.step('fail', 'memory provenance unavailable', detail=str(exc), stream=sys.stderr)
        term.fix_hint('daecore memory search <query>', stream=sys.stderr)
        return exit_codes.FAILED
    if args.format == "json":
        data.emit_json(payload)
    else:
        data.emit(
            "\n".join(
                (
                    f"# Memory provenance: {abbreviate(payload['entity'])}",
                    f"- generated_by_activity: {payload['generated_by_activity']}",
                    f"- responsible_agent: {payload['responsible_agent']}",
                    f"- workspace_id: {payload['workspace_id']}",
                )
            )
        )
    return exit_codes.OK


__all__ = ["cmd_explain_memory"]
