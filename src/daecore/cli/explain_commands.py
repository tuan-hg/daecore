"""CLI command for memory provenance explain payloads."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.common import _load_config


def cmd_explain_memory(args) -> int:
    from daecore.memory.explain import MemoryExplainError, explain_memory_record
    from daecore.memory.store import MemoryStore

    config = _load_config(args)
    try:
        payload = explain_memory_record(MemoryStore(config), args.query)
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
                    f"# Memory provenance: {payload['entity']}",
                    f"- generated_by_activity: {payload['generated_by_activity']}",
                    f"- responsible_agent: {payload['responsible_agent']}",
                    f"- project_id: {payload['project_id']}",
                    f"- pssf_outcome: {payload['pssf_outcome']}",
                )
            )
        )
    return exit_codes.OK


__all__ = ["cmd_explain_memory"]
