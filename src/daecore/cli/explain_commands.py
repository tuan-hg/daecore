"""CLI command for memory provenance explain payloads."""
from __future__ import annotations

import json
import sys

from daecore.cli import exit_codes
from daecore.cli.common import _load_config


def cmd_explain_memory(args) -> int:
    from daecore.memory import MemoryStore
    from daecore.memory.explain import MemoryExplainError, explain_memory_record

    config = _load_config(args)
    try:
        payload = explain_memory_record(MemoryStore(config), args.query)
    except MemoryExplainError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return exit_codes.FAILED
    if args.format == "json":
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"# Memory provenance: {payload['entity']}")
        print(f"- generated_by_activity: {payload['generated_by_activity']}")
        print(f"- responsible_agent: {payload['responsible_agent']}")
        print(f"- project_id: {payload['project_id']}")
        print(f"- pssf_outcome: {payload['pssf_outcome']}")
    return exit_codes.OK


__all__ = ["cmd_explain_memory"]
