"""Operator inspection CLI commands."""
from __future__ import annotations

import json
import sys

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.common import _load_config
from daecore.memory.inspection import MemoryInspectionError, inspect_memory_record


def _record_memory_id(args) -> str:
    if args.inspect_target == "record":
        if not args.memory_id:
            raise MemoryInspectionError(
                "usage: daecore reports inspect record <memory_id>"
            )
        return args.memory_id
    if args.memory_id:
        raise MemoryInspectionError(
            "usage: daecore reports inspect record <memory_id> "
            "or daecore reports inspect <memory_id>"
        )
    return args.inspect_target


def _render_record_markdown(payload: dict) -> str:
    record = payload["record"]
    lines = [
        f"# Memory record {payload['memory_id']}",
        "",
        f"- tier: `{record['tier']}`",
        f"- attention: `{record['attention']}`",
        f"- content_types: `{', '.join(record['content_types'])}`",
        f"- origin: `{record['origin']}`"
        + (
            f" (`{record['origin_subtype']}`)"
            if record.get("origin_subtype")
            else ""
        ),
        f"- workspace: `{record.get('workspace_id') or ''}`",
        "- facet_confidence: `"
        + (
            f"{record['facet_confidence']:.3f}"
            if record.get("facet_confidence") is not None
            else "null"
        )
        + "`",
        f"- strength: `{record['strength']:.3f}`",
        f"- created_at: `{record['created_at']}`",
        f"- updated_at: `{record['updated_at']}`",
        "",
        "## Content",
        "",
        record["content"],
        "",
        "## Metadata",
        "",
        "```json",
        json.dumps(
            {
                "tags": record.get("tags") or [],
                "evidence": record.get("evidence") or {},
                "metadata": record.get("metadata") or {},
                "linked_memory_ids": record.get("linked_memory_ids") or [],
                "distinct_recall_queries": record.get("distinct_recall_queries") or [],
                "superseded_by": record.get("superseded_by"),
            },
            indent=2,
            sort_keys=True,
        ),
        "```",
        "",
        "## Provenance",
        "",
        f"- events: `{len(payload['events'])}`",
        f"- edges: `{len(payload['edges'])}`",
        f"- linked_records: `{len(payload['linked_records'])}`",
    ]
    if payload.get("audit_log"):
        lines.append(f"- audit_log: `{payload['audit_log']}`")
    if payload["events"]:
        lines.append("")
        for event in payload["events"]:
            reason = event.get("reason") or ""
            lines.append(
                f"- `{event['created_at']}` `{event['event_type']}` {reason}".rstrip()
            )
    if payload["linked_records"]:
        lines.extend(["", "## Linked Records", ""])
        for linked in payload["linked_records"]:
            if linked.get("missing"):
                lines.append(f"- `{linked['id']}` missing")
            else:
                lines.append(
                    f"- `{linked['id']}` ({linked['tier']}, "
                    f"attention={linked['attention']}, "
                    f"{'current' if linked['current'] else 'historical'}): "
                    f"{linked['content']}"
                )
    return "\n".join(lines) + "\n"


def cmd_inspect(args) -> int:
    if args.inspect_target == "salience":
        from daecore.cli.salience_commands import cmd_inspect_salience

        return cmd_inspect_salience(args)
    try:
        memory_id = _record_memory_id(args)
        payload = inspect_memory_record(_load_config(args), memory_id)
    except MemoryInspectionError as exc:
        term.step(
            "fail",
            "memory record unavailable",
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint("daecore memory search <query>", stream=sys.stderr)
        return exit_codes.FAILED
    if args.format == "json":
        data.emit_json(payload)
    else:
        data.emit(_render_record_markdown(payload), end="")
    return exit_codes.OK
