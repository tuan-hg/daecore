"""Operator evidence-inspection CLI — the mirror of `inspect_memory`.

`daecore reports inspect <reference>` routes any recall reference (memory id
or corpus chunk id) through the same read-only core the MCP tool serves.
"""
from __future__ import annotations

import getpass
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.common import _load_config, render_reference_refusal
from daecore.evidence_identity import EvidenceIdentityError, abbreviate


class InspectUsageError(ValueError):
    pass


def _reference_from(args) -> str:
    if args.inspect_target == "record":
        if not args.memory_id:
            raise InspectUsageError(
                "usage: daecore reports inspect record <memory_id>"
            )
        return args.memory_id
    if args.memory_id:
        raise InspectUsageError(
            "usage: daecore reports inspect <reference> "
            "or daecore reports inspect record <memory_id>"
        )
    return args.inspect_target


def _write_inspection_audit(config, *, reference: str) -> Path | None:
    """Append the operator inspection audit event; best-effort."""
    from daecore.observability.rotate import serialized_path
    from daecore.observability.semconv import validate_event_record
    from daecore.paths import home as default_home

    memory_root = getattr(config, 'memory_root', None)
    home = Path(memory_root).parent if memory_root is not None else default_home()
    log_path = home / 'audit.jsonl'
    try:
        # Built inside the guard: getuser() reads the environment and can
        # raise, and a best-effort audit must never fail a completed read.
        # schema_version stays 1 — this event's field set is unchanged from
        # the surface this core replaced, so the version still names the shape.
        event = {
            'schema_version': 1,
            'kind': 'inspect_invoked',
            'created_at': datetime.now(UTC).isoformat().replace('+00:00', 'Z'),
            'subcommand': 'evidence',
            'args': {'reference': reference},
            'operator': getpass.getuser(),
            'cwd': str(Path.cwd()),
        }
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if validate_event_record('audit', event, file=log_path.name):
            # An invalid event is dropped, and no audit path is claimed for it.
            return None
        line = json.dumps(event, sort_keys=True) + '\n'
        with serialized_path(log_path):
            with log_path.open('a', encoding='utf-8', newline='\n') as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
        return log_path
    except (OSError, KeyError):
        return None


def _open_lanes(config):
    """Best-effort store + serving-index handles for both inspection lanes."""
    store = None
    try:
        from daecore.memory.store import MemoryStore
        store = MemoryStore(config, create=False)
    except Exception:  # noqa: BLE001 — the corpus lane still answers
        store = None
    index_conn = None
    try:
        from daecore.storage.connections import open_db_readonly
        from daecore.storage.index_generations import index_exists
        if index_exists(config.index_path):
            # The corpus lane needs a connection, not a retrieval stack. A
            # read-only handle also enforces at the driver what this core
            # promises: inspection never mutates the serving index. WAL is
            # allowed so a live daemon's committed writes are visible.
            index_conn = open_db_readonly(
                str(config.index_path), allow_wal=True,
            )
    except Exception:  # noqa: BLE001 — the memory lane still answers
        index_conn = None
    return store, index_conn


def _render_markdown(payload: dict) -> str:
    lane = payload.get('lane')
    peers: list[str] = [str(payload.get('reference') or '')]
    lineage = payload.get('lineage') or {}
    peers.extend(
        str(value)
        for value in (
            lineage.get('chain_head'),
            lineage.get('superseded_by'),
            *(lineage.get('merge_of') or []),
        )
        if value
    )
    peers.extend(
        str(prior.get('memory_id'))
        for prior in (lineage.get('predecessors') or [])
        if prior.get('memory_id')
    )
    record = payload.get('record') or {}
    annotations = (
        lineage.get('annotations')
        if lineage
        else (record.get('metadata') or {}).get('annotations')
    ) or []
    for annotation in annotations:
        peers.extend(
            str(value)
            for value in (
                annotation.get('event_id'),
                *(annotation.get('evidence_refs') or []),
            )
            if value
        )
    events = payload.get('events') or {}
    for event in events.get('rows') or []:
        peers.extend(
            str(value)
            for value in (
                event.get('event_id'),
                event.get('record_id'),
            )
            if value
        )
    context = payload.get('context') or {}
    peers.extend(
        str(sibling.get('chunk_id'))
        for sibling in (context.get('siblings') or [])
        if sibling.get('chunk_id')
    )

    def shown(value) -> str:
        if not value:
            return ''
        try:
            return abbreviate(str(value), among=peers)
        except EvidenceIdentityError:
            return str(value)

    lines = [f"# Evidence: {shown(payload.get('reference'))}", "", f"- lane: `{lane}`"]
    if lane in ('owned_memory', 'mirrored_memory'):
        record = payload['record']
        lines += [
            f"- current: `{record['current']}`",
            f"- revision_identity: `{record['revision_identity']}`",
            f"- kind: `{record.get('kind')}`",
            f"- origin: `{record['origin']}"
            + (f".{record['origin_subtype']}" if record.get('origin_subtype') else '')
            + f"` standing=`{record['standing']}` governance=`{record['governance']}`",
            f"- content_types: `{', '.join(record['content_types'])}` "
            f"(classifier=`{record['classifier_version']}`, "
            f"tau=`{record['tau_version']}`)",
            "",
            "## Content",
            "",
            record['content'],
            "",
        ]
        if annotations:
            lines += ["## Annotations", ""]
            for annotation in annotations:
                content = ' '.join(
                    str(annotation.get('content') or '').splitlines()
                )[:120]
                lines.append(
                    f"- `{annotation.get('at')}` by "
                    f"`{annotation.get('runtime')}` "
                    f"(`{shown(annotation.get('event_id'))}`): {content}"
                )
                evidence_refs = annotation.get('evidence_refs') or []
                if evidence_refs:
                    lines.append(
                        "  - evidence: "
                        + ', '.join(f"`{shown(ref)}`" for ref in evidence_refs)
                    )
            lines.append("")
        posteriors = record.get('facet_posteriors')
        if posteriors:
            lines += [
                "## Posteriors",
                "",
                "```json",
                json.dumps(posteriors, indent=2, sort_keys=True),
                "```",
                "",
            ]
        lifecycle = payload.get('lifecycle')
        if lifecycle:
            lines += [
                "## Lifecycle",
                "",
                f"- tier: `{lifecycle.get('effective_tier')}` "
                f"(mode=`{lifecycle.get('tier_mode')}`)",
                f"- attention: `{lifecycle.get('attention')}`",
                f"- dormant_at: `{lifecycle.get('dormant_at')}`",
                f"- auto_long_until: `{lifecycle.get('auto_long_until')}`",
                f"- basis event: `{lifecycle.get('basis_event_type')}` at "
                f"`{lifecycle.get('basis_event_at')}` "
                f"(`{shown(lifecycle.get('basis_event_id'))}`)",
                f"- policy: `{lifecycle.get('policy_id')}`",
                "",
                lifecycle.get('reason') or '',
                "",
            ]
        delivered = payload.get('delivered_queries') or {}
        rows = delivered.get('rows') or []
        if delivered.get('unavailable'):
            # An unreadable delivery ledger and a record that was never
            # delivered both arrive here as zero rows. Saying so is the
            # difference between "retrieval never surfaced this" and "the
            # evidence for that claim could not be read".
            lines += [
                "## Delivered queries",
                "",
                "- delivery ledger unavailable; retained deliveries unknown",
                "",
            ]
        elif rows:
            lines += [
                f"## Delivered queries ({delivered.get('total', 0)} retained)",
                "",
            ]
            for row in rows:
                credit = 'credit' if row.get('lifecycle_credit') else 'no credit'
                lines.append(
                    f"- `{row.get('created_at')}` rank {row.get('final_rank')} "
                    f"({credit}) focus=`{row.get('focus')}`: "
                    f"{(row.get('query') or '')[:120]}"
                )
            lines.append("")
        if lineage:
            lines.append("## Lineage")
            lines.append("")
            lines.append(f"- chain_head: `{shown(lineage['chain_head'])}`")
            if lineage.get('superseded_by'):
                lines.append(f"- superseded_by: `{shown(lineage['superseded_by'])}`")
            for prior in lineage.get('predecessors') or []:
                lines.append(
                    f"- predecessor `{shown(prior['memory_id'])}` "
                    f"superseded_at `{prior['superseded_at']}`"
                )
            if lineage.get('merge_of'):
                lines.append(
                    f"- merge_of: `{', '.join(shown(item) for item in lineage['merge_of'])}`"
                )
            lines.append("")
        elif payload.get('lineage_note'):
            lines += [f"_{payload['lineage_note']}_", ""]
        lines.append(
            f"## Events ({events.get('total', 0)} retained; showing "
            f"{events.get('returned', 0)})"
        )
        lines.append("")
        for event in events.get('rows') or []:
            reason = event.get('reason') or ''
            lines.append(
                f"- `{event['created_at']}` `{event['event_type']}` {reason}".rstrip()
            )
        if events.get('continuation'):
            lines += [
                "",
                f"_more events: rerun with --cursor {events['continuation']}_",
            ]
    else:
        occurrence = payload['occurrence']
        lines += [
            f"- source: `{occurrence.get('source')}` "
            f"path=`{occurrence.get('source_path')}` "
            f"section=`{occurrence.get('section_path')}`",
            f"- corpus_state: `{occurrence.get('corpus_state')}` "
            f"workspace=`{occurrence.get('workspace_id')}`",
            f"- passage_content_hash: `{occurrence['identities'].get('passage_content_hash')}`",
            f"- content_types: `{', '.join(occurrence.get('content_types') or [])}` "
            f"(classifier=`{occurrence.get('classifier_version')}`)",
            "",
            "## Current occurrence",
            "",
            occurrence.get('content') or '',
            "",
            f"_{payload.get('lineage_note')}_",
        ]
        context = payload.get('context') or {}
        siblings = context.get('siblings') or []
        if context.get('parent_excerpt') or siblings:
            lines += ["", f"## Current source context ({len(siblings)} sibling(s))"]
            if context.get('parent_excerpt'):
                lines += ["", context['parent_excerpt'][:600]]
            for sibling in siblings:
                label = sibling.get('section_path') or sibling.get('passage_ordinal')
                lines.append(f"- `{shown(sibling.get('chunk_id'))}` ({label}): "
                             f"{(sibling.get('excerpt') or '')[:160]}")
    if payload.get('audit_log'):
        lines += ["", f"- audit_log: `{payload['audit_log']}`"]
    return "\n".join(lines) + "\n"


def cmd_inspect(args) -> int:
    from daecore.memory.evidence_inspection import (
        InvalidContinuation,
        StaleEvidenceReference,
        inspect_memory,
    )

    try:
        reference = _reference_from(args)
    except InspectUsageError as exc:
        term.step("fail", "invalid inspect usage", detail=str(exc), stream=sys.stderr)
        return exit_codes.USAGE
    config = _load_config(args)
    store, index_conn = _open_lanes(config)
    try:
        payload = inspect_memory(
            reference,
            store=store,
            index_conn=index_conn,
            include_bodies=bool(getattr(args, 'include_bodies', False)),
            # One opaque continuation token is the whole pagination surface;
            # no offsets or limits are exposed to the operator either.
            cursor=getattr(args, 'cursor', None),
        )
    except InvalidContinuation as exc:
        term.step(
            "fail",
            "invalid continuation token",
            detail=str(exc),
            stream=sys.stderr,
        )
        return exit_codes.USAGE
    except EvidenceIdentityError as exc:
        return render_reference_refusal(exc, command='daecore reports inspect')
    except StaleEvidenceReference as exc:
        term.step(
            "fail",
            "stale or unknown evidence reference",
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint("daecore search <query>", stream=sys.stderr)
        return exit_codes.FAILED
    finally:
        if index_conn is not None:
            index_conn.close()
        if store is not None:
            store.close()
    audit_path = _write_inspection_audit(config, reference=reference)
    if audit_path is not None:
        payload['audit_log'] = str(audit_path)
    if args.format == "json":
        data.emit_json(payload)
    else:
        data.emit(_render_markdown(payload), end="")
    return exit_codes.OK
