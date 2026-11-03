"""One workspace's ingestion report: its header, its seed entries and each parsed file's entries."""
from __future__ import annotations

import hashlib

from daecore.chunk_identity import canonical_json
from daecore.config import Config
from daecore.filesystem_walk import logical_relative_path, resolved_logical_path
from daecore.retrieval.build import discovery
from daecore.retrieval.workspace_resolution import sources_to_manifest_data
from daecore.storage.index import ingestion_reports


def ingestion_report_header(config: Config) -> dict[str, object]:
    """Build the content-free header for one workspace ingestion report."""

    manifest = sources_to_manifest_data(config.sources)
    source_manifest_sha256 = hashlib.sha256(
        canonical_json(manifest).encode("utf-8")
    ).hexdigest()
    report = getattr(config, "admission_report", None)
    inventory = getattr(config, "discovery_inventory", None) or getattr(
        report,
        "discovery_inventory",
        None,
    )
    if inventory is None:
        admission_snapshot_sha256 = None
        ignore_sha256 = None
        snapshot_required = bool(
            getattr(config, "discovery_snapshot_required", False)
            or report is not None
            or any(source.origin == "discovered" for source in config.sources)
        )
        enumeration_complete = not snapshot_required
        enumeration_error = (
            "AdmissionSnapshotUnavailable" if snapshot_required else None
        )
        directories_seen = 0
        files_seen = 0
    else:
        payload = discovery.discovery_inventory_identity_payload(inventory)
        admission_snapshot_sha256 = hashlib.sha256(
            canonical_json(payload).encode("utf-8")
        ).hexdigest()
        ignore_sha256 = inventory.ignore_sha256
        enumeration_complete = bool(inventory.complete)
        enumeration_error = inventory.error
        directories_seen = int(inventory.directories_seen)
        files_seen = int(inventory.files_seen)
    return {
        "workspace_id": config.workspace_id or "",
        "admission_snapshot_sha256": admission_snapshot_sha256,
        "ignore_sha256": ignore_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "enumeration_complete": enumeration_complete,
        "enumeration_error": enumeration_error,
        "directories_seen": directories_seen,
        "files_seen": files_seen,
        "prototype_fingerprint": getattr(report, "prototype_fingerprint", None),
        "student_fingerprint": getattr(report, "student_fingerprint", None),
        "embedder_fingerprint": getattr(
            report,
            "embedder_fingerprint",
            config.embedder_model,
        ),
    }


def ingestion_report_seed_entries(config: Config):
    """Return every discovery decision before parser traversal begins."""

    from daecore.storage.index.ingestion_reports import IngestionReportEntry

    report = getattr(config, "admission_report", None)
    if report is None:
        return []
    inventory = getattr(report, "discovery_inventory", None)
    content_hashes = {
        item.rel_path: item.sha256
        for item in getattr(inventory, "candidates", ())
    }
    discovered_subtypes = {
        source.origin_subtype
        for source in config.sources
        if source.origin == "discovered" and source.origin_subtype is not None
    }
    origin_subtype = (
        next(iter(discovered_subtypes))
        if len(discovered_subtypes) == 1
        else ("cascade" if config.discovery.cascade else "convention")
    )
    workspace_id = config.workspace_id or ""
    flagged = {item.rel_path for item in report.unsure}
    entries = [
        IngestionReportEntry(
            workspace_id=workspace_id,
            entry_kind="admission",
            source_name="",
            source_path=verdict.rel_path,
            origin="discovered",
            origin_subtype=origin_subtype,
            verdict=verdict.verdict,
            stage=verdict.stage,
            reason=verdict.reason,
            flagged=verdict.rel_path in flagged,
            margin=verdict.confidence,
            input_content_sha256=content_hashes.get(verdict.rel_path),
        )
        for verdict in tuple(report.admitted) + tuple(report.rejected)
    ]
    entries.extend(
        IngestionReportEntry(
            workspace_id=workspace_id,
            entry_kind="walker",
            source_name="",
            source_path=item.rel_path,
            origin="discovered",
            origin_subtype=origin_subtype,
            stage="walker",
            reason=item.reason,
        )
        for item in report.walker_excluded
    )
    return sorted(
        entries,
        key=lambda item: (item.entry_kind, item.source_name, item.source_path),
    )


def open_ingestion_report(conn, config: Config, *, entries=()) -> tuple:
    """Start one workspace's report from its seed entries and ``entries``; return all of them."""
    ingestion_reports.begin_ingestion_report(conn, **ingestion_report_header(config))
    written = (*ingestion_report_seed_entries(config), *entries)
    ingestion_reports.upsert_ingestion_entries(conn, written)
    return written


def ingestion_entries_for_parse(config, source, path, outcome, chunks):
    """Project one parsed source occurrence into admission and parser rows."""

    from daecore.storage.index.ingestion_reports import IngestionReportEntry

    workspace_id = config.workspace_id or ""
    try:
        source_path = logical_relative_path(path, config.repo_root)
    except ValueError:
        source_path = resolved_logical_path(path).as_posix()
    input_hash = outcome.input_content_hash
    if source.origin == "declared":
        admission = IngestionReportEntry(
            workspace_id=workspace_id,
            entry_kind="admission",
            source_name=source.name,
            source_path=source_path,
            origin=source.origin,
            origin_subtype=source.origin_subtype,
            verdict="admit",
            stage="declared",
            reason="declared source",
            input_content_sha256=input_hash,
        )
    else:
        # Discovery decisions are seeded once per candidate with an empty
        # source name. Parser rows remain source-occurrence-specific so source
        # overlap is visible without duplicating or inventing admission votes.
        admission = None

    parser_reason = outcome.reason
    parser_disposition = outcome.disposition
    omissions = (outcome.extraction or {}).get('omissions', ())
    if omissions:
        parser_reason += '; omitted: ' + ', '.join(item.replace('_', ' ') for item in omissions)
        for kind, locations in outcome.extraction.get('omitted_locations', {}).items():
            shown = ', '.join(map(str, locations[:20]))
            remaining = f' and {len(locations) - 20} more' if len(locations) > 20 else ''
            parser_reason += f'; {kind}: {shown}{remaining}'
    if outcome.disposition == "parsed" and outcome.chunks and not chunks:
        parser_reason = "all_chunks_removed_by_security_filter"
        parser_disposition = "empty"
    parser = IngestionReportEntry(
        workspace_id=workspace_id,
        entry_kind="parser",
        source_name=source.name,
        source_path=source_path,
        origin=source.origin,
        origin_subtype=source.origin_subtype,
        reason=parser_reason,
        flagged=bool(omissions),
        parser_name=source.parser,
        parser_shape=outcome.verdict.shape,
        parser_band=outcome.verdict.band,
        parser_disposition=parser_disposition,
        input_content_sha256=input_hash,
        input_bytes=outcome.input_bytes,
        records_seen=outcome.records_seen,
        records_emitted=outcome.records_emitted,
        skipped_records=outcome.skipped_records,
        malformed_records=outcome.malformed_records,
        chunk_count=len(chunks),
    )
    return [entry for entry in (admission, parser) if entry is not None]
