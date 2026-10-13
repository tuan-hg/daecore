"""Chunks collected from parsed sources: ingestion-report entries, admission reconciliation,
and frontmatter."""
from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path

from daecore import input_budget
from daecore.chunk_identity import canonical_json
from daecore.config import Config
from daecore.file_read import open_checked_regular
from daecore.filesystem_walk import logical_relative_path, resolved_logical_path
from daecore.retrieval import embedders
from daecore.retrieval.build import discovery
from daecore.retrieval.build import source as build_source
from daecore.retrieval.workspace_resolution import sources_to_manifest_data


def collect_chunks(config: Config, *, on_parsed=None) -> list[dict]:
    """Walk every [[sources]] entry and return the flat chunk list.

    Each file parses under its own budget, as in the streaming build. The list
    holds every chunk until publication, so the text it retains has a separate
    bound; exceeding either refuses the build instead of publishing part of it.
    """
    from daecore.parsers import source_text_overrides

    raw: list[dict] = []
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if (
        getattr(config, 'discovery_snapshot_required', False)
        or getattr(config, 'discovery_inventory', None) is not None
    ) and (
        snapshot_store is None or snapshot_store.closed
    ):
        raise discovery.DiscoveryInputsChangedError(
            'workspace discovery content snapshot is unavailable or already consumed; '
            'resolve a new build plan'
        )
    if snapshot_store is not None and not snapshot_store.has_source_plan:
        raise discovery.DiscoveryInputsChangedError(
            'workspace discovery source plan is unavailable; resolve a new build plan'
        )
    discovery.validated_build_source_plan(config)
    source_overrides = (
        snapshot_store.source_mapping(config.repo_root)
        if snapshot_store is not None
        else None
    )
    retained = 0
    with source_text_overrides(source_overrides):
        for source in config.sources:
            for parsed in _parse_source_files(config, source, on_parsed=on_parsed):
                retained += sum(len((chunk.get('content') or '').encode('utf-8')) for chunk in parsed)
                if retained > input_budget.RETAINED_OUTPUT_BYTES:
                    raise input_budget.InputBudgetExceeded(
                        f'{config.repo_root}: retained chunk text budget exhausted')
                raw.extend(parsed)
    return raw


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


def reconcile_discovered_admission(
    config: Config,
    source_path: str,
    *,
    present: bool,
) -> Config:
    """Re-admit one discovery-owned path without enumerating its workspace."""

    import daecore.admission.cascade as admission

    previous_report = getattr(config, "admission_report", None)
    previous_inventory = getattr(previous_report, "discovery_inventory", None)
    if previous_report is None or previous_inventory is None:
        raise discovery.DiscoveryInputsChangedError(
            "discovery-owned bytes have no admission receipt; retry the build"
        )

    model_holder: list = []

    def _embed_fn(texts: list[str]):
        if not model_holder:
            model_holder.append(embedders.make_admission_embedder(
                model_id=config.embedder_model,
            ))
        return list(model_holder[0].embed(
            texts,
            batch_size=embedders.EMBED_BATCH_SIZE,
            parallel=None,
        ))

    from daecore.admission.identity import admission_embedder_fingerprint
    from daecore.admission.prototypes import admission_bands

    # An embedder without qualified bands is a permanent configuration fault;
    # it must not be relabelled as a transient build retry below.
    bands = admission_bands(config.embedder_model)
    embedder_fingerprint = admission_embedder_fingerprint(config.embedder_model)
    # Refuse a receipt decided under another policy before any model loads.
    drifted = discovery.admission_identity_drift(previous_report, config.embedder_model)
    if drifted:
        raise discovery.DiscoveryPolicyDriftError(drifted)
    try:
        from daecore.ignore_policy import compiled_patterns_cached

        # Re-admission must run under the SAME carried corpus policy the
        # build pinned; the fallback rules would stamp a different inventory
        # identity and read as spurious policy drift.
        current_report = admission.classify_discovery_file(
            Path(config.repo_root),
            Path(config.repo_root) / source_path,
            embed_fn=_embed_fn,
            embedder_fingerprint=embedder_fingerprint,
            bands=bands,
            ignore_rules=compiled_patterns_cached(
                tuple(getattr(config, 'ignore_patterns', ()))
            ),
            policy_hash=getattr(config, 'policy_hash', None),
        )
    except Exception as exc:
        raise discovery.DiscoveryInputsChangedError(
            f"discovery-owned file {source_path!r} could not be re-admitted; "
            "retry the build"
        ) from exc
    finally:
        model_holder.clear()

    current_inventory = current_report.discovery_inventory
    if current_inventory is None or not current_inventory.complete:
        raise discovery.DiscoveryInputsChangedError(
            "discovery enumeration was incomplete during publication "
            "re-admission; retry the build"
        )
    if any(
        item.rel_path != source_path for item in current_inventory.candidates
    ):
        raise discovery.DiscoveryInputsChangedError(
            "single-file admission returned unrelated candidate evidence"
        )
    if previous_inventory.ignore_sha256 != current_inventory.ignore_sha256:
        raise discovery.DiscoveryInputsChangedError(
            "discovery ignore rules changed during publication; retry the build"
        )
    drifted = {
        name: (receipt, current)
        for name, receipt, current in (
            ("prototype", previous_report.prototype_fingerprint, current_report.prototype_fingerprint),
            ("embedder", previous_report.embedder_fingerprint, current_report.embedder_fingerprint),
            ("student", previous_report.student_fingerprint, current_report.student_fingerprint),
        )
        if receipt != current
    }
    if drifted:
        raise discovery.DiscoveryPolicyDriftError(drifted)

    current_verdict = next((
        verdict
        for verdict in (*current_report.admitted, *current_report.rejected)
        if verdict.rel_path == source_path
    ), None)
    current_exclusion = next((
        item
        for item in current_report.walker_excluded
        if item.rel_path == source_path
    ), None)
    current_fingerprint = next(iter(current_inventory.candidates), None)
    if present and current_verdict is None and current_exclusion is None:
        raise discovery.DiscoveryInputsChangedError(
            f"discovery-owned file {source_path!r} produced no admission evidence"
        )

    patched_candidates = [
        item
        for item in previous_inventory.candidates
        if item.rel_path != source_path
    ]
    if present and current_fingerprint is not None:
        patched_candidates.append(current_fingerprint)
    patched_inventory = dataclasses.replace(
        previous_inventory,
        candidates=tuple(sorted(patched_candidates, key=lambda item: item.rel_path)),
    )
    admitted = [
        verdict
        for verdict in previous_report.admitted
        if verdict.rel_path != source_path
    ]
    rejected = [
        verdict
        for verdict in previous_report.rejected
        if verdict.rel_path != source_path
    ]
    if current_verdict is not None:
        target = admitted if current_verdict.verdict == "admit" else rejected
        target.append(current_verdict)
    unsure_paths = {verdict.rel_path for verdict in current_report.unsure}
    unsure = [
        verdict
        for verdict in previous_report.unsure
        if verdict.rel_path != source_path
    ]
    if current_verdict is not None and source_path in unsure_paths:
        unsure.append(current_verdict)
    walker_excluded = [
        item
        for item in previous_report.walker_excluded
        if item.rel_path != source_path
    ]
    if present and current_exclusion is not None:
        walker_excluded.append(current_exclusion)
    patched_report = dataclasses.replace(
        previous_report,
        admitted=tuple(sorted(admitted, key=lambda item: item.rel_path)),
        rejected=tuple(sorted(rejected, key=lambda item: item.rel_path)),
        unsure=tuple(sorted(unsure, key=lambda item: item.rel_path)),
        walker_excluded=tuple(sorted(
            walker_excluded,
            key=lambda item: (item.rel_path, item.reason),
        )),
        discovery_inventory=patched_inventory,
        content_snapshot_store=None,
    )
    return dataclasses.replace(
        config,
        discovery_inventory=patched_inventory,
        admission_report=patched_report,
    )


def ingestion_entries_for_parse(config, source, path, outcome, chunks):
    """Project one parsed source occurrence into admission and parser rows."""

    from daecore.storage.index.ingestion_reports import IngestionReportEntry

    workspace_id = config.workspace_id or ""
    try:
        source_path = logical_relative_path(path, config.repo_root)
    except ValueError:
        source_path = resolved_logical_path(path).as_posix()
    input_hash = outcome.input_content_hash if outcome is not None else None
    input_bytes = outcome.input_bytes if outcome is not None else None
    if outcome is None:
        from daecore.parsers import resolve_source_path

        try:
            parser_input = resolve_source_path(path).read_bytes()
        except OSError:
            pass
        else:
            input_hash = hashlib.sha256(parser_input).hexdigest()
            input_bytes = len(parser_input)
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

    parser_reason = outcome.reason if outcome is not None else "parser was not run"
    parser_disposition = outcome.disposition if outcome is not None else "unsupported"
    if (
        outcome is not None
        and outcome.disposition == "parsed"
        and outcome.chunks
        and not chunks
    ):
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
        parser_name=source.parser,
        parser_shape=outcome.verdict.shape if outcome is not None else None,
        parser_band=outcome.verdict.band if outcome is not None else None,
        parser_disposition=parser_disposition,
        input_content_sha256=input_hash,
        input_bytes=input_bytes,
        records_seen=outcome.records_seen if outcome is not None else 0,
        records_emitted=outcome.records_emitted if outcome is not None else 0,
        skipped_records=outcome.skipped_records if outcome is not None else 0,
        malformed_records=outcome.malformed_records if outcome is not None else 0,
        chunk_count=len(chunks),
    )
    return [entry for entry in (admission, parser) if entry is not None]


def _parse_source_files(config: Config, source, *, on_parsed=None):
    """Yield each file's chunks for one source, from its frozen membership when a build plan exists."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    paths = (
        snapshot_store.planned_source_paths(config.repo_root, source.name)
        if snapshot_store is not None
        else discovery.paths_for_source(config, source)
    )
    for path in paths:
        parsed, outcome = build_source.parse_source_path(source, path, config.repo_root)
        if on_parsed is not None:
            on_parsed(source, path, outcome, parsed)
        yield parsed


def doc_frontmatter(config: Config, source_path: str | None, cache: dict) -> tuple[dict, str]:
    """Frontmatter facet keys + the raw file head for a source doc, cached per
    path. Returns `(frontmatter_dict, head_text)`. Reads only the file head
    (frontmatter and any supersession/update marker sit near the top) and never
    raises — a missing/unreadable file yields `({}, '')` so both facet and
    corpus_date resolution fall through. The head is returned (not just the
    parsed dict) so the corpus_date body-marker tier can scan it without a
    second disk read.
    """
    if not source_path:
        return {}, ''
    if source_path in cache:
        return cache[source_path]
    from daecore.retrieval import facet_classifier as _fc
    fm: dict = {}
    head = ''
    try:
        source = build_source.source_path_to_abs(config, source_path)
        snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
        if snapshot_store is not None:
            source = snapshot_store.snapshot_for(config.repo_root, source)
            if source is None:
                raise OSError('source is absent from the frozen input plan')
        with open_checked_regular(source, root=None if snapshot_store is not None else config.repo_root) as fd:
            # Four bytes per UTF-8 character cover the former text prefix,
            # without rejecting large regular documents or following an alias.
            head = os.read(fd, min(os.fstat(fd).st_size, 4 * 4096)).decode('utf-8', errors='replace')
            head = head.replace('\r\n', '\n').replace('\r', '\n')[:4096]
        fm = _fc.parse_frontmatter(head)
    except OSError:
        fm, head = {}, ''
    cache[source_path] = (fm, head)
    return fm, head
