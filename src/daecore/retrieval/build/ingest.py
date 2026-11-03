"""Chunks collected from parsed sources, and admission reconciliation for a single file."""
from __future__ import annotations

import dataclasses
from pathlib import Path

from daecore import input_budget
from daecore.config import Config
from daecore.retrieval.build import discovery
from daecore.retrieval.build import source as build_source
from daecore.retrieval.workspace_admission import WorkspaceAdmission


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
    # The frozen copies are indexed; live edits since resolution are drift
    # that publication notes and the next sync indexes.
    discovery.validated_source_snapshots(config)
    source_overrides = (
        snapshot_store.source_mapping(config.repo_root)
        if snapshot_store is not None
        else None
    )
    retained = 0
    with source_text_overrides(
        source_overrides, extraction_session=snapshot_store.extraction_session if snapshot_store is not None else None,
    ):
        for source in config.sources:
            for parsed in _parse_source_files(config, source, on_parsed=on_parsed):
                retained += sum(len((chunk.get('content') or '').encode('utf-8')) for chunk in parsed)
                if retained > input_budget.RETAINED_OUTPUT_BYTES:
                    raise input_budget.InputBudgetExceeded(
                        f'{config.repo_root}: retained chunk text budget exhausted')
                raw.extend(parsed)
    return raw


def reconcile_discovered_admission(
    config: Config,
    source_path: str,
    *,
    present: bool,
) -> Config:
    """Re-admit one discovery-owned path without enumerating its workspace.

    The file is judged under the policy the build pinned on ``config``, by the
    same `WorkspaceAdmission` a full sweep runs; any other rules would stamp
    another inventory identity and read as spurious policy drift.
    """

    previous_report = getattr(config, "admission_report", None)
    previous_inventory = getattr(previous_report, "discovery_inventory", None)
    if previous_report is None or previous_inventory is None:
        raise discovery.DiscoveryInputsChangedError(
            "discovery-owned bytes have no admission receipt; retry the build"
        )

    policy = WorkspaceAdmission.of(config)
    # An embedder without qualified bands is a permanent configuration fault;
    # it must not be relabelled as a transient build retry below.
    policy.bands()
    # Refuse a receipt decided under another policy before any model loads.
    drifted = discovery.admission_identity_drift(previous_report, config.embedder_model)
    if drifted:
        raise discovery.DiscoveryPolicyDriftError(drifted)
    try:
        current_report = policy.classify_file(Path(config.repo_root) / source_path)
    except Exception as exc:
        raise discovery.DiscoveryInputsChangedError(
            f"discovery-owned file {source_path!r} could not be re-admitted; "
            "retry the build"
        ) from exc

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
