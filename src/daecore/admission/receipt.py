"""The receipt of one discovery pass: every eligible file is taken, unless its text cannot be extracted.

Discovery takes what the eligibility rules take. The only refusal left is a native document (a PDF, an
office file) whose text cannot be extracted: it is kept out with the extraction's reason, and its
fingerprint stays in the inventory so an unchanged file is not read again.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from daecore.admission.discovery import (
    _fallback_ignore_rules,
    consider_discovery_file,
    discover_candidates_with_report,
)
from daecore.admission.report import AdmissionReport, FileVerdict
from daecore.admission.snapshot import AdmissionInputs, snapshot_admission_inputs
from daecore.eligibility import ExcludedPath
from daecore.filesystem_walk import resolved_logical_path
from daecore.ignore_policy import WorkspaceIgnore

# The reason a discovered file is taken: discovery takes every eligible file.
ELIGIBLE_REASON = 'eligible'


def _receipt(root: Path, inputs: AdmissionInputs, walker_excluded: Iterable[ExcludedPath]) -> AdmissionReport:
    """Take every captured file; refuse a native document whose text could not be extracted."""
    admitted, rejected = [], []
    for candidate in inputs.candidates:
        if candidate.extraction_failure is not None:
            rejected.append(FileVerdict(candidate.rel_path, 'reject', 'extraction', candidate.extraction_failure))
        else:
            admitted.append(FileVerdict(candidate.rel_path, 'admit', 'eligible', ELIGIBLE_REASON,
                                        discovered_by='cascade'))
    return AdmissionReport(
        root=root,
        admitted=tuple(sorted(admitted, key=lambda verdict: verdict.rel_path)),
        rejected=tuple(sorted(rejected, key=lambda verdict: verdict.rel_path)),
        walker_excluded=tuple(walker_excluded),
        discovery_inventory=inputs.inventory,
        content_snapshot_store=inputs.content_store,
    )


def receipt_for_workspace(
    root: Path,
    *,
    extra_skip_dirs: tuple[str, ...] = (),
    capture_content_snapshot: bool = False,
    ignore_rules: WorkspaceIgnore | None = None,
    policy_hash: str | None = None,
) -> AdmissionReport:
    """Walk ``root``, capture what the walk takes, and return the pass's receipt.

    `capture_content_snapshot` is reserved for authoritative build resolves. It
    writes every captured file to a short-lived disk store, so parsing and
    document date resolution consume the exact bytes the inventory hashed.
    Read-only discovery and daemon or watcher resolves leave it False and
    retain no copy.

    `ignore_rules` is the composed, compiled ignore policy and `policy_hash`
    its canonical identity (`resolve_workspace_policy`). A direct caller that
    passes neither gets the repository's own ignore files with the packaged
    noise defaults on top, and no policy identity.
    """
    root = resolved_logical_path(root)
    rules = ignore_rules if ignore_rules is not None else _fallback_ignore_rules(root)
    candidates, walker_excluded, traversal = discover_candidates_with_report(
        root, extra_skip_dirs=extra_skip_dirs, ignore_rules=rules,
    )
    inputs = snapshot_admission_inputs(
        root,
        candidates,
        capture_content_snapshot=capture_content_snapshot,
        policy_hash=policy_hash,
        ignore_files=rules.ignore_files(),
    )
    inputs = inputs._replace(inventory=replace(
        inputs.inventory,
        complete=inputs.inventory.complete and traversal.complete,
        error=inputs.inventory.error or traversal.error,
        directories_seen=traversal.directories_seen,
        files_seen=traversal.files_seen,
    ))
    return _receipt(root, inputs, walker_excluded)


def receipt_for_file(
    root: Path,
    path: Path,
    *,
    extra_skip_dirs: tuple[str, ...] = (),
    ignore_rules: WorkspaceIgnore | None = None,
    policy_hash: str | None = None,
) -> AdmissionReport:
    """The receipt of one filesystem event: ``path`` alone, under the walk's rules, with no listing."""
    root = resolved_logical_path(root)
    rules = ignore_rules if ignore_rules is not None else _fallback_ignore_rules(root)
    candidate, exclusion = consider_discovery_file(root, path, extra_skip_dirs=extra_skip_dirs, ignore_rules=rules)
    # One file's check reads only the ignore files on its path; the workspace
    # receipt keeps the full walk's list.
    inputs = snapshot_admission_inputs(
        root,
        [] if candidate is None else [candidate],
        capture_content_snapshot=False,
        policy_hash=policy_hash,
    )
    return _receipt(root, inputs, [] if exclusion is None else [exclusion])


__all__ = ['ELIGIBLE_REASON', 'receipt_for_file', 'receipt_for_workspace']
