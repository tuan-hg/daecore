"""Capture the exact bytes a discovery pass takes.

One sequential read of each candidate yields its fingerprint and, for a build,
the parser's copy, so a receipt and the build cannot describe different
versions of a file. A native document is extracted once here, so one whose
text cannot be extracted is refused with its reason before any build reads it.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from itertools import islice
from pathlib import Path
from typing import NamedTuple

from daecore import exception_text, source_capture
from daecore.admission.discovery import (
    Candidate,
    CandidateFingerprint,
    DiscoveryContentSnapshotStore,
    DiscoveryInventory,
)
from daecore.cpu_capacity import available_cpu_count
from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES
from daecore.file_read import FileChangedError
from daecore.input_budget import CaptureBudget, DocumentLimitExceeded, document_input_limit

_SNAPSHOT_PARALLEL_MIN_FILES = 32
_SNAPSHOT_MAX_WORKERS = 8
_SNAPSHOT_TASK_WINDOW = 256


class AdmissionInputs(NamedTuple):
    """What one capture froze: the candidates, their receipt and any parser copies."""

    candidates: list[Candidate]
    inventory: DiscoveryInventory
    content_store: DiscoveryContentSnapshotStore | None


def _snapshot_candidate(candidate: Candidate, destination: Path | None, root: Path, budget, extraction) -> Candidate:
    """Fingerprint one candidate, and copy it for the parser when a build asked for copies."""
    if candidate.path.suffix.lower() in DOCUMENT_EXTRACTION_SUFFIXES:
        return _snapshot_extracted_candidate(candidate, destination, root, budget, extraction)
    with destination.open('xb') if destination is not None else nullcontext() as output:
        capture = source_capture.capture_source(candidate.path, root=root, budget=budget, destination=output)
    return replace(candidate, size_bytes=capture.size, snapshot_sha256=capture.sha256)


def _snapshot_extracted_candidate(candidate, destination, root, budget, extraction):
    with extraction.source_snapshot() if destination is None else nullcontext(destination) as destination:
        try:
            with destination.open('xb') as output:
                capture = source_capture.capture_source(candidate.path, root=root, budget=budget, destination=output,
                                         max_bytes=document_input_limit(candidate.path.suffix))
        except DocumentLimitExceeded as exc:
            # Inventories name an oversized document by its size; it is never read.
            capture = source_capture.capture_source(candidate.path, root=root, budget=budget)
            return _left_out(candidate, capture, exc.reason)
        try:
            extracted = extraction.extract(destination, suffix=candidate.path.suffix, sha256=capture.sha256)
        except DocumentLimitExceeded as exc:
            return _left_out(candidate, capture, exc.reason)
        if extracted.disposition != 'parsed':
            return _left_out(candidate, capture, extracted.reason)
        return replace(candidate, size_bytes=capture.size, snapshot_sha256=capture.sha256)


def _left_out(candidate, capture, reason):
    """Reject one document at extraction, keeping its fingerprint and a closing count."""
    logging.getLogger(__name__).warning(
        'document left out at extraction path=%s reason=%s', candidate.rel_path, reason,
        extra={'live_aggregate': 'documents left out at extraction',
               'live_aggregate_hint': 'per-file detail via `daecore sources`'},
    )
    return replace(candidate, size_bytes=capture.size, snapshot_sha256=capture.sha256, extraction_failure=reason)


def _snapshot_worker_count(candidate_count: int) -> int:
    """Bound file-read concurrency; small walks stay on the calling thread."""

    if candidate_count < _SNAPSHOT_PARALLEL_MIN_FILES:
        return 1
    return max(1, min(candidate_count, available_cpu_count(), _SNAPSHOT_MAX_WORKERS))


def _capture_snapshot_job(job):
    candidate, destination, root, budget, extraction = job
    try:
        try:
            snapshot = _snapshot_candidate(candidate, destination, root, budget, extraction)
        except FileChangedError:
            # A file saved while it was read gets one more read.
            if destination is not None:
                destination.unlink(missing_ok=True)
            snapshot = _snapshot_candidate(candidate, destination, root, budget, extraction)
        return candidate, destination, snapshot, None
    except OSError as exc:
        return candidate, destination, None, exc


def _snapshot_job_windows(
    candidates: Sequence[Candidate],
    content_store: DiscoveryContentSnapshotStore | None,
    root: Path,
    budget,
    extraction,
):
    iterator = iter(candidates)
    while batch := tuple(islice(iterator, _SNAPSHOT_TASK_WINDOW)):
        yield tuple(
            (
                candidate,
                (
                    content_store.destination_for(candidate.rel_path)
                    if content_store is not None
                    else None
                ),
                root,
                budget,
                extraction,
            )
            for candidate in batch
        )


class _CaptureReceipt:
    """What one capture froze so far, file by file."""

    def __init__(self, content_store: DiscoveryContentSnapshotStore | None) -> None:
        self._content_store = content_store
        self.snapshots: list[Candidate] = []
        self._fingerprints: list[CandidateFingerprint] = []
        self._complete = True
        self._error: str | None = None

    def record(self, candidate, destination, captured, exc) -> None:
        """Keep one job's outcome, and the parser copy only of a file the plan will parse."""
        if isinstance(exc, FileChangedError | FileNotFoundError):
            # Still changing or already removed: absent from this snapshot,
            # and the next sync indexes whatever the file becomes.
            if destination is not None:
                destination.unlink(missing_ok=True)
            return
        if exc is None:
            snapshot = captured
            assert snapshot is not None
        else:
            assert isinstance(exc, OSError)
            snapshot = candidate
            self._complete = False
            self._error = self._error or exception_text.type_name(exc)
        if destination is not None:
            # A document rejected at extraction is never parsed, so its
            # copy is dropped; its fingerprint below still binds the plan.
            if exc is not None or snapshot.extraction_failure is not None:
                destination.unlink(missing_ok=True)
            elif self._content_store is not None:
                assert snapshot.snapshot_sha256 is not None
                self._content_store.register(
                    candidate.rel_path,
                    destination,
                    snapshot.snapshot_sha256,
                    original_path=candidate.path,
                )
        self.snapshots.append(snapshot)
        if snapshot.snapshot_sha256 is not None:
            self._fingerprints.append(CandidateFingerprint(
                rel_path=snapshot.rel_path,
                sha256=snapshot.snapshot_sha256,
            ))

    def inventory(self, policy_hash, ignore_files) -> DiscoveryInventory:
        return DiscoveryInventory(
            candidates=tuple(sorted(self._fingerprints, key=lambda item: item.rel_path)),
            ignore_sha256=policy_hash,
            complete=self._complete,
            error=self._error,
            ignore_files=ignore_files,
        )


def _finish_capture(executor, extraction, content_store, primary: BaseException | None) -> None:
    """Stop the readers and the decoder without hiding a failure already in flight."""
    if executor is not None:
        executor.shutdown(wait=True, cancel_futures=primary is not None)
    try:
        if content_store is None:
            extraction.close()
        elif primary is not None:
            content_store.close()
        else:
            extraction.stop_worker()
    except Exception as cleanup:  # noqa: BLE001 - preserve the capture failure
        if primary is None:
            raise
        primary.add_note(f'document extraction cleanup failed: {cleanup}')


def snapshot_admission_inputs(
    root: Path,
    candidates: Sequence[Candidate],
    *,
    capture_content_snapshot: bool,
    policy_hash: str | None = None,
    ignore_files: tuple[tuple[str, bool, str | None], ...] = (),
) -> AdmissionInputs:
    """Freeze the exact bytes a discovery pass takes, and their inventory receipt.

    ``policy_hash`` is the canonical identity of the composed ignore patterns
    (recorded as the inventory's ``ignore_sha256``) and ``ignore_files`` the
    repository ignore files the walk read, so a later change to either is
    visible against this receipt.
    """
    content_store = (
        DiscoveryContentSnapshotStore()
        if capture_content_snapshot
        else None
    )
    budget = content_store.capture_budget if content_store is not None else CaptureBudget()
    from daecore.document_extraction.session import ExtractionSession

    extraction = content_store.extraction_session if content_store is not None else ExtractionSession()
    receipt = _CaptureReceipt(content_store)
    job_windows = _snapshot_job_windows(candidates, content_store, root, budget, extraction)
    workers = _snapshot_worker_count(len(candidates))
    executor = None if workers == 1 else ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="daecore-admission-read",
    )
    run_jobs = map if executor is None else executor.map
    primary: BaseException | None = None
    try:
        for window in job_windows:
            for result in run_jobs(_capture_snapshot_job, window):
                receipt.record(*result)
    except BaseException as exc:
        primary = exc
        raise
    finally:
        _finish_capture(executor, extraction, content_store, primary)
    return AdmissionInputs(receipt.snapshots, receipt.inventory(policy_hash, ignore_files), content_store)
