"""Capture the exact bytes admission judges.

One sequential read of each candidate yields its fingerprint, its samples and
the parser's copy, so a verdict and its receipt cannot describe different
versions of a file. The samples feed Stage 1's sniff and the semantic gates;
the raw readers serve callers that hold a candidate no capture has seen.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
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
from daecore.admission.prototypes import ADMISSION_SAMPLE_MAX_CHARS
from daecore.cpu_capacity import available_cpu_count
from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES
from daecore.file_read import FileChangedError
from daecore.input_budget import CaptureBudget, DocumentLimitExceeded, document_input_limit

# A file is sampled (not fully read) for the sniff -- a dump reveals its shape
# in the first window, and reading a 50 MB log to classify it is wasteful.
SNIFF_SAMPLE_BYTES: int = 64_000

# --- Shared Stage-2/Stage-3 admission-sample parameters --------------------
#
# Admission extracts a bounded SAMPLE for each Stage-1-UNSURE file. The sample
# is the document HEAD plus up to
# two INTERIOR windows: head-only sampling misreads TOC-headed /
# heterogeneous files (a README whose head is a link index; a source file whose
# head is a license banner) where the knowledge-vs-junk signal sits in the body.
# Stage 2 handles the common case without inference; only its abstentions incur
# one independent Stage-3 sample embedding.
#
# Admission is a file-classification path, separate from retrieval and reranker
# passage geometry. Samples first use a 2,048-character I/O envelope; the
# dedicated admission wrapper then enforces the independent exact 512-token
# content budget by selecting token-level head, middle, and tail regions. Both
# limits live in `prototypes`; the token geometry is part of the vector-cache
# key.
ADMISSION_SEMANTIC_SAMPLE_GEOMETRY = "head-half-middle-quarter-late-quarter-v3"
_SNAPSHOT_PARALLEL_MIN_FILES = 32
_SNAPSHOT_MAX_WORKERS = 8
_SNAPSHOT_TASK_WINDOW = 256


class AdmissionInputs(NamedTuple):
    """What one capture froze: the candidates, their receipt and any parser copies."""

    candidates: list[Candidate]
    inventory: DiscoveryInventory
    content_store: DiscoveryContentSnapshotStore | None


def _read_sample(path: Path, n_bytes: int, *, offset: int = 0) -> str | None:
    """Read up to `n_bytes` of `path` starting at byte `offset`, decoded UTF-8
    (errors replaced). None on IO error.

    `offset` defaults to 0 -- a plain head read, the Stage-1 dump-sniff's
    contract. The admission sampler (`read_admission_sample`) passes interior
    byte offsets to append body windows past the head. Seeking mid-file can
    split a multibyte char at the window boundary; `errors='replace'` turns that
    into a lone replacement char rather than a decode failure -- harmless for an
    embedding sample.
    """
    try:
        with open(path, 'rb') as f:
            if offset:
                f.seek(offset)
            raw = f.read(n_bytes)
    except OSError:
        return None
    return raw.decode('utf-8', errors='replace')


def _admission_windows(size: int, max_chars: int) -> dict[str, tuple[int, int]]:
    """Byte offsets and read lengths; decoding still uses a character envelope."""
    if size <= max_chars:
        return {'admission_head': (0, max_chars)}
    return {
        'admission_head': (0, max_chars // 2),
        'admission_mid': (size // 2, max_chars // 4),
        'admission_late': ((size * 3) // 4, max_chars // 4),
    }


def _assemble_admission_sample(parts: Iterable[str | None], max_chars: int) -> str | None:
    """Require the head, omit missing interiors, and cap the assembled text."""
    samples = iter(parts)
    head = next(samples)
    if head is None:
        return None
    return '\n[...]\n'.join([head, *(sample for sample in samples if sample)])[:max_chars]


def _snapshot_candidate(candidate: Candidate, destination: Path | None, root: Path, budget, extraction) -> Candidate:
    """Take samples and the parser copy from the one authorized capture."""
    if candidate.path.suffix.lower() in DOCUMENT_EXTRACTION_SUFFIXES:
        return _snapshot_extracted_candidate(candidate, destination, root, budget, extraction)

    max_chars = ADMISSION_SAMPLE_MAX_CHARS
    captured = {}

    def observe(block, position, size):
        windows = _admission_windows(size, max_chars)
        ranges = {'sniff': (0, min(size, SNIFF_SAMPLE_BYTES)),
                  **{name: (offset, min(size, offset + length))
                     for name, (offset, length) in windows.items()}}
        block_end = position + len(block)
        for name, (start, end) in ranges.items():
            overlap_start = max(start, position)
            overlap_end = min(end, block_end)
            if overlap_start < overlap_end:
                captured.setdefault(name, bytearray()).extend(
                    block[overlap_start - position:overlap_end - position]
                )

    with destination.open('xb') if destination is not None else nullcontext() as output:
        capture = source_capture.capture_source(candidate.path, root=root, budget=budget, destination=output, observe=observe)
    windows = _admission_windows(capture.size, max_chars)

    def _decode(name: str) -> str:
        return bytes(captured.get(name, b'')).decode('utf-8', errors='replace')

    sniff_sample = _decode('sniff')
    admission_sample = _assemble_admission_sample((_decode(name) for name in windows), max_chars)
    return replace(
        candidate,
        size_bytes=capture.size,
        snapshot_sha256=capture.sha256,
        snapshot_sniff_sample=sniff_sample,
        snapshot_admission_sample=admission_sample,
    )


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
        data = extracted.text.encode('utf-8')
        windows = _admission_windows(len(data), ADMISSION_SAMPLE_MAX_CHARS)
        sample = _assemble_admission_sample(
            (data[offset:offset + length].decode('utf-8', errors='replace')
             for offset, length in windows.values()), ADMISSION_SAMPLE_MAX_CHARS,
        )
        snapshot = replace(candidate, snapshot_sniff_sample=data[:SNIFF_SAMPLE_BYTES].decode('utf-8', errors='replace'),
                           snapshot_admission_sample=sample)
        if extracted.disposition != 'parsed':
            return _left_out(snapshot, capture, extracted.reason)
        return replace(snapshot, size_bytes=capture.size, snapshot_sha256=capture.sha256)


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
            snapshot = replace(candidate, snapshot_failed=True)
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
    except Exception as cleanup:  # noqa: BLE001 - preserve the admission failure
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
    """Freeze the exact bytes used by admission and their inventory receipt.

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


def candidate_admission_sample(candidate: Candidate) -> str | None:
    """The sample the semantic gates read; None when the candidate could not be captured."""
    if candidate.snapshot_failed:
        return None
    if candidate.snapshot_sha256 is not None:
        return candidate.snapshot_admission_sample
    return read_admission_sample(candidate.path)


def candidate_sniff_sample(candidate: Candidate) -> str | None:
    """The head Stage 1 reads; None when the candidate could not be captured."""
    if candidate.snapshot_failed:
        return None
    if candidate.snapshot_sha256 is not None:
        return candidate.snapshot_sniff_sample
    return _read_sample(candidate.path, SNIFF_SAMPLE_BYTES)


def read_admission_sample(path: Path) -> str | None:
    """Assemble the semantic admission sample: the document HEAD plus up to
    two INTERIOR windows, concatenated at the 2,048-character sampling
    envelope. The admission teacher separately compacts the result across its
    head, middle, and tail to 512 exact model tokens.

    None when stat or the head is unreadable; unavailable interior windows are
    omitted. The caller admits and flags an unreadable sample (fail-open).

    A small file (<= the char budget) is returned head-only (interior windows
    would just re-read the head). A larger file is sampled at the head (half the
    budget, the most signal-dense region) plus ~mid-file and ~three-quarters
    through (a quarter each), so a TOC / license-banner head cannot dominate the
    file-level vector -- the whole point of interior windows.
    """
    max_chars = ADMISSION_SAMPLE_MAX_CHARS
    try:
        size = path.stat().st_size
    except OSError:
        return None
    return _assemble_admission_sample(
        (_read_sample(path, length, offset=offset)
         for offset, length in _admission_windows(size, max_chars).values()),
        max_chars,
    )
