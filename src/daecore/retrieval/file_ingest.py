"""The ingestion step: one eligible file in, its passages and its ledger row brought up to the file as it is now.

The step looks at the file, reads it through the checked reader, and decides by the cause of what happened. A
file whose bytes give passages is indexed; one whose stored passages came from the same bytes under the same
reader, lane and parser options is confirmed without being parsed. A file whose own property stops the read
(over a limit, unsupported, malformed, nothing to index, content not on this device) is left out and its
passages are withdrawn. A failure of the moment (a deadline, the decoder's memory, a crash, a locked or changing
file, an error nobody typed, the embedding model's error in a file's input) records an attempt and keeps the last
good passages; two crashes of fresh decoders on the same bytes leave the file out. A budget the whole operation
shares stops it, and so does, once the file is read, an error of the index, of the system or of the embedding
model itself. A file that is gone, or is now a folder, is withdrawn. Passages, document, withdrawal handoff and
ledger row change in one transaction. In a build's run the model embeds one file on the run's model thread while
the writer commits the file before it, so that file's write waits until the next file's model work starts.
``read_document`` reads a file the same way for a proof that needs its text now, and writes nothing.
"""
from __future__ import annotations

import stat
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

from daecore import file_probe
from daecore.document_extraction.level import reading_paused
from daecore.document_extraction.result import DecoderCrashed
from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES
from daecore.exception_text import type_name
from daecore.file_read import FileChangedError, ReadFailed
from daecore.inference.failures import INPUT, classify_fault
from daecore.input_budget import DocumentLimitExceeded, InputBudgetExceeded
from daecore.retrieval import file_passages, packed_files
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.build import source as build_source
from daecore.retrieval.corpus_date import GitState
from daecore.retrieval.document_projection import CorpusPass
from daecore.retrieval.ingest_governor import DOCUMENT_WORKERS
from daecore.source_capture import (
    SourceTooLarge,
    capture_source,
    content_locality,
    file_identity,
    input_limit,
    size_refusal,
)
from daecore.stage_timings import stage
from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable
from daecore.storage.index import file_ledger
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError
from daecore.storage.index.file_ledger import LedgerFile
from daecore.storage.index.generations import (
    BuildPriorityFenceError,
    GenerationLeaseHeldError,
    GenerationSnapshotChangedError,
    IndexIntegrityError,
    PointerDurabilityError,
)
from daecore.storage.index.key import IndexKeyUnavailable
from daecore.time_utils import utc_now

# Causes that say nothing about the file itself: its last good passages stay and it is read again later, at once
# after a watched edit's first failure. A failure nobody typed is one too, recorded as ``unknown:`` and its type, and
# so is the embedding model's error in the file's input (``EMBEDDING_INPUT``); both wait the whole retry schedule.
MOMENT_CAUSES = frozenset({
    'time_limit', 'memory_limit', 'input_changed', 'input_unreadable',
    'decoder_crash', 'decoder_reply', 'decoder_start', 'decoder_failure',
})
EMBEDDING_INPUT = 'embedding_input'


class _PublicationRefused(RuntimeError):
    """A file cannot become visible under the approval that started the operation."""


# Once a file is read, these are failures of the whole operation, never of the file: the index's own database (a
# deadline included), its contracts and key, its generations' lifecycle, and the system's.
_OPERATION_FAILURES = (OSError, *DB_ERRORS, _PublicationRefused, EncryptedDbUnavailable, IndexKeyUnavailable, SchemaMismatchError,
                       EmbedderMismatchError, IndexIntegrityError, GenerationLeaseHeldError,
                       GenerationSnapshotChangedError, BuildPriorityFenceError, PointerDurabilityError)
# Crashes of fresh decoders on the same bytes under the same reader that leave a file out.
CRASHES_TO_LEAVE_OUT = 2
# A file that keeps failing is read again after waits that double from one sweep interval up to a day.
FIRST_RETRY = timedelta(minutes=15)
LONGEST_RETRY = timedelta(days=1)
# Limit only the extra work in flight. Larger files still take their ordinary turn.
_PREPARE_BYTES = 256 * 1024

Embed = Callable[[list[dict]], dict[str, bytes]]


@dataclass(frozen=True)
class IngestResult:
    """What the step did (``indexed``, ``reused``, ``left_out``, ``attempt``, ``waiting`` or ``withdrawn``), the row it left,
    and the cause behind a failure or a refusal."""

    action: str
    row: LedgerFile | None
    cause: str | None = None


def is_moment(cause: str | None) -> bool:
    """Whether a cause belongs to the moment rather than to the file."""
    return cause is not None and (cause in MOMENT_CAUSES or cause == EMBEDDING_INPUT or cause.startswith('unknown:'))


def _failure_cause(exc: Exception, *, after_read: bool = False, from_embedder: bool = False) -> str | None:
    """The cause a failure in the ingestion step records against its file, or None when it stops the operation.

    A budget the whole operation shares, or the disk reserve, is the operation's. So, once the file is read
    (``after_read``), is an error of the index or of the system, and any failure of the embedding model
    (``from_embedder``) other than the error in its input it gives as its own kind. Every other failure, such as an
    error of the step's own code on this file, is the file's: its typed cause, or ``unknown:`` and its type.
    """
    if isinstance(exc, InputBudgetExceeded):
        return None
    if from_embedder:
        return EMBEDDING_INPUT if classify_fault(exc) == INPUT else None
    if after_read and isinstance(exc, _OPERATION_FAILURES):
        return None
    return getattr(exc, 'cause', None) or f'unknown:{type_name(exc)}'


def retry_wait(count: int) -> timedelta:
    """The wait before the next read of a file whose last ``count`` attempts failed."""
    # The exponent is bounded so the product stays a valid time after any number of failures.
    return min(FIRST_RETRY * 2 ** min(count - 1, 16), LONGEST_RETRY)


@dataclass(frozen=True)
class _Prepared:
    """One checked text copy. Only parsing and packing may run off the writer."""

    identity: tuple
    captured: tuple
    read: Future | None


def _identity(path, source, info, geometry, included):
    return (path, file_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            source, included, geometry.counter.identity, geometry.max_total_tokens)


def _read_copy(copy, capture, source, key, workspace_id, geometry, reader_identity, included):
    return packed_files.read_file(
        packed_files.reader_for(source, key), copy, size=capture.size, sha256=capture.sha256, source=source,
        source_path=key, workspace_id=workspace_id, geometry=geometry, reader_identity=reader_identity,
        operator_included=included)


class _Stopped(Exception):
    """Model work given up between batches because the operation is stopping."""


@dataclass(frozen=True)
class _ModelWork:
    """One file's model batches on the run's model thread."""

    future: Future
    stop: threading.Event

    def result(self) -> dict[str, bytes]:
        # Short waits let an interrupt reach the writer between them, as it did between batches when the model
        # ran on the writer: a lock wait without a timeout ignores Ctrl-C on Windows.
        while not self.future.done():
            wait((self.future,), timeout=0.2)
        return self.future.result()

    def abandon(self) -> None:
        """Stop at the next batch and wait, so no model work outlives the failure that stops the operation."""
        self.stop.set()
        wait((self.future,))


class FileRun:
    """One workspace's file reads share repository dates, a text input copy and a bounded decoder session.

    A build's drain sets ``defer_writes``: then the model embeds each file on the run's model thread while the
    writer commits the file before it, and the file's own write waits in the run's one pending slot until the next
    file's model work has started or another write comes first.
    """

    def __init__(self, workspace_id: str, *, git_state=None, before_publish: Callable[[LedgerFile | None], None] | None = None,
                 leased_model: tuple[str, Path] | None = None):
        from daecore.document_extraction.session import ExtractionSession

        self.workspace_id = workspace_id
        self.before_publish = before_publish
        self._resources = ExitStack()
        self.git_state = git_state if git_state is not None else self._resources.enter_context(closing(GitState()))
        self.decoder = ExtractionSession(on_close=self._resources.close)
        self._text_copy: Path | None = None
        self._leased_model = leased_model
        self._worker: ThreadPoolExecutor | None = None
        self._prepared: _Prepared | None = None
        self.defer_writes = False
        self._model: ThreadPoolExecutor | None = None
        self._pending: PendingWrite | None = None

    def prepare_text(self, config, source, path, key, geometry, ignore_rules):
        """Use the run's copy after the current file has finished reading it, including its dates."""
        if self._prepared is not None or path.suffix.lower() in DOCUMENT_EXTRACTION_SUFFIXES:
            return
        reader = packed_files.reader_for(source, key)
        if reader.decoded or reader.records:
            return
        try:
            info = file_probe.path_stat(path)
        except OSError:
            return
        if (info is None or not stat.S_ISREG(info.st_mode) or not file_identity(info)
                or content_locality(info) != 'local' or info.st_size > _PREPARE_BYTES):
            return
        included = _operator_included(config, source, key, ignore_rules)
        identity = _identity(path, source, info, geometry, included)
        limit = min(input_limit(path) or _PREPARE_BYTES, _PREPARE_BYTES)
        with _captured(path, config.repo_root, info, workspace_id=config.workspace_id, run=self,
                       need_bytes=True, max_bytes=limit) as captured:
            capture, copy, failure = captured
            if isinstance(failure, SourceTooLarge):
                return
            read = None
            if capture is not None:
                stamp = capture.stamp
                if stamp is None or (stamp.identity, stamp.size, stamp.mtime_ns) != (
                        file_identity(info), info.st_size, info.st_mtime_ns):
                    return
                if self._worker is None:
                    self._worker = self._resources.enter_context(
                        ThreadPoolExecutor(max_workers=1, thread_name_prefix='daecore-pack'))
                built = ledger_rows.built_under(source, key, operator_included=included)
                read = self._worker.submit(copy_context().run, _read_copy, copy, capture, source, key,
                                           self.workspace_id, geometry, built['stored_reader'], included)
            self._prepared = _Prepared(identity, captured, read)

    def prepared_text(self, path, source, info, geometry, included):
        prepared, self._prepared = self._prepared, None
        if prepared is not None:
            if prepared.identity == _identity(path, source, info, geometry, included):
                return prepared
            # A replaced or newly excluded file cannot supply the next turn.
            # Finish any use of its copy before that copy can be overwritten.
            if prepared.read is not None:
                wait((prepared.read,))
        return None

    def embedder_bundle(self, model_id: str) -> Path:
        """Claim the model once per pass. Recheck its registered files for every read."""
        from daecore.inference import passage_geometry

        if self._leased_model is not None and self._leased_model[0] == model_id:
            ready = passage_geometry.resolve_staged_embedder_bundle(model_id)
            if ready is not None and ready == self._leased_model[1]:
                return ready
        bundle = passage_geometry.stage_embedder_bundle(model_id)
        self._leased_model = model_id, bundle
        return bundle

    def text_copy(self) -> Path:
        """The private file this run's text files are copied into, one file at a time."""
        if self._text_copy is None:
            from daecore.operation_files import WorkArea
            from daecore.paths import home

            work = self._resources.enter_context(WorkArea(home()).allocate(
                'parser-input', reason='parser input copy is no longer in use'))
            self._text_copy = work.payload
        return self._text_copy

    def embed_later(self, embedding: _Embedding, chunks: list[dict]) -> _ModelWork | None:
        """Start the model batches for ``chunks`` on the run's model thread, under a copy of this thread's context;
        None when there are none."""
        if not chunks:
            return None
        if self._model is None:
            self._model = self._resources.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix='daecore-embed'))
        stop = threading.Event()

        def between_batches() -> None:
            if stop.is_set():
                raise _Stopped

        return _ModelWork(self._model.submit(copy_context().run, embedding.compute, chunks,
                                             between_batches=between_batches), stop)

    def brings_any(self, chunks: list[dict]) -> bool:
        """Whether the file whose write is pending brings the exact text of any of these passages: a lookup made
        before that write commits would miss it."""
        pending = self._pending
        return pending is not None and any(chunk['content'] in pending.texts for chunk in chunks)

    def hold(self, pending: PendingWrite) -> None:
        if self._pending is not None:
            raise AssertionError('a file run holds one pending write')
        self._pending = pending

    def pending_write(self, result: IngestResult) -> PendingWrite | None:
        """The pending write that ``result`` describes, or None when that file's write is done."""
        pending = self._pending
        return pending if pending is not None and pending.result is result else None

    def write_pending(self) -> None:
        """Commit the pending file, if any, in its own transaction, and report its outcome."""
        pending, self._pending = self._pending, None
        if pending is not None:
            pending.commit()

    def end_pending(self, stopping: BaseException, *, write: bool) -> None:
        """Settle the pending file while ``stopping`` ends the turns: commit it when ``write``, keeping ``stopping``
        as the error raised, or drop it, so it is read again."""
        pending, self._pending = self._pending, None
        if pending is None or not write:
            return
        try:
            pending.commit()
        except Exception as failure:  # noqa: BLE001 - the error that stopped the turns stays the one raised
            stopping.add_note(f'Committing the file waiting to be written also raised {type_name(failure)}')

    def next_pass(self) -> None:
        """Refresh the repository dates and text copy for the workspace's next drain pass."""
        if self._pending is not None:
            raise AssertionError('a pending file write outlived its drain')
        self._resources.close()
        self._text_copy = None
        self._leased_model = None
        self._worker = self._prepared = self._model = None
        self.git_state = self._resources.enter_context(closing(GitState()))

    def __enter__(self):
        self.decoder.__enter__()
        return self

    def __exit__(self, *exc):
        leftover, self._pending = self._pending, None
        # The session preserves the primary failure if its worker also fails to stop.
        suppressed = self.decoder.__exit__(*exc)
        if leftover is not None and exc[0] is None:
            raise AssertionError('a file write was left pending when its run ended')
        return suppressed


def _operator_included(config, source, key, rules):
    if source is None or source.origin != 'discovered':
        return False
    if rules is None:
        if not config.ignore_patterns:
            return False
        from daecore.ignore_policy import WorkspaceIgnore

        rules = WorkspaceIgnore(config.repo_root, config.ignore_patterns)
    return rules.operator_includes(key)


def ingest_file(config, source, path, *, conn, embed: Embed, now: datetime | None = None,
                history=None, run: FileRun | None = None, checked_geometry=None, watched_edit=False,
                ignore_rules=None, prepare_next=None) -> IngestResult:
    """Bring one file's ledger row and passages up to the file as it is now.

    ``source`` is the declaration or discovered source that owns the file, or None when no lane takes it any
    more, and its row and passages are withdrawn. ``conn`` is an open connection to the index being written,
    and ``embed`` turns new passages into vectors by passage id. ``history``, a connection to the generation
    before it, gives the file's first-seen revisions and dates when ``conn`` holds none for the file, as in a
    build that started empty. ``run`` is what a caller reading many files shares across them; without it the
    file reads its repository and makes its copy itself. In a run that defers writes, a file read for storage
    is written once the next file's model work has started, or before any other write: its result describes
    that write, and ``FileRun.pending_write`` gives it until then. The caller serializes work on one path; the
    step observes the present, so a late delete hint for a file that has since been recreated ingests the new
    file. A budget the whole operation shares and the disk reserve stop the operation, and so, once the file is
    read, do an error of the index or of the system and any failure of the embedding model other than an error in
    its input; every other failure is the file's. The served writer may pass the geometry it has already checked
    for this connection under the current generation lease.
    """
    from daecore.inference.passage_geometry import passage_geometry_for_config

    if not config.workspace_id:
        raise ValueError('the ingestion step needs a workspace id')
    path = Path(path)
    geometry = checked_geometry
    if geometry is None:
        bundle = run.embedder_bundle(str(config.embedder_model)) if run is not None else None
        geometry = passage_geometry_for_config(config, embedder_bundle_path=bundle)
        file_passages.check_index_contracts(conn, geometry)
    step = _Step(conn, config, source, build_source.normalize_source_path(path, config.repo_root),
                 now or utc_now(), history=history, run=run, watched_edit=watched_edit, ignore_rules=ignore_rules)
    if source is None:
        return step.withdraw()
    try:
        info = file_probe.path_stat(path)
    except OSError:
        return step.attempt('input_unreadable')
    if info is None or not stat.S_ISREG(info.st_mode):
        return step.withdraw()
    step.observe(info)
    if step.observed['observed_locality'] == 'nonlocal':
        # Reading it would download it: left out on what was observed, and never opened.
        return step.leave_out('not_local', 'the file content is not on this device', fingerprint=None)
    # A queued new file cannot reuse an earlier verdict. A file of a different size cannot have the
    # same bytes. Both can still be decided from the input-size limit before opening a private copy.
    can_confirm = step.row and step.row.verdict_fingerprint and step.row.verdict_size == info.st_size
    need_bytes = can_confirm or not decoder_wait(source, step.key)
    ready = run.prepared_text(path, source, info, geometry, step.operator_included) if run else None
    with (nullcontext(ready.captured) if ready else _captured(
            path, config.repo_root, info, workspace_id=config.workspace_id, run=run,
            need_bytes=need_bytes)) as (capture, copy, failure):
        if isinstance(failure, SourceTooLarge):
            step.observe(failure.info)
            return step.leave_out(failure.cause, failure.reason, fingerprint=None)
        if failure is not None:
            if decoder_wait(source, step.key):
                # The copy only looked for unchanged bytes. While reading is paused the file waits, unrecorded.
                return step.wait()
            return step.attempt('input_changed' if isinstance(failure, FileChangedError) else 'input_unreadable')
        if capture is None:
            return step.wait()
        if step.reusable(capture):
            return step.confirm(capture)
        if decoder_wait(source, step.key):
            return step.wait()
        # The reader and the document's dates read the one copy, whose stamp is the read of the file itself.
        step.capture = capture
        return step.read_packed(copy, geometry=geometry, embed=embed, prepared=ready.read if ready else None,
                                prepare_next=prepare_next)


def decoder_wait(source, key):
    return packed_files.reader_for(source, key).decoded and reading_paused()


def read_document(config, source, path, *, corpus, run=None, date_cache=None, ignore_rules=None):
    """The document one eligible file gives as it is now, read once through the checked reader as the ingestion step
    reads it, with nothing written; None when it gives none.

    A file that is gone or is not a file gives none, as does one the step leaves out unread (its content is not on
    this device, or it is over its format's limit) or leaves out for a property of its own bytes. A read that fails for
    a reason of the moment raises the reader's own error, or ``ReadFailed`` when the read names only a cause.
    A caller reading many files shares the ``corpus`` projection, the workspace's run and its date cache.
    """
    path = Path(path)
    key = build_source.normalize_source_path(path, config.repo_root)
    info = file_probe.path_stat(path)
    if info is None or not stat.S_ISREG(info.st_mode) or content_locality(info) == 'nonlocal':
        return None
    workspace_id = str(config.workspace_id)
    with _captured(path, config.repo_root, info, workspace_id=workspace_id, run=run,
                   need_bytes=not decoder_wait(source, key)) as (capture, copy, failure):
        if isinstance(failure, SourceTooLarge):
            return None
        if failure is not None:
            raise failure
        reader = packed_files.reader_for(source, key)
        if capture is None:
            raise ReadFailed('decoder_level')
        reader_id = ledger_rows.reader_identity(source, key) if reader.decoded else None
        try:
            read = packed_files.read_file(reader, copy, size=capture.size,
                                          sha256=capture.sha256, source=source, source_path=key,
                                          workspace_id=workspace_id, reader_identity=reader_id,
                                          operator_included=_operator_included(config, source, key, ignore_rules))
        except DocumentLimitExceeded as exc:
            # The step leaves a file out over its own limit, and reads it again after a limit of the moment.
            if is_moment(exc.cause):
                raise ReadFailed(exc.cause) from exc
            return None
        if read.outcome.disposition != 'parsed':
            return None
        return packed_files.file_document(config, source, read, corpus=corpus, workspace_id=workspace_id,
                                          source_path=key, git_state=run.git_state if run else None, date_cache=date_cache,
                                          captured=copy)


@contextmanager
def _captured(path: Path, root: Path, info, *, workspace_id: str, run: FileRun | None, need_bytes, max_bytes=None):
    """The file read once into a private copy: that read's capture and the copy, or the failure that stopped it.

    A file that changes while it is read is read once more. A text file in a run takes the run's copy in turn,
    since its reader is done with the copy before the next file is read; a document a decoder reads gets a copy of
    its own, which a decoder that failed to stop keeps until it stops.
    """
    from daecore.document_extraction import decoder_copy

    if run is not None and run.workspace_id != workspace_id:
        raise ValueError('a file run belongs to a different workspace')
    if refusal := size_refusal(path, info):
        yield None, None, refusal
        return
    if not need_bytes:
        yield None, None, None
        return
    shared = run is not None and path.suffix.lower() not in DOCUMENT_EXTRACTION_SUFFIXES
    with nullcontext(run.text_copy()) if shared else decoder_copy(run.decoder if run else None) as copy:
        capture = failure = None
        for mode in ('wb', 'wb') if shared else ('xb', 'wb'):
            try:
                with copy.open(mode) as target:
                    capture = capture_source(path, root=root, destination=target, max_bytes=max_bytes)
                failure = None
                break
            except FileChangedError as exc:
                failure = exc
            except (SourceTooLarge, OSError) as exc:
                failure = exc
                break
        yield capture, copy, failure


def _no_vectors(chunks: list[dict]) -> dict[str, bytes]:
    if chunks:
        raise AssertionError('a withdrawal embeds nothing')
    return {}


def _withdrawal(conn, workspace_id: str, key: str) -> file_passages.PassageChange:
    """The change that removes every passage the file has in the index."""
    return file_passages.plan_change(conn, workspace_id=workspace_id, source_path=key, passages=[],
                                     document=None, embed=_no_vectors)


class _Embedding:
    """The embedding call one run of the step makes, keeping the exception the model raised, so the step can tell
    the model's failure from one of its own code.

    A build's ``embed`` lends the earlier generation's vectors (``lend``, on the writer's thread) before the model
    computes the rest (``compute``); any other ``embed`` lends nothing and computes in one call.
    """

    def __init__(self, embed: Embed):
        self._embed = embed
        self.failure: Exception | None = None

    def __call__(self, chunks: list[dict]) -> dict[str, bytes]:
        return self._recorded(self._embed, chunks)

    def lend(self, chunks: list[dict]) -> tuple[dict[str, bytes], list[dict]]:
        lend = getattr(self._embed, 'lend', None)
        if lend is None or not chunks:
            return {}, chunks
        return self._recorded(lend, chunks)

    def compute(self, chunks: list[dict], *, between_batches: Callable[[], None]) -> dict[str, bytes]:
        compute = getattr(self._embed, 'compute', None)
        if compute is None:
            between_batches()
            return self._recorded(self._embed, chunks)
        return self._recorded(compute, chunks, between_batches=between_batches)

    def _recorded(self, call, *args, **kwargs):
        try:
            return call(*args, **kwargs)
        except _Stopped:
            raise
        except Exception as exc:  # noqa: BLE001 - kept for the step to classify, and raised again unchanged
            self.failure = exc
            raise


@dataclass
class PendingWrite:
    """A file whose passages and row are ready, waiting for their transaction until the next file's model work has
    started. ``texts`` are the exact texts of the passages it inserts."""

    step: _Step
    row: LedgerFile
    change: file_passages.PassageChange
    result: IngestResult
    fingerprint: str
    texts: frozenset[str]
    reports: list[Callable[[IngestResult], None]] = field(default_factory=list)

    def when_written(self, report: Callable[[IngestResult], None]) -> None:
        """Give ``report`` the file's result once it is written: an attempt when its write failed for the file."""
        self.reports.append(report)

    def commit(self) -> IngestResult:
        """Write the file in its own transaction. A failure the file owns records its attempt, as if it had been
        written at once; any other failure stops the operation."""
        def write(_embedding: Embed) -> IngestResult:
            self.step._write(self.row, self.change)
            return self.result

        result = self.step._settled(write, fingerprint=self.fingerprint)
        for report in self.reports:
            report(result)
        return result


class _Step:
    """One run of the step over one path: the row the ledger held, and the file as it was observed."""

    def __init__(self, conn, config, source, key: str, now: datetime, *, history=None, run: FileRun | None = None,
                 watched_edit=False, ignore_rules=None):
        self.run = run
        self.before_publish = run.before_publish if run is not None else None
        self.watched_edit = watched_edit
        self.conn, self.config, self.source, self.key, self.now = conn, config, source, key, now
        self.history, self.git_state = history, run.git_state if run is not None else None
        self.workspace_id = str(config.workspace_id)
        self.row = file_ledger.read_file(conn, self.workspace_id, key)
        self.operator_included = _operator_included(config, source, key, ignore_rules)
        self.built = ledger_rows.built_under(source, key, operator_included=self.operator_included) if source else {}
        self.reader = self.built.get('stored_reader')
        self.observed: dict = {}
        self.capture = None

    def observe(self, info) -> None:
        self.observed = {
            'observed_size': info.st_size, 'observed_mtime_ns': info.st_mtime_ns,
            'observed_identity': file_identity(info), 'observed_locality': content_locality(info),
            'observed_at': ledger_rows.ledger_time(self.now),
        }

    def reusable(self, capture) -> bool:
        """A refusal binds to bytes and reader. Stored passages also bind to the owner they were built under."""
        row = self.row
        if row is None:
            return False
        if row.verdict == 'left_out':
            return row.verdict_fingerprint == capture.sha256 and row.verdict_reader == self.reader
        if row.verdict != 'indexed':
            return False
        if any(getattr(row, name) != value for name, value in self.built.items()):
            return False
        return capture.sha256 == row.stored_fingerprint

    def confirm(self, capture) -> IngestResult:
        """Equal bytes under an equal reader: note the read and clear any attempt; the passages stay untouched."""
        lane, name = ledger_rows.lane_of(self.source)
        row = replace(self.row, **self.observed, **_NO_ATTEMPT, queued_at=None)
        if (row.lane, row.source_name) != (lane, name):
            row = replace(row, lane=lane, source_name=name, selected_as=None, selectors='[]')
        row = ledger_rows.stamped(row, capture.stamp)
        self._write(row)
        return IngestResult('reused', row)

    def wait(self) -> IngestResult:
        """Normally the sweep already owes this read. A rediscovered withdrawal or a direct read needs a mark."""
        row = self.row
        if row is None or row.pending != 'read':
            lane, name = ledger_rows.lane_of(self.source)
            row = row or LedgerFile(self.workspace_id, self.key, lane, name)
            row = replace(row, pending='read', queued_at=row.queued_at or ledger_rows.ledger_time(self.now))
            self._write(row)
        return IngestResult('waiting', row)

    def read_packed(self, copy: Path, *, geometry, embed: Embed, prepared, prepare_next) -> IngestResult:
        """Read the copy through the file's reader and store its packed passages with the file's verdict, or, when
        the read gave none to store, withdraw them under the verdict it gives. A copy that cannot be read now, or no
        longer holds the bytes the capture hashed, records an attempt and keeps the last good passages."""
        fingerprint = self.capture.sha256
        if self.run is not None and self.run.defer_writes:
            return self._read_packed_later(copy, geometry=geometry, embed=embed, prepared=prepared,
                                           prepare_next=prepare_next, fingerprint=fingerprint)

        def read_and_write(embedding: Embed) -> IngestResult:
            read, passages, document = self._projected(copy, geometry, prepared)

            def with_preparation(chunks):
                if chunks and prepare_next is not None:
                    prepare_next(geometry)
                return embedding(chunks)

            change = file_passages.plan_change(
                self.conn, workspace_id=self.workspace_id, source_path=self.key, passages=passages,
                document=document, embed=with_preparation,
            )
            row = self._read_row(read, change)
            self._write(row, change)
            return IngestResult(row.verdict, row, read.outcome.cause)

        return self._settled(read_and_write, fingerprint=fingerprint, embed=embed)

    def _read_packed_later(self, copy: Path, *, geometry, embed: Embed, prepared, prepare_next,
                           fingerprint: str) -> IngestResult:
        """``read_packed`` in a run that defers writes: the model embeds this file on the run's model thread while
        the writer commits the file before it, then this file's write waits for the next file's model work.

        The lookup finds what it would find in turn order. A file that needs a text only the pending file brings
        has that file committed first and looks again: it reuses what that write stored, or embeds the text itself
        when the write failed for its own file. A change that removes passages is written at once, since its
        removals change what the next lookup finds.
        """
        run = self.run
        embedding = _Embedding(embed)
        projected, looked_up = [], []

        def look_up(_embedding: Embed) -> None:
            if not projected:
                projected.extend(self._projected(copy, geometry, prepared))
            _read, passages, document = projected
            planned = file_passages.plan_lookup(self.conn, workspace_id=self.workspace_id, source_path=self.key,
                                                passages=passages, document=document)
            if run.brings_any(planned.missing):
                looked_up.append(None)
                return
            if planned.missing and prepare_next is not None:
                prepare_next(geometry)
            looked_up.append((planned, *embedding.lend(planned.missing)))

        settled = self._settled(look_up, fingerprint=fingerprint, embedding=embedding)
        if looked_up == [None]:
            # Outside this file's settling: the pending file's own failure is its own.
            run.write_pending()
            looked_up.clear()
            settled = self._settled(look_up, fingerprint=fingerprint, embedding=embedding)
        if not looked_up:
            return settled
        read = projected[0]
        (planned, lent, rest), = looked_up

        def finish(_embedding: Embed) -> IngestResult:
            change = planned.complete({**lent, **(work.result() if work is not None else {})})
            row = self._read_row(read, change)
            result = IngestResult(row.verdict, row, read.outcome.cause)
            if change.to_delete:
                self._write(row, change)
            else:
                texts = frozenset(chunk['content'] for chunk in change.to_insert)
                run.hold(PendingWrite(self, row, change, result, fingerprint, texts))
            return result

        work = run.embed_later(embedding, rest)
        try:
            # The file before this one commits while the model embeds this one.
            run.write_pending()
            return self._settled(finish, fingerprint=fingerprint, embedding=embedding)
        except BaseException:
            # No model work outlives the error that stops the step.
            if work is not None:
                work.abandon()
            raise

    def _projected(self, copy: Path, geometry, prepared):
        """The read of the copy, and the passages and document it gives to store."""
        read = prepared.result() if prepared else _read_copy(
            copy, self.capture, self.source, self.key, self.workspace_id, geometry, self.reader, self.operator_included)
        passages, document = [], None
        if read.packed is not None:
            passages, document = packed_files.stored_file(
                self.config, self.source, read, corpus=self._corpus(), workspace_id=self.workspace_id,
                source_path=self.key, git_state=self.git_state, captured=copy)
        return read, passages, document

    def _read_row(self, read, change: file_passages.PassageChange) -> LedgerFile:
        return self._bound(ledger_rows.file_row(self.config, self.source, self.key, read.outcome, len(change.ids),
                                                built=self.built))

    def _corpus(self) -> CorpusPass:
        """The pass this file is read in: its history comes from the index, or the one before it."""
        return CorpusPass.for_file(self.conn, workspace_id=self.workspace_id, source_path=self.key,
                                   at=self.now.timestamp(), earlier=self.history)

    def _settled(self, work: Callable[[Embed], IngestResult | None], *, fingerprint: str | None,
                 embed: Embed = _no_vectors, embedding: _Embedding | None = None) -> IngestResult | None:
        """Run the part of the step after the read, ``work``, which embeds through the call it is given, and settle a
        failure by whose it is.

        A document limit leaves the file out, or records an attempt when the limit is of the moment. A failure the
        file owns (``_failure_cause``) records an attempt and keeps the last good passages. Any other failure stops
        the operation, raised unchanged. ``embedding`` is the call the work's model batches already record their
        failure in, when they run elsewhere.
        """
        if embedding is None:
            embedding = _Embedding(embed)
        try:
            return work(embedding)
        except DocumentLimitExceeded as exc:
            if is_moment(exc.cause):
                return self.attempt(exc.cause, fingerprint=fingerprint)
            return self.leave_out(exc.cause, exc.reason, fingerprint=fingerprint)
        except Exception as exc:  # noqa: BLE001 - classified by whose failure it is, and raised again if not the file's
            if isinstance(exc, ReadFailed) and exc.cause == 'decoder_level':
                return self.wait()  # The installation paused between capture and the decoder request.
            cause = _failure_cause(exc, after_read=True, from_embedder=exc is embedding.failure)
            if cause is None:
                raise
            crashed = isinstance(exc, DecoderCrashed)
        return self.attempt(cause, fingerprint=fingerprint, crashed=crashed)

    def leave_out(self, reason: str, detail: str, *, fingerprint: str | None) -> IngestResult:
        """Left out on these bytes, or on what was observed when none were read; the passages withdrawn."""
        lane, name = ledger_rows.lane_of(self.source)
        row = self._bound(LedgerFile(self.workspace_id, self.key, lane, name, verdict='left_out', reason=reason,
                                     detail=detail, verdict_fingerprint=fingerprint, verdict_reader=self.reader))

        def withdraw_passages(_embedding: Embed) -> IngestResult:
            self._write(row, _withdrawal(self.conn, self.workspace_id, self.key))
            return IngestResult('left_out', row, reason)

        # The pending file's own failure stays outside this file's settling.
        self._write_pending()
        return self._settled(withdraw_passages, fingerprint=fingerprint)

    def attempt(self, cause: str, *, fingerprint: str | None = None, crashed: bool = False) -> IngestResult:
        """Record a failure of the moment and keep the last good passages; enough fresh crashes leave it out."""
        lane, name = ledger_rows.lane_of(self.source)
        base = replace(self.row, lane=lane, source_name=name) if self.row else LedgerFile(
            self.workspace_id, self.key, lane, name)
        pending = base.attempt_cause is not None
        same_bytes = pending and (base.attempt_fingerprint, base.attempt_reader) == (fingerprint, self.reader)
        # Time limits, memory limits and a decoder that cannot start never count toward leaving a file out.
        crashes = ((base.attempt_crashes or 0) if same_bytes else 0) + int(crashed)
        if crashed and fingerprint is not None and crashes >= CRASHES_TO_LEAVE_OUT:
            return self.leave_out('decoder_crash', 'the document reader stopped unexpectedly two times',
                                  fingerprint=fingerprint)
        count = base.attempt_count + 1 if pending else 1
        wait = retry_wait(count)
        if not pending and self.watched_edit and cause in MOMENT_CAUSES:
            wait = timedelta(0)
        elif pending and base.attempted_at and base.next_attempt_at:
            # Any turn can take the quick retry. Keep its backoff one step behind the ordinary series,
            # even when the next turn runs in a sweep or after a restart.
            quick_series = timedelta(0) if count == 2 else retry_wait(count - 2)
            if datetime.fromisoformat(base.next_attempt_at) - datetime.fromisoformat(base.attempted_at) == quick_series:
                wait = retry_wait(count - 1)
        row = replace(
            base, **self.observed, attempt_cause=cause, attempt_fingerprint=fingerprint or base.attempt_fingerprint,
            attempt_reader=self.reader,
            attempt_count=count, attempted_at=ledger_rows.ledger_time(self.now), attempt_crashes=crashes or None,
            next_attempt_at=ledger_rows.ledger_time(self.now + wait),
            queued_at=base.queued_at or ledger_rows.ledger_time(self.now),
        )
        if row.verdict == 'left_out' and (_verdict_stamp(row) != _observed_stamp(row)
                                          or row.latest_fingerprint != row.verdict_fingerprint):
            # The verdict described other bytes: the file now waits for its turn like a new one.
            row = replace(row, verdict=None, reason=None, detail=None, verdict_fingerprint=None,
                          verdict_reader=None, verdict_size=None, verdict_mtime_ns=None, verdict_identity=None,
                          verdict_at=None, recheck=False)
        self._write(row)
        return IngestResult('attempt', row, cause)

    def withdraw(self) -> IngestResult:
        """A file that is gone, or is now a folder: its row and its passages leave together."""
        self._write_pending()
        with stage('write'):
            self.conn.execute('BEGIN')
            with self._commit():
                withdraw_file(self.conn, self.workspace_id, self.key)
        return IngestResult('withdrawn', None)

    def _bound(self, row: LedgerFile) -> LedgerFile:
        """Bind a verdict to the original capture, or to the observation if the read did not complete."""
        if self.capture is not None:
            return ledger_rows.stamped(row, self.capture.stamp)
        if row.observed_at is not None or not self.observed:
            return row
        row = replace(row, **self.observed)
        if row.verdict is None:
            return row
        return replace(row, verdict_size=row.observed_size, verdict_mtime_ns=row.observed_mtime_ns,
                       verdict_identity=row.observed_identity, verdict_at=row.observed_at)

    def _keeping_later_mark(self, row: LedgerFile) -> LedgerFile:
        """``row``, keeping what the file is owed when a sweep marked it after this step took it: the step answered
        the mark it took, not that one. Run inside the write transaction."""
        current = file_ledger.read_file(self.conn, self.workspace_id, self.key)
        if current is None:
            return row
        taken = self.row.mark_count if self.row is not None else None
        if current.pending is not None and current.mark_count != taken:
            row = replace(row, pending=current.pending, queued_at=current.queued_at)
        return replace(row, mark_count=current.mark_count)

    def _commit(self, *, document=False):
        def verify():
            try:
                self.before_publish(self.row)
            except Exception as exc:  # noqa: BLE001 - roll back the file and stop the whole operation
                raise _PublicationRefused(str(exc)) from exc

        return self.conn.publication(before_publish=verify if self.before_publish is not None else None, document=document)

    def _write_pending(self) -> None:
        """Commit the run's pending file first, so files are written in turn order."""
        if self.run is not None:
            self.run.write_pending()

    def _write(self, row: LedgerFile, change: file_passages.PassageChange | None = None) -> None:
        """Write the passage change and the row in one transaction.

        The row keeps the path its owner's walk reached the file by while it keeps that owner: a read does not see it.
        A file still waiting, after a failed read, waits for its next turn with this step; any other is owed nothing,
        unless it was marked again while this step read it.
        """
        self._write_pending()
        if self.row is not None and (self.row.lane, self.row.source_name) == (row.lane, row.source_name):
            row = replace(row, selected_as=self.row.selected_as, selectors=self.row.selectors)
        row = replace(row, pending='read' if row.queued_at is not None else None)
        with stage('write'):
            # Count the old passages too. A short replacement may retire a
            # large file and must release the catalog between batches.
            document = (change is not None and bool(change.to_insert)
                        and len(change.existing) + len(change.to_insert) <= file_passages.TEXT_BATCH)
            self.conn.execute('BEGIN IMMEDIATE')
            with self._commit(document=document):
                row = self._keeping_later_mark(row)
                if change is not None:
                    file_passages.apply_change(self.conn, self.conn.cursor(), change)
                file_ledger.write_files(self.conn, [row])
                from daecore.testing.crashpoints import crashpoint

                crashpoint('ledger-file-before-commit')
            crashpoint('ledger-file-committed')


_NO_ATTEMPT = {'attempt_cause': None, 'attempt_fingerprint': None, 'attempt_reader': None, 'attempt_count': None,
               'attempted_at': None, 'attempt_crashes': None, 'next_attempt_at': None}


def _verdict_stamp(row: LedgerFile) -> tuple:
    return row.verdict_size, row.verdict_mtime_ns, row.verdict_identity


def _observed_stamp(row: LedgerFile) -> tuple:
    return row.observed_size, row.observed_mtime_ns, row.observed_identity


def withdraw_file(conn, workspace_id: str, key: str) -> None:
    """Remove one file's passages, document and row, handing its passages to the memory owner, inside the
    caller's transaction."""
    file_passages.apply_change(conn, conn.cursor(), _withdrawal(conn, workspace_id, key))
    file_ledger.delete_file(conn, workspace_id, key)


__all__ = ['CRASHES_TO_LEAVE_OUT', 'DOCUMENT_WORKERS', 'FIRST_RETRY', 'IngestResult', 'LONGEST_RETRY', 'MOMENT_CAUSES',
           'PendingWrite', 'ReadFailed', 'ingest_file', 'is_moment', 'read_document', 'retry_wait', 'withdraw_file']
