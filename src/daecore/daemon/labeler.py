"""The facet labeler: the one place the facet classifier runs.

Labels are derived data kept beside canonical memory, keyed by the exact text
the classifier reads and by the classifier contract. Nothing waits for them:
saving, importing, indexing and recall never call the classifier, and any text
without a label under the current contract is owed. The labeler works that
debt down in small batches, memories first and then corpus sections.

Each batch reads the completed-erasure floor, plans its inputs from metadata,
classifies them outside every store transaction and commits the results in
one short transaction through the store, serialized with every other write.
A batch planned before an erasure completed is dropped rather than committed,
so erased text never regains a label. An input whose classification fails
waits longer after each failure, up to a day, and stays owed. Waits that say
nothing about an input, such as a busy accelerator or a model being staged,
spend no attempt.

One process labels at a time, under a lease at the home root. The daemon
holds it while it runs and labels in the background. ``daecore memory
reclassify`` runs the same batches in the foreground when it can take the
lease; while the daemon holds it, the command reports the daemon's progress.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

from daecore import exception_text
from daecore.classifier.inputs import input_digest, label_inputs, memory_input
from daecore.memory.canonical.database import StoredLabel

logger = logging.getLogger(__name__)

LEASE_FILENAME = '.facet-labeler.lock'
# Inputs per batch: one classifier pass and one short commit.
BATCH_INPUTS = 32
# Corpus fingerprints bound per statement.
_DIGEST_CHUNK = 500


class LabelingUnavailable(RuntimeError):
    """No classifier can run here, so nothing can be labeled."""


class LabelingDeferred(RuntimeError):
    """A shared resource is busy; the wait says nothing about any input."""


@dataclass(frozen=True)
class Owed:
    """What still lacks a label under the current contract.

    ``inputs`` counts distinct texts across memories and corpus sections;
    ``retrying`` of them wait after a failure and ``due`` may be labeled now.
    The corpus counts are None when the serving index could not be read,
    which is unknown rather than nothing.
    """

    memories: int
    passages: int | None
    inputs: int | None
    retrying: int | None
    due: int | None


@dataclass(frozen=True)
class Batch:
    """One batch's outcome; ``planned`` is 0 when nothing was due."""

    planned: int
    labeled: int
    failed: int
    # An erasure completed, or the staged classifier changed, while the batch
    # ran, so nothing was committed.
    dropped: bool = False


@contextmanager
def labeling_lease() -> Iterator[bool]:
    """Hold the installation's labeling lease, yielding False when another process has it."""
    from daecore._exclusive_lock import LockHeldError, acquire_exclusive
    from daecore.paths import home

    custody = ExitStack()
    try:
        custody.enter_context(acquire_exclusive(
            home() / LEASE_FILENAME, contention_message='another process is labeling',
        ))
    except LockHeldError:
        yield False
        return
    with custody:
        yield True


def _load_classifier():
    from daecore.inference.profile import ModelRole
    from daecore.inference.roles import classifier

    return classifier.load_default(role=ModelRole.BULK_CLASSIFICATION)


def _deferral(exc: BaseException) -> LabelingDeferred | None:
    """The wait a classifier error stands for, or None when it may concern the input."""
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.model.registry import ModelStagingInProgress

    if isinstance(exc, ModelStagingInProgress):
        return LabelingDeferred('the classifier model is being staged')
    if isinstance(exc, AcceleratorError) and exc.temporary:
        return LabelingDeferred(f'the accelerator is busy: {exc}')
    return None


def _label_from(stamps: Any) -> StoredLabel:
    content_types = tuple(stamps.content_types)
    posteriors = dict(stamps.posteriors)
    if (not content_types or not all(isinstance(value, str) for value in content_types)
            or not all(isinstance(key, str) and isinstance(value, int | float) and not isinstance(value, bool)
                       for key, value in posteriors.items())
            or not stamps.classifier_version or not stamps.tau_version):
        raise ValueError('the classifier returned an incomplete label')
    return StoredLabel(content_types, {key: float(value) for key, value in posteriors.items()},
                       str(stamps.classifier_version), str(stamps.tau_version))


class _CorpusSections:
    """Corpus sections as the serving index stores them, found by input fingerprint.

    A passage carries the fingerprint of the input it is labeled in. The input is
    read again as the build read it: a section instance's text from the file's
    stored document, placed by its passages' source maps, or one passage of a
    records file.
    """

    def __init__(self, index_path) -> None:
        self._index_path = index_path

    @contextmanager
    def _read(self) -> Iterator[Any]:
        from daecore.storage.index import connections
        from daecore.storage.index.generations import generation_lease, index_exists

        if not index_exists(self._index_path):
            yield None
            return
        with generation_lease(self._index_path):
            conn = connections.open_db_readonly(self._index_path, allow_wal=True, require_current_schema=True)
            try:
                yield conn
            finally:
                conn.close()

    def passages(self) -> dict[bytes, int]:
        """Each corpus input fingerprint with its number of passages."""
        with self._read() as conn:
            if conn is None:
                return {}
            rows = conn.execute(
                'SELECT classifier_input_digest, COUNT(*) FROM chunks '
                'WHERE memory_id IS NULL GROUP BY classifier_input_digest',
            ).fetchall()
        return {bytes(row[0]): int(row[1]) for row in rows}

    def texts(self, wanted: set[bytes]) -> dict[bytes, str]:
        """The input text for each wanted fingerprint still in the index, grouped and read as the build read it."""
        from daecore.storage.index.document_reads import read_document_text
        from daecore.storage.index.payloads import hydrate_text_rows

        found: dict[bytes, str] = {}
        if not wanted:
            return found
        with self._read() as conn:
            if conn is None:
                return found
            ordered = list(wanted)
            sources: dict[tuple[Any, Any], None] = {}
            for start in range(0, len(ordered), _DIGEST_CHUNK):
                batch = ordered[start:start + _DIGEST_CHUNK]
                for row in conn.execute(
                    'SELECT DISTINCT workspace_id, source_path FROM chunks WHERE memory_id IS NULL '
                    f'AND classifier_input_digest IN ({",".join("?" * len(batch))})', batch,
                ):
                    sources[(row[0], row[1])] = None
            for workspace_id, source_path in sources:
                stored = conn.execute(
                    "SELECT id, format FROM documents WHERE origin = 'corpus' AND workspace_id IS ? AND source_path = ?",
                    (workspace_id, source_path),
                ).fetchone()
                records = stored is not None and stored[1] == 'records'
                document_text = read_document_text(conn, stored[0]) if stored is not None and not records else None
                if not records and document_text is None:
                    # A section's input is read from its document; without one the input cannot be read again.
                    continue
                rows = conn.execute(
                    'SELECT section_path, section_occurrence, content_ref, source_map FROM chunks '
                    'WHERE workspace_id IS ? AND source_path = ? AND memory_id IS NULL ORDER BY position',
                    (workspace_id, source_path),
                ).fetchall()
                passages = [{**passage, 'source_map': json.loads(passage['source_map'] or '[]')}
                            for passage in hydrate_text_rows(conn, rows)]
                for _members, text in label_inputs(passages, records=records, document_text=document_text,
                                                   skip_damaged=True):
                    digest = input_digest(text)
                    if digest in wanted:
                        found[digest] = text
        return found


class Labeler:
    """Plan, classify and commit owed labels one batch at a time.

    ``store`` commits; ``reader`` is an independent canonical database for the
    planning reads, so they never share a connection with a request's
    transaction. Hold :func:`labeling_lease` while calling
    :meth:`label_batch`. Without a store, as before any memory exists,
    the labeler can only count what is owed. ``build_lock`` serializes the
    classifier's session construction with the process's other model
    sessions: two sessions built at once on different threads once corrupted
    the native heap.
    """

    def __init__(
        self,
        config,
        store,
        reader,
        *,
        load_classifier: Callable[[], Any] = _load_classifier,
        batch_size: int = BATCH_INPUTS,
        pace_seconds: float = 0.5,
        build_lock: AbstractContextManager | None = None,
    ) -> None:
        self._store = store
        self._reader = reader
        self._load_classifier = load_classifier
        self._build_lock = build_lock if build_lock is not None else nullcontext()
        self._batch_size = max(1, int(batch_size))
        self._pace_seconds = max(0.0, float(pace_seconds))
        self._next_batch_at = 0.0
        self._classifier = None
        self._corpus = _CorpusSections(config.index_path)

    def _ready_classifier(self):
        if self._classifier is None:
            try:
                with self._build_lock:
                    classifier = self._load_classifier()
                    if classifier is not None:
                        classifier.prepare()
            except Exception as exc:  # noqa: BLE001 - sorted into a wait or an absence below
                deferred = _deferral(exc)
                if deferred is not None:
                    raise deferred from exc
                raise LabelingUnavailable(f'the classifier could not be loaded: {exc}') from exc
            if classifier is None:
                raise LabelingUnavailable('no classifier is staged')
            self._classifier = classifier
        return self._classifier

    @property
    def resident(self) -> bool:
        """Whether a classifier session is held for labeling now."""
        return self._classifier is not None

    def contract(self) -> str | None:
        """The contract labels are written under; None when no classifier is staged."""
        from daecore.classifier.installation import installed

        if not installed():
            return None
        if self._classifier is not None:
            return self._classifier.contract_digest
        from daecore.inference.roles.classifier import current_contract

        return current_contract()

    def release(self) -> None:
        """Free the classifier's session; the next batch loads it again."""
        classifier, self._classifier = self._classifier, None
        if classifier is not None:
            classifier.release()

    def close(self) -> None:
        """Free the classifier and close the planning reader."""
        try:
            self.release()
        finally:
            if self._reader is not None:
                self._reader.close()

    def owed(self, *, now=None, defer_on_index_contention: bool = False) -> Owed:
        """Count what lacks a label, optionally distinguishing a busy generation."""
        from daecore.storage.index.generations import GenerationLeaseHeldError
        from daecore.time_utils import utc_now

        contract = self.contract()
        if contract is None:
            raise LabelingUnavailable('no classifier is staged')
        now = now or utc_now()
        reader = self._reader
        memory = {} if reader is None else reader.owed_memory_digests(contract=contract)
        memories = sum(memory.values())
        try:
            passages = self._corpus.passages()
        except Exception as exc:  # noqa: BLE001 - an unreadable index is unknown, not empty
            if defer_on_index_contention and isinstance(exc, GenerationLeaseHeldError):
                raise LabelingDeferred('the index generation is busy') from exc
            return Owed(memories, None, None, None, None)
        labeled = {} if reader is None else reader.facet_labels(passages, contract=contract)
        corpus = {digest: count for digest, count in passages.items() if digest not in labeled}
        owed = memory.keys() | corpus.keys()
        retries = {} if reader is None else reader.facet_label_retries(contract=contract)
        waiting = {digest for digest, at in retries.items() if digest in owed and at > now}
        return Owed(memories, sum(corpus.values()), len(owed), len(waiting), len(owed) - len(waiting))

    def label_batch(
        self, *, now=None, admit: Callable[[], AbstractContextManager[bool]] | None = None,
        pause: Callable[[float], bool] | None = None,
    ) -> Batch:
        """Label one batch of owed inputs that are due.

        The classifier loads only when there is something to classify.
        ``admit``, when given, scopes only the commit, so planning and
        inference never hold the caller's admission; a refused commit is a
        wait, and the batch is planned again later.
        """
        from daecore.classifier.installation import read_installation
        from daecore.time_utils import utc_now

        installation = read_installation()
        contract = self.contract() if installation.installed else None
        if contract is None:
            raise LabelingUnavailable('no classifier is staged')
        now = now or utc_now()
        # Read the floor before any input: an erasure after this voids the batch.
        floor = self._reader.erasure_generation_floor()
        inputs, refused = self._plan(contract, now)
        if not inputs and not refused:
            return Batch(0, 0, 0)
        # Both foreground and background callers yield between commits. The
        # service supplies its stop event so shutdown can interrupt this wait.
        delay = self._next_batch_at - time.monotonic()
        if delay > 0:
            if pause is None:
                time.sleep(delay)
            elif pause(delay):
                return Batch(0, 0, 0)
        labels: dict[bytes, StoredLabel] = {}
        failed: dict[bytes, str] = {}
        if inputs:
            classifier = self._ready_classifier()
            if classifier.contract_digest != contract:
                # The staged classifier changed since planning; plan again under it.
                return Batch(len(inputs) + len(refused), 0, 0, dropped=True)
            labels, failed = self._classify(classifier, inputs)
        failures = {**refused, **failed}
        with (admit() if admit is not None else nullcontext(True)) as admitted:
            if not admitted:
                raise LabelingDeferred('maintenance is in progress')
            inserted = self._store.commit_facet_labels(
                labels, failures, contract=contract, erasure_generation=floor, now=now,
                installation_generation=installation.generation,
            )
        self._next_batch_at = time.monotonic() + self._pace_seconds
        planned = len(inputs) + len(refused)
        if inserted is None:
            return Batch(planned, 0, 0, dropped=True)
        return Batch(planned, inserted, len(failures))

    def _plan(self, contract: str, now) -> tuple[dict[bytes, str], dict[bytes, str]]:
        """Owed inputs that are due, with their text, and inputs refused before classification."""
        inputs: dict[bytes, str] = {}
        refused: dict[bytes, str] = {}
        for record_id, digest in self._reader.owed_memory_inputs(
            contract=contract, now=now, limit=self._batch_size,
        ):
            if digest in inputs or digest in refused:
                continue
            record = self._reader.get_record(record_id)
            if record is None:
                continue
            text = memory_input(record.content)
            if input_digest(text) != digest:
                # Backing off keeps an unlabelable record from occupying every batch.
                refused[digest] = f'memory {record_id} does not match its stored input fingerprint'
                continue
            inputs[digest] = text
        room = self._batch_size - len(inputs) - len(refused)
        if room > 0:
            sections, failures = self._due_sections(contract, now, room)
            inputs.update(sections)
            refused.update(failures)
        return inputs, refused

    def _due_sections(self, contract: str, now, limit: int) -> tuple[dict[bytes, str], dict[bytes, str]]:
        try:
            passages = self._corpus.passages()
        except Exception:  # noqa: BLE001 - corpus labeling waits for a readable index
            return {}, {}
        if not passages:
            return {}, {}
        labeled = self._reader.facet_labels(passages, contract=contract)
        waiting = {digest for digest, at in self._reader.facet_label_retries(contract=contract).items()
                   if at > now}
        due = [digest for digest in passages if digest not in labeled and digest not in waiting]
        wanted = set(due[:limit])
        texts = self._corpus.texts(wanted)
        missing = wanted - texts.keys()
        # A generation may change between planning and hydration. Only a key
        # that still exists but cannot be reconstructed earns a retry delay.
        still_present = self._corpus.passages() if missing else {}
        failures = {digest: 'corpus text does not match its stored input fingerprint'
                    for digest in missing if digest in still_present}
        return texts, failures

    def _classify(self, classifier, inputs: dict[bytes, str]) -> tuple[dict[bytes, StoredLabel], dict[bytes, str]]:
        digests = list(inputs)
        try:
            results = classifier.classify_batch([inputs[digest] for digest in digests])
            if len(results) != len(digests):
                raise ValueError('the classifier returned a different number of results')
            return {digest: _label_from(stamps) for digest, stamps in zip(digests, results, strict=True)}, {}
        except Exception as exc:  # noqa: BLE001 - one bad input must not fail its batch
            deferred = _deferral(exc)
            if deferred is not None:
                raise deferred from exc
        # Classify one at a time so a failing input only delays itself.
        labels: dict[bytes, StoredLabel] = {}
        failures: dict[bytes, str] = {}
        for digest in digests:
            try:
                [stamps] = classifier.classify_batch([inputs[digest]])
                labels[digest] = _label_from(stamps)
            except Exception as exc:  # noqa: BLE001 - recorded as this input's failure
                deferred = _deferral(exc)
                if deferred is not None:
                    raise deferred from exc
                failures[digest] = exception_text.reason(exc)
        return labels, failures


@dataclass(frozen=True)
class LabelerStatus:
    """What the background labeler is doing, for status surfaces.

    ``state`` is labeling, idle, waiting (a shared resource is busy),
    elsewhere (another process holds the lease), unavailable (no classifier)
    or failed.
    """

    state: str
    detail: str | None = None
    labeled: int = 0
    owed: Owed | None = None


class LabelerService:
    """Run the paced labeler in the background without holding the writer during inference."""

    def __init__(
        self,
        labeler: Labeler,
        *,
        idle_seconds: float = 60.0,
        release_after_seconds: float = 300.0,
    ) -> None:
        self._labeler = labeler
        self._idle_seconds = idle_seconds
        self._release_after_seconds = release_after_seconds
        self._status = LabelerStatus('idle')
        self._labeled = 0
        self._owed: Owed | None = None
        self._last_work = time.monotonic()
        self._backoff = 0.5
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def status(self) -> LabelerStatus:
        return self._status

    @property
    def resident(self) -> bool:
        return self._labeler.resident

    def start(self) -> None:
        if self._stop.is_set():
            raise RuntimeError('the facet labeler has stopped')
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name='daecore-facet-labeler', daemon=True)
        self._thread.start()

    def notify(self) -> None:
        self._wake.set()

    def stop(self, timeout: float | None = 5.0) -> None:
        """Stop after the batch in flight, then close the labeler."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                raise TimeoutError('the facet labeler is still running')
        self._labeler.close()

    def _set(self, state: str, detail: str | None = None) -> None:
        self._status = LabelerStatus(state, detail, self._labeled, self._owed)

    def _sleep(self, seconds: float) -> None:
        if self._wake.wait(seconds):
            self._wake.clear()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                with labeling_lease() as held:
                    if held:
                        while not self._stop.is_set():
                            self._sleep(self._cycle())
                        return
            except Exception as exc:  # noqa: BLE001 - a lease fault is reported and retried, never fatal
                logger.error('daecore labeler: the labeling lease raised %s', exception_text.type_name(exc))
                self._set('failed', exception_text.reason(exc))
                self._sleep(self._back_off())
                continue
            self._set('elsewhere', 'another process is labeling')
            self._sleep(self._idle_seconds)

    def _cycle(self) -> float:
        """Label until nothing owed is due; returns how long to wait before looking again."""
        from daecore.daemon.quiescence import background_mutation_unit

        while not self._stop.is_set():
            try:
                batch = self._labeler.label_batch(admit=lambda: background_mutation_unit('facet-labeler'),
                                                  pause=self._stop.wait)
                self._owed = self._labeler.owed()
            except LabelingUnavailable as exc:
                self._set('unavailable', str(exc))
                return self._idle_seconds * 5
            except LabelingDeferred as exc:
                self._set('waiting', str(exc))
                return self._back_off()
            except Exception as exc:  # noqa: BLE001 - the loop survives and reports the fault
                logger.error('daecore labeler: a batch raised %s', exception_text.type_name(exc))
                self._set('failed', exception_text.reason(exc))
                return self._back_off()
            self._backoff = 0.5
            if batch.planned == 0:
                break
            self._labeled += batch.labeled
            self._last_work = time.monotonic()
            self._set('labeling')
        if time.monotonic() - self._last_work >= self._release_after_seconds:
            self._labeler.release()
        self._set('idle')
        return self._idle_seconds

    def _back_off(self) -> float:
        self._backoff = min(300.0, max(0.5, self._backoff * 2))
        return self._backoff


def report_labeling(config=None) -> None:
    """Report owed work after an update without running or waiting for inference."""
    import sys
    from contextlib import closing

    from daecore import term
    from daecore.classifier.installation import installed
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    try:
        if not installed():
            return
        if config is None:
            from daecore.config import load_daemon_config

            config = load_daemon_config()
        with closing(MemoryStore(config, create=False, recovery_ro=True)) as store:
            owed = Labeler(config, None, store.database).owed()
        detail = ('the source index could not be counted' if owed.inputs is None
                  else f'{owed.inputs} texts remain; {owed.retrying} waiting to retry')
        term.step('info', 'Classifier labels', detail=detail, stream=sys.stdout)
    except StoreNotProvisionedError:
        return
    except Exception as exc:  # noqa: BLE001 -- an observation cannot revoke the committed update
        term.step('warn', 'Labeling progress unavailable', detail=str(exc),
                  fix='daecore status', stream=sys.stderr)


__all__ = [
    'BATCH_INPUTS',
    'Batch',
    'Labeler',
    'LabelerService',
    'LabelerStatus',
    'LabelingDeferred',
    'LabelingUnavailable',
    'Owed',
    'labeling_lease',
    'report_labeling',
]
