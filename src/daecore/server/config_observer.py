"""Configuration-authority observer on the daemon's lifecycle tick.

The daemon polls ``<home>/daecore.toml`` once per second. A save is acted on
only after it holds still for two observations and reads back consistently
(:class:`~daecore.config.StableSaveDetector`), so ordinary
editor saves land within one to two seconds and torn writes never apply.

Each stable save is classified against the previously applied document
(:func:`~daecore.config.classify_change`) and answered per the
save-response contract:

- byte-identical rewrite → nothing;
- semantic no-op → recovery-copy refresh plus one audit receipt;
- one workspace's corpus policy → that workspace's cache-aware generation
  rebuild;
- the global ignore layer or several workspaces → one full
  cache-aware generation build with atomic publication;
- process-stable / ``[setup.*]`` keys → staged for the explicit verb that
  owns them (restart / ``setup``), surfaced by comparing the live file
  against ``runtime-config-stamp.json`` and ``setup-config-stamp.json``;
- while the served generation predates the release's geometry, corpus work
  parks until ``refresh`` builds the current one;
- invalid file → a wildcard corpus pause that the next valid save clears
  automatically; the file itself is never rewritten;
- active file stably absent → byte-exact restoration from the validated
  recovery copy, or a fail-closed wildcard pause when both are gone.

Generated-memory and native-mirror synchronization are outside the corpus
pause and continue regardless. Receipts are content-free: revisions are
content hashes and errors are exception class names.
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

from daecore import exception_text
from daecore.config import (
    AuthorityConfigError,
    StableSaveDetector,
    authority_config_path,
    classify_change,
    file_stamp,
    parse_authority_document,
    read_recovery_copy,
    recovery_copy_path,
    restore_validated_authority,
    update_recovery_copy,
    validate_authority_document,
)
from daecore.relay_support.diagnostics import stderr_note

REASON_INVALID = 'global_config_invalid'
REASON_MISSING = 'global_config_missing'
REASON_CUSTODY = 'global_config_custody_failed'
REASON_REBUILD_FAILED = 'global_config_rebuild_failed'

_REQUIRED_ACTION_INVALID = (
    'fix ~/.daecore/daecore.toml; saving a valid file resumes automatically'
)
_REQUIRED_ACTION_MISSING = (
    'restore ~/.daecore/daecore.toml (no valid recovery copy exists)'
)
_REQUIRED_ACTION_CUSTODY = (
    'restore write access to ~/.daecore; a later lifecycle tick retries'
)
_REQUIRED_ACTION_REBUILD_FAILED = (
    'run `daecore sync` to retry the cache-aware build; use '
    '`daecore refresh` if repair is required'
)
_CORPUS_REBUILD_UNIT = 'live-reindex-watcher'


class ConfigObserver:
    """Watch, classify, and answer authority-file saves for one daemon."""

    def __init__(
        self,
        *,
        serving,
        baseline_doc,
        rebuild_workspace,
        rebuild_all,
        readmission_failed=None,
        active_path: Path | None = None,
        recovery_path: Path | None = None,
        synchronous: bool = False,
        hard_refresh_pending: bool = False,
        clock=time.monotonic,
        retry_base_seconds: float = 1.0,
        max_rebuild_attempts: int = 3,
    ) -> None:
        self._serving = serving
        self._active_path = active_path or authority_config_path()
        self._recovery_path = recovery_path or recovery_copy_path()
        self._baseline = baseline_doc
        self._rebuild_workspace = rebuild_workspace
        self._rebuild_all = rebuild_all
        # Settles or pauses one workspace whose admission rebuild failed for the
        # last time; False asks to try again. Without it, admission requests
        # take the configuration handling.
        self._readmission_failed = readmission_failed
        self._synchronous = synchronous
        self._clock = clock
        self._retry_base_seconds = retry_base_seconds
        self._max_rebuild_attempts = max(1, int(max_rebuild_attempts))
        self._detector = StableSaveDetector()
        self._bootstrapping = False
        self._boot_reconcile_pending = False
        self._dispatch_lock = threading.Lock()
        self._pending_scopes: set[str] = set()
        # Failed attempts of workspaces queued only for admission under a
        # changed admission policy, while pending or running; their failures
        # pause only that workspace.
        self._readmissions: dict[str, int] = {}
        self._running_scope: str | None = None
        self._worker: threading.Thread | None = None
        self._retry_attempts = 0
        self._retry_after = 0.0
        self._hard_refresh_pending = bool(hard_refresh_pending)

    # -- lifecycle-tick entry -------------------------------------------------

    def poll(self) -> None:
        observation, payload = self._detector.observe(self._active_path)
        if observation in ('unchanged', 'settling'):
            self._resume_after_hard_refresh_if_ready()
            self._retry_pending_if_due()
            return
        if observation == 'stable-absent':
            self._handle_absent()
            return
        if observation == 'stable-unreadable':
            self._pause(
                REASON_CUSTODY,
                OSError(f'{self._active_path} is not consistently readable'),
                _REQUIRED_ACTION_CUSTODY,
            )
            return
        if payload is not None:
            self._handle_stable_payload(payload)

    def wait_idle(self, timeout: float = 30.0) -> None:
        """Join any in-flight rebuild dispatch (test synchronization)."""
        worker = self._worker
        if worker is not None:
            worker.join(timeout)

    # -- stable-save handling -------------------------------------------------

    def _custody_boot_payload(self, payload: bytes) -> bool:
        """Apply boot-time bytes without misclassifying them as a live save."""
        self._bootstrapping = True
        try:
            return self._handle_stable_payload(payload)
        finally:
            self._bootstrapping = False

    def _handle_stable_payload(self, payload: bytes) -> bool:
        payload_sha = hashlib.sha256(payload).hexdigest()
        old_doc = self._baseline
        changes = None
        try:
            doc = parse_authority_document(payload, source=self._active_path)
        except AuthorityConfigError as exc:
            applied_stamp = file_stamp(self._active_path)
            if applied_stamp.content_sha256 != payload_sha:
                return False
            if self._pause(REASON_INVALID, exc, _REQUIRED_ACTION_INVALID):
                self._detector.mark_applied(applied_stamp)
            return False

        # Registry membership, the active bytes, and the recovery copy form
        # one custody boundary. Absorb/update use this same lock order, so an
        # observer can never validate against their preimage and then
        # overwrite the recovery copy after their commit.
        try:
            from daecore.workspace.config_transaction import (
                configuration_writer_locks,
            )
            from daecore.workspace.registry import load_registry

            with configuration_writer_locks():
                applied_stamp = file_stamp(self._active_path)
                if (
                    not applied_stamp.exists
                    or not applied_stamp.readable
                    or applied_stamp.content_sha256 != payload_sha
                ):
                    # The file advanced after the detector's confirming read.
                    # Leave it unconsumed for the next stable observation.
                    return False
                try:
                    registry = load_registry()
                except (OSError, ValueError):
                    # A transiently unreadable registry must not consume the
                    # save; the detector re-presents it on the next tick.
                    return False
                try:
                    validate_authority_document(doc, registry)
                except AuthorityConfigError as exc:
                    # Intake writes its stanza before the registry row. Do not
                    # consume that transient mismatch; the completed
                    # transaction presents the same bytes again next tick.
                    self._pause(REASON_INVALID, exc, _REQUIRED_ACTION_INVALID)
                    return False
                if (
                    not self._bootstrapping
                    and not self._boot_reconcile_pending
                    and old_doc is not None
                    and doc.content_sha256 != old_doc.content_sha256
                ):
                    # Classification is part of applying the revision. Do it
                    # before publishing recovery bytes or advancing the
                    # detector/baseline so an unexpected failure presents the
                    # same save again on the next lifecycle tick.
                    changes = classify_change(old_doc, doc, registry)
                update_recovery_copy(payload, self._recovery_path)
                final_stamp = file_stamp(self._active_path)
        except (OSError, TimeoutError) as exc:
            # Do not consume the save: the next tick retries custody before
            # any build can make an unrecoverable revision observable.
            self._pause(REASON_CUSTODY, exc, _REQUIRED_ACTION_CUSTODY)
            return False
        if final_stamp != applied_stamp:
            # A hand editor is not lock-aware and advanced during custody.
            # The backed-up payload remains valid; do not build or mark the
            # newer active revision as applied.
            return False
        if not self._clear_config_pause():
            # Clearing a config-owned safety latch is part of applying the
            # repaired save. Leave the revision unconsumed so a later tick
            # retries this boundary before it can classify or rebuild.
            return False
        self._detector.mark_applied(final_stamp)

        self._baseline = doc
        if self._bootstrapping:
            return True
        if self._boot_reconcile_pending:
            # Boot discovered that the served generation predates the
            # authority. The first valid, durably custodied revision owns one
            # global catch-up; a per-save diff cannot recover changes that
            # landed before the daemon existed.
            self._boot_reconcile_pending = False
            self._update_hard_refresh_state(doc, registry)
            self._queue_boot_reconcile()
            return True
        if old_doc is not None and doc.content_sha256 == old_doc.content_sha256:
            return True

        from daecore.observability.event_log import append_reindex_event

        revision = doc.content_sha256[:12]
        if old_doc is None:
            # The daemon booted without a parseable baseline; converge the
            # whole corpus rather than guess at a diff.
            append_reindex_event(
                'config_semantic_change', 'info',
                revision=revision, changed_workspaces=0, global_corpus=True,
                staged_refresh=False, staged_restart=False, staged_setup=False,
            )
            self._update_hard_refresh_state(doc, registry)
            if self._hard_refresh_pending:
                if registry.enabled_workspaces():
                    self._park_scopes((), global_scope=True)
            elif registry.enabled_workspaces() and self._sync_automatic():
                self.dispatch_scope('*')
                append_reindex_event('config_rebuild_queued', 'info', scope='*')
            return True

        if changes is None:
            raise RuntimeError('validated configuration change was not classified')
        if changes.semantic_noop:
            append_reindex_event('config_noop', 'info', revision=revision)
            return True
        append_reindex_event(
            'config_semantic_change', 'info',
            revision=revision,
            changed_workspaces=len(changes.changed_workspaces),
            global_corpus=changes.global_corpus_change,
            staged_refresh=changes.staged_refresh,
            staged_restart=changes.staged_restart,
            staged_setup=changes.staged_setup,
        )
        enabled = {
            entry.workspace_id for entry in registry.enabled_workspaces()
        }
        corpus_scopes = tuple(
            scope for scope in changes.changed_workspaces if scope in enabled
        )
        global_corpus_work = changes.global_corpus_change and bool(enabled)
        if not corpus_scopes and not global_corpus_work:
            if changes.staged_refresh or self._hard_refresh_pending:
                self._update_hard_refresh_state(doc, registry)
                self._resume_parked_scopes()
            return True
        if changes.staged_refresh or self._hard_refresh_pending:
            self._update_hard_refresh_state(doc, registry)
        if self._hard_refresh_pending:
            # Park corpus intent while the served generation carries different
            # hard geometry. A later manual refresh may apply it wholesale; a
            # revert of the hard edit resumes these exact scopes automatically.
            self._park_scopes(
                corpus_scopes,
                global_scope=global_corpus_work,
            )
            return True
        if not self._sync_automatic():
            # Automatic synchronization is off: the save is validated and
            # backed up; the corpus revision stays pending for the operator.
            return True
        if global_corpus_work or len(corpus_scopes) > 1:
            self.dispatch_scope('*')
            append_reindex_event('config_rebuild_queued', 'info', scope='*')
        else:
            scope = corpus_scopes[0]
            self.dispatch_scope(scope)
            append_reindex_event('config_rebuild_queued', 'info', scope=scope)
        return True

    # -- absence handling -----------------------------------------------------

    def _handle_absent(self) -> None:
        payload = None
        doc = None
        restored_stamp = None
        try:
            from daecore.workspace.config_transaction import (
                configuration_writer_locks,
            )
            from daecore.workspace.registry import load_registry

            with configuration_writer_locks():
                # Another writer may have restored or replaced the file while
                # this poll waited for the lock. Let normal observation own it.
                if file_stamp(self._active_path).exists:
                    return
                recovery_stamp = file_stamp(self._recovery_path)
                if recovery_stamp.exists and not recovery_stamp.readable:
                    raise OSError(
                        f'{self._recovery_path} is not consistently readable'
                    )
                payload = read_recovery_copy(self._recovery_path)
                if payload is not None:
                    try:
                        doc = parse_authority_document(
                            payload, source=self._active_path,
                        )
                        validate_authority_document(doc, load_registry())
                    except Exception:  # noqa: BLE001 - invalid recovery is unavailable
                        doc = None
                if doc is not None:
                    if not restore_validated_authority(
                        self._active_path, payload,
                    ):
                        # A hand editor recreated it while recovery was being
                        # validated. Normal observation owns those new bytes.
                        return
                    restored_stamp = file_stamp(self._active_path)
        except (OSError, TimeoutError) as exc:
            self._pause(REASON_CUSTODY, exc, _REQUIRED_ACTION_CUSTODY)
            return

        if doc is not None and restored_stamp is not None:
            from daecore.observability.event_log import append_reindex_event

            append_reindex_event(
                'config_restored', 'warn', revision=doc.content_sha256[:12],
            )
            # Route restoration through the one valid-save apply path. It
            # rechecks custody after the writer lock is released, clears any
            # config-owned pause durably, and reconciles only if these bytes
            # differ from the applied baseline.
            self._handle_stable_payload(payload)
            return
        self._pause(
            REASON_MISSING,
            AuthorityConfigError(
                f'{self._active_path}: configuration authority and its '
                'recovery copy are both unavailable'
            ),
            _REQUIRED_ACTION_MISSING,
        )

    # -- pause custody ----------------------------------------------------------

    def _pause(
        self, reason: str, exc: BaseException, required_action: str,
    ) -> bool:
        """Ensure the wildcard corpus pause is durable.

        ``False`` means persistence failed and the triggering file revision
        must remain unconsumed. An already-existing wildcard pause is still a
        durable success even though ``latch_corpus_pause`` returns ``False``.
        """
        from daecore.corpus_pause import latch_corpus_pause

        try:
            latched = latch_corpus_pause(
                scope='*',
                reason=reason,
                detail=exception_text.reason(exc),
                required_action=required_action,
            )
        except OSError as pause_exc:
            stderr_note(
                'daecore config-observer: could not persist the corpus pause '
                f'({pause_exc})'
            )
            return False
        if latched:
            from daecore.observability.event_log import append_reindex_event

            append_reindex_event(
                'config_invalid', 'error',
                action_hint=required_action,
                error_class=exception_text.type_name(exc),
            )
        return True

    def _clear_config_pause(self) -> bool:
        """Clear a config-owned wildcard pause before applying a valid save."""
        from daecore.corpus_pause import (
            clear_corpus_pause,
            read_corpus_pause,
        )

        try:
            pause = read_corpus_pause(scope='*')
        except OSError as exc:
            stderr_note(
                'daecore config-observer: could not read the corpus pause '
                f'({exc})'
            )
            return False
        if (
            pause is not None
            and pause.scope == '*'
            and pause.reason in (REASON_INVALID, REASON_MISSING, REASON_CUSTODY)
        ):
            try:
                clear_corpus_pause(scope='*')
            except OSError as exc:
                stderr_note(
                    'daecore config-observer: could not clear the corpus '
                    f'pause ({exc})'
                )
                return False
        return True

    # -- rebuild dispatch -------------------------------------------------------

    def _automatic_rebuild_is_paused(self) -> bool:
        """Honor every wildcard corpus pause before starting automatic work."""
        from daecore.corpus_pause import read_corpus_pause

        try:
            pause = read_corpus_pause(scope='*')
        except OSError:
            return True
        return pause is not None

    def _latch_rebuild_failure_pause(self, scope: str, attempts: int) -> bool:
        from daecore.corpus_pause import (
            latch_corpus_pause,
            read_corpus_pause,
        )

        detail = (
            f'automatic configuration rebuild for {scope!r} did not publish '
            f'after {attempts} attempts'
        )
        try:
            latched = latch_corpus_pause(
                scope='*',
                reason=REASON_REBUILD_FAILED,
                detail=detail,
                required_action=_REQUIRED_ACTION_REBUILD_FAILED,
            )
            pause = read_corpus_pause(scope='*')
        except OSError as exc:
            stderr_note(
                'daecore config-observer: could not persist the rebuild '
                f'pause ({exc})'
            )
            return False
        if pause is None or pause.reason != REASON_REBUILD_FAILED:
            return False
        if latched:
            from daecore.observability.event_log import append_reindex_event

            append_reindex_event(
                'config_rebuild_paused',
                'error',
                scope=scope,
                attempts=attempts,
                action_hint=_REQUIRED_ACTION_REBUILD_FAILED,
            )
        return True

    def _sync_automatic(self) -> bool:
        from daecore.daemon.sync_policy import SyncPolicyError, read_sync_policy

        try:
            return read_sync_policy().automatic
        except SyncPolicyError:
            # Unreadable policy fails closed for automatic work; the sync
            # surfaces already report the unreadable state.
            return False

    def _hard_refresh_pending_for_document(self, doc, registry) -> bool:
        from daecore.config import config_from_authority, hard_refresh_required

        return hard_refresh_required(
            config_from_authority(doc, registry=registry)
        )

    def _corpus_revision_is_applied(self, doc, registry) -> bool:
        from daecore.config import config_from_authority, corpus_revision_is_applied

        config = config_from_authority(doc, registry=registry)
        return corpus_revision_is_applied(config)

    def _update_hard_refresh_state(self, doc, registry) -> None:
        try:
            self._hard_refresh_pending = self._hard_refresh_pending_for_document(
                doc, registry,
            )
        except Exception:  # noqa: BLE001 - an unreadable boundary stays staged
            self._hard_refresh_pending = True

    def _park_scopes(
        self, scopes: tuple[str, ...], *, global_scope: bool,
    ) -> None:
        with self._dispatch_lock:
            if global_scope or len(scopes) > 1:
                self._pending_scopes = {'*'}
                self._readmissions.clear()
            elif scopes and '*' not in self._pending_scopes:
                self._pending_scopes.add(scopes[0])
                self._readmissions.pop(scopes[0], None)

    def _resume_after_hard_refresh_if_ready(self) -> None:
        if not self._hard_refresh_pending:
            return
        try:
            from daecore.config import load_authority_document
            from daecore.workspace.registry import load_registry

            doc = load_authority_document()
            registry = load_registry()
            validate_authority_document(doc, registry)
            self._update_hard_refresh_state(doc, registry)
            if self._hard_refresh_pending:
                return
            if self._corpus_revision_is_applied(doc, registry):
                with self._dispatch_lock:
                    self._pending_scopes.clear()
        except Exception:  # noqa: BLE001 - next lifecycle tick retries
            return
        self._resume_parked_scopes()

    def _resume_parked_scopes(self) -> None:
        if self._hard_refresh_pending or not self._sync_automatic():
            return
        self._start_worker()

    def dispatch_scope(self, scope: str, *, readmission: bool = False) -> None:
        """Queue one workspace or installation-wide corpus reconciliation.

        ``readmission`` queues a workspace only because its admission receipt
        was decided under another admission policy. Its failures pause that
        workspace alone; a configuration change queued for it keeps the
        installation-wide handling.
        """
        with self._dispatch_lock:
            if scope == '*':
                self._pending_scopes = {'*'}
                self._readmissions.clear()
            elif '*' not in self._pending_scopes:
                queued = scope in self._pending_scopes or scope == self._running_scope
                if not readmission:
                    self._readmissions.pop(scope, None)
                elif not queued and self._readmission_failed is not None:
                    # Only new work is admission-only; queued work keeps its kind.
                    self._readmissions.setdefault(scope, 0)
                self._pending_scopes.add(scope)
            self._retry_attempts = 0
            self._retry_after = 0.0
            hard_pending = self._hard_refresh_pending
        if hard_pending:
            return
        self._start_worker()

    def _queue_boot_reconcile(self) -> None:
        """Converge authority drift that landed while the daemon was stopped.

        The boot document is already this observer's baseline, so no later
        file diff can rediscover the stale served revision. Keep one global
        cached rebuild pending until automatic sync is available. A hard
        geometry change leaves the same intent parked behind the manual
        refresh boundary.
        """
        self._park_scopes((), global_scope=True)
        from daecore.observability.event_log import append_reindex_event

        append_reindex_event(
            'config_rebuild_queued', 'info', scope='*', trigger='daemon-start',
        )
        self._resume_parked_scopes()

    def _start_worker(self) -> None:
        from daecore.security.lock_state import snapshot as lock_snapshot

        # Locked diagnostic mode intentionally serves health without opening
        # encrypted content. Keep rebuild intent pending until content access
        # returns instead of creating a failing retry loop.
        if self._serving.snapshot().stopping or lock_snapshot().locked:
            return
        if self._automatic_rebuild_is_paused():
            return
        if self._synchronous:
            self._run_owned_rebuilds()
            return
        with self._dispatch_lock:
            if not self._pending_scopes:
                return
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(
                target=self._run_owned_rebuilds,
                name='daecore-config-rebuild',
                daemon=True,
            )
            self._worker.start()

    def _run_owned_rebuilds(self) -> None:
        """Keep the complete dispatch alive through its final receipt writes."""
        from daecore.server.work import ServingClosed

        try:
            with self._serving.request():
                self._drain_rebuilds()
        except ServingClosed:
            # Shutdown won before dispatch began. The next boot rechecks the
            # authority against the published index; no partial build started.
            with self._dispatch_lock:
                self._worker = None

    def _retry_pending_if_due(self) -> None:
        if self._hard_refresh_pending or not self._sync_automatic():
            return
        with self._dispatch_lock:
            pending = bool(self._pending_scopes)
            due = self._clock() >= self._retry_after
        if pending and due:
            self._start_worker()

    def _drain_rebuilds(self) -> None:
        while True:
            # `sync --off` owns queued work as well as new admissions. An
            # already-running build may finish atomically, but a later scope
            # or retry stays parked until automatic sync is enabled again.
            if not self._sync_automatic():
                with self._dispatch_lock:
                    self._worker = None
                return
            with self._dispatch_lock:
                if not self._pending_scopes:
                    self._worker = None
                    return
                if '*' in self._pending_scopes:
                    scope = '*'
                    self._pending_scopes.clear()
                    self._readmissions.clear()
                else:
                    scope = self._pending_scopes.pop()
                # Until its outcome is recorded, the work keeps its kind.
                self._running_scope = scope
            outcome = self._run_one(scope)
            if outcome is True:
                with self._dispatch_lock:
                    self._running_scope = None
                    self._retry_attempts = 0
                    self._retry_after = 0.0
                    if scope in self._readmissions:
                        if scope in self._pending_scopes:
                            self._readmissions[scope] = 0
                        else:
                            del self._readmissions[scope]
                continue
            if outcome is None:
                # Maintenance, lifecycle disable, or another admitted
                # operation can close background admission without making the
                # rebuild itself faulty. Preserve the work and retry later;
                # an expected fence must never consume the three-attempt
                # failure budget or latch a manual-repair pause.
                with self._dispatch_lock:
                    self._running_scope = None
                    if scope == '*':
                        self._pending_scopes = {'*'}
                    elif '*' not in self._pending_scopes:
                        self._pending_scopes.add(scope)
                    self._retry_after = self._clock() + self._retry_base_seconds
                    self._worker = None
                return
            with self._dispatch_lock:
                attempts = self._readmissions.get(scope)
                if attempts is not None:
                    attempts = self._readmissions[scope] = attempts + 1
            if attempts is not None:
                # Admission under a changed policy failed for this workspace
                # alone: it settles or pauses alone, and the other pending
                # scopes keep going.
                if (attempts >= self._max_rebuild_attempts
                        and self._readmission_failed(scope, attempts)):
                    with self._dispatch_lock:
                        self._running_scope = None
                        self._readmissions.pop(scope, None)
                    continue
                with self._dispatch_lock:
                    self._running_scope = None
                    if '*' not in self._pending_scopes:
                        self._pending_scopes.add(scope)
                    self._retry_after = self._clock() + min(
                        60.0, self._retry_base_seconds * (2 ** min(attempts - 1, 6)),
                    )
                    self._worker = None
                return
            with self._dispatch_lock:
                self._running_scope = None
                if scope == '*':
                    self._pending_scopes = {'*'}
                elif '*' not in self._pending_scopes:
                    self._pending_scopes.add(scope)
                self._retry_attempts += 1
                if self._retry_attempts >= self._max_rebuild_attempts:
                    attempts = self._retry_attempts
                    if self._latch_rebuild_failure_pause(scope, attempts):
                        self._pending_scopes.clear()
                        self._retry_attempts = 0
                        self._retry_after = 0.0
                        self._worker = None
                        return
                delay = min(
                    60.0,
                    self._retry_base_seconds
                    * (2 ** min(self._retry_attempts - 1, 6)),
                )
                self._retry_after = self._clock() + delay
                self._worker = None
            return

    def _run_one(self, scope: str) -> bool | None:
        from daecore.daemon.quiescence import background_mutation_unit

        try:
            with background_mutation_unit(
                _CORPUS_REBUILD_UNIT,
                trace_routine_lifecycle=False,
            ) as admitted:
                if not admitted:
                    return None
                if scope == '*':
                    applied = self._rebuild_all()
                else:
                    applied = self._rebuild_workspace(scope)
            if applied is None:
                return None
            if applied:
                return True
            stderr_note(
                f'daecore config-observer: rebuild for {scope!r} was not '
                'published; it remains pending'
            )
        except Exception as exc:  # noqa: BLE001 - a failed rebuild must not kill dispatch
            stderr_note(
                f'daecore config-observer: rebuild for {scope!r} failed '
                f'({exception_text.reason(exc)})'
            )
        return False


def start_config_observer(*, serving, baseline_doc=None) -> ConfigObserver | None:
    """Construct the daemon's observer against the booted authority state."""
    baseline = baseline_doc
    registry = None
    if baseline is None:
        from daecore.config import load_authority

        try:
            baseline = load_authority('ordinary')
            from daecore.workspace.registry import load_registry

            registry = load_registry()
            validate_authority_document(baseline, registry)
        except (AuthorityConfigError, OSError, ValueError):
            # Observe from an empty baseline and let the first valid save (or
            # invalid-save pause) converge the state.
            baseline = None
    watcher = serving.watchers

    hard_pending = False
    if baseline is not None:
        try:
            from daecore.config import config_from_authority, hard_refresh_required
            from daecore.workspace.registry import load_registry

            registry = registry if registry is not None else load_registry()
            hard_pending = hard_refresh_required(
                config_from_authority(baseline, registry=registry)
            )
        except Exception:  # noqa: BLE001 - the first valid poll rechecks
            hard_pending = True
    observer = ConfigObserver(
        serving=serving,
        baseline_doc=baseline,
        rebuild_workspace=watcher.rebuild_workspace,
        rebuild_all=watcher.rebuild_all,
        readmission_failed=watcher.readmission_failed,
        hard_refresh_pending=hard_pending,
    )
    enabled = bool(
        baseline is not None
        and registry is not None
        and registry.enabled_workspaces()
    )
    if enabled:
        try:
            applied = observer._corpus_revision_is_applied(baseline, registry)
        except Exception:  # noqa: BLE001 - an unreadable receipt needs repair
            applied = False
        observer._boot_reconcile_pending = not applied

    # The active bytes may have advanced after daemon config resolution. Route
    # the exact current payload through the normal custody boundary, but do not
    # classify it as a live save: the served-generation comparison below is
    # the complete boot-time truth and coalesces any offline/race-window edit
    # into one global cached reconcile.
    try:
        active_payload = observer._active_path.read_bytes()
    except OSError:
        active_payload = None
    if active_payload is not None and observer._custody_boot_payload(active_payload):
        current = observer._baseline
        if current is not None and registry is not None:
            observer._update_hard_refresh_state(current, registry)
            if registry.enabled_workspaces():
                try:
                    applied = observer._corpus_revision_is_applied(
                        current, registry,
                    )
                except Exception:  # noqa: BLE001 - unreadable receipt needs repair
                    applied = False
                observer._boot_reconcile_pending = not applied
            else:
                observer._boot_reconcile_pending = False
        if observer._boot_reconcile_pending:
            observer._boot_reconcile_pending = False
            observer._queue_boot_reconcile()
    return observer


__all__ = [
    'REASON_INVALID',
    'REASON_MISSING',
    'REASON_CUSTODY',
    'ConfigObserver',
    'start_config_observer',
]
