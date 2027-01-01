"""Watch the settings file for the background service, and apply each valid save.

The service looks at ``<home>/daecore.toml`` once a second. It acts on a save only after the file has held still for
two looks and reads back the same (:class:`~daecore.config.StableSaveDetector`), so a half-written file never applies.
A valid save updates the last good copies of the file and of the workspace list. Changed rules are then applied to
the workspaces they concern, unless the index first needs a refresh. Settings that a running process cannot change
wait for a restart or setup. An invalid or unavailable file is reported and changes nothing.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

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
    validate_authority_document,
)
from daecore.server.policy_dispatch import EVERY_WORKSPACE, PolicyDispatch, automatic_sync

_FIX_FILE = 'fix ~/.daecore/daecore.toml; saving a valid file resumes automatically'
_RESTORE_FILE = 'restore ~/.daecore/daecore.toml (no valid recovery copy exists)'
_RESTORE_ACCESS = 'restore write access to ~/.daecore; a later lifecycle tick retries'


@dataclass(frozen=True)
class _Save:
    """A valid save that is backed up: the file's identity, the workspaces it was checked against, and what changed
    since the settings in force, or None when nothing did."""

    stamp: object
    registry: object
    changes: object | None


class ConfigObserver:
    """Watch, classify and apply saves of the settings file for one service."""

    def __init__(
        self,
        *,
        serving,
        baseline_doc,
        apply_workspace_policy,
        apply_all_workspace_policies,
        synchronous: bool = False,
        hard_refresh_pending: bool = False,
        clock=time.monotonic,
        retry_base_seconds: float = 1.0,
    ) -> None:
        self._active_path = authority_config_path()
        self._recovery_path = recovery_copy_path()
        self._baseline = baseline_doc
        self._detector = StableSaveDetector()
        self._boot_reconcile_pending = False
        self._dispatch = PolicyDispatch(
            serving=serving, apply_workspace_policy=apply_workspace_policy,
            apply_all_workspace_policies=apply_all_workspace_policies, synchronous=synchronous,
            held=bool(hard_refresh_pending), clock=clock, retry_base_seconds=retry_base_seconds)

    def poll(self) -> None:
        """Look at the file once."""
        observation, payload = self._detector.observe(self._active_path)
        if observation in ('unchanged', 'settling'):
            self._resume_after_refresh()
            self._dispatch.retry_if_due()
        elif observation == 'stable-absent':
            self._handle_absent()
        elif observation == 'stable-unreadable':
            self._report(OSError(f'{self._active_path} is not consistently readable'), _RESTORE_ACCESS)
        elif payload is not None:
            self._handle_stable_payload(payload)

    def dispatch_scope(self, scope: str) -> None:
        """Bring one workspace, or every workspace, up to the settings: the daemon's tick calls this for a returned one."""
        self._dispatch.queue(scope)

    def start(self, registry) -> None:
        """Compare the index with the settings this service started with, then take in the file as it is now.

        It may have changed since the service read it. That is no live save: the comparison with the index covers
        every change made before now, as one update of all workspaces."""
        if registry is not None and self._baseline is not None:
            self._boot_reconcile_pending = self._index_is_behind(self._baseline, registry)
        try:
            payload = self._active_path.read_bytes()
        except OSError:
            return
        if not self._handle_stable_payload(payload, live=False):
            return
        if registry is not None:
            self._update_held(self._baseline, registry)
            self._boot_reconcile_pending = self._index_is_behind(self._baseline, registry)
        if self._boot_reconcile_pending:
            self._reconcile_since_start()

    # -- a settled save -------------------------------------------------------

    def _handle_stable_payload(self, payload: bytes, *, live: bool = True) -> bool:
        """Take in one settled save, and say whether it did. One it could not take in is seen again at a later look."""
        doc = self._parsed(payload)
        if doc is None:
            return False
        before = self._baseline
        save = self._take_custody(doc, payload, live=live)
        if save is None:
            return False
        self._detector.mark_applied(save.stamp)
        self._baseline = doc
        if live:
            self._apply(before, doc, save)
        return True

    def _parsed(self, payload: bytes):
        try:
            return parse_authority_document(payload, source=self._active_path)
        except AuthorityConfigError as exc:
            stamp = file_stamp(self._active_path)
            if stamp.content_sha256 == hashlib.sha256(payload).hexdigest():
                self._report(exc, _FIX_FILE)
                self._detector.mark_applied(stamp)  # These bytes cannot become valid: report them once.
            return None

    def _take_custody(self, doc, payload: bytes, *, live: bool) -> _Save | None:
        """Check the save against the registered workspaces and back it up, as one step under the locks that every
        writer of the two files takes. None leaves the save for a later look."""
        from daecore.workspace.config_transaction import configuration_writer_locks, keep_last_good

        try:
            with configuration_writer_locks():
                save = self._checked(doc, payload, live=live)
                if save is None:
                    return None
                keep_last_good(payload, save.registry)
                last = file_stamp(self._active_path)
        except OSError as exc:
            self._report_out_of_reach(exc)
            return None
        # A text editor takes no lock, so the file can have changed meanwhile. The copy just made stays valid.
        return save if last == save.stamp else None

    def _checked(self, doc, payload: bytes, *, live: bool) -> _Save | None:
        from daecore.workspace.registry import load_registry

        stamp = file_stamp(self._active_path)
        if not (stamp.exists and stamp.readable and stamp.content_sha256 == hashlib.sha256(payload).hexdigest()):
            return None
        try:
            registry = load_registry()
        except (OSError, ValueError):
            return None
        try:
            validate_authority_document(doc, registry)
        except AuthorityConfigError as exc:
            # Adding a workspace writes its settings before its registration, so the same bytes can be valid soon.
            self._report(exc, _FIX_FILE)
            return None
        # Before the recovery copy: when this fails, the same save is seen again.
        return _Save(stamp, registry, self._changes_since(doc, registry) if live else None)

    def _changes_since(self, doc, registry):
        before = self._baseline
        if self._boot_reconcile_pending or before is None or doc.content_sha256 == before.content_sha256:
            return None
        return classify_change(before, doc, registry)

    # -- applying a save ------------------------------------------------------

    def _apply(self, before, doc, save: _Save) -> None:
        if self._boot_reconcile_pending:
            # The index was behind when the service started, and no comparison of two saves can tell by what.
            self._update_held(doc, save.registry)
            self._reconcile_since_start()
        elif before is None:
            self._apply_first_settings(doc, save.registry)
        elif save.changes is not None:
            self._apply_changes(doc, save)

    def _apply_first_settings(self, doc, registry) -> None:
        """The service started without valid settings, so every workspace takes these."""
        _event('config_semantic_change', revision=doc.content_sha256[:12], changed_workspaces=0, global_corpus=True,
               staged_restart=False, staged_setup=False)
        self._update_held(doc, registry)
        if registry.enabled_workspaces():
            self._apply_to(EVERY_WORKSPACE)

    def _apply_changes(self, doc, save: _Save) -> None:
        changes, registry, revision = save.changes, save.registry, doc.content_sha256[:12]
        if changes.semantic_noop:
            _event('config_noop', revision=revision)
            return
        _event('config_semantic_change', revision=revision, changed_workspaces=len(changes.changed_workspaces),
               global_corpus=changes.global_corpus_change, staged_restart=changes.staged_restart,
               staged_setup=changes.staged_setup)
        was_held = self._dispatch.held
        if was_held:
            self._update_held(doc, registry)
        scope = _scope_of(changes, registry)
        if scope is not None:
            self._apply_to(scope)
        elif was_held:
            self._dispatch.resume()

    def _apply_to(self, scope: str) -> None:
        """Apply the settings to ``scope`` now, or once a refresh the index needs is done. With automatic sync off the
        save is checked and backed up, and the person decides when to apply it."""
        if self._dispatch.held:
            self._dispatch.park(scope)
        elif automatic_sync():
            self._dispatch.queue(scope)
            _event('config_rebuild_queued', scope=scope)

    def _reconcile_since_start(self) -> None:
        self._boot_reconcile_pending = False
        self._dispatch.park(EVERY_WORKSPACE)
        _event('config_rebuild_queued', scope=EVERY_WORKSPACE, trigger='daemon-start')
        self._dispatch.resume()

    # -- a missing file -------------------------------------------------------

    def _handle_absent(self) -> None:
        """Put the recovery copy back when the settings file is gone."""
        from daecore.workspace.config_transaction import configuration_writer_locks

        try:
            with configuration_writer_locks():
                if file_stamp(self._active_path).exists:
                    return  # Another writer put it back while this look waited for the locks.
                payload, doc = self._recovery_settings()
                if doc is not None and not restore_validated_authority(self._active_path, payload):
                    return  # A text editor did. The next looks take in what it saved.
        except OSError as exc:
            self._report_out_of_reach(exc)
            return
        if doc is None:
            self._report(AuthorityConfigError(
                f'{self._active_path}: configuration authority and its recovery copy are both unavailable'), _RESTORE_FILE)
            return
        _event('config_restored', 'warn', revision=doc.content_sha256[:12])
        # The restored bytes take the route of any other save.
        self._handle_stable_payload(payload)

    def _recovery_settings(self) -> tuple:
        """The recovery copy's bytes and settings. The settings are None without a valid copy."""
        from daecore.workspace.registry import load_registry

        stamp = file_stamp(self._recovery_path)
        if stamp.exists and not stamp.readable:
            raise OSError(f'{self._recovery_path} is not consistently readable')
        payload = read_recovery_copy(self._recovery_path)
        if payload is None:
            return None, None
        try:
            doc = parse_authority_document(payload, source=self._active_path)
            validate_authority_document(doc, load_registry())
        except Exception:  # noqa: BLE001 - an invalid recovery copy is no recovery copy
            return payload, None
        return payload, doc

    # -- an index that needs a refresh first ----------------------------------

    def _hard_refresh_pending_for_document(self, doc, registry) -> bool:
        from daecore.config import config_from_authority, hard_refresh_required

        return hard_refresh_required(config_from_authority(doc, registry=registry))

    def _corpus_revision_is_applied(self, doc, registry) -> bool:
        from daecore.config import config_from_authority, corpus_revision_is_applied

        return corpus_revision_is_applied(config_from_authority(doc, registry=registry))

    def _index_is_behind(self, doc, registry) -> bool:
        """Whether an enabled workspace may still lack these settings. An unreadable record counts as behind."""
        if not registry.enabled_workspaces():
            return False
        try:
            return not self._corpus_revision_is_applied(doc, registry)
        except Exception:  # noqa: BLE001 - applying them again repairs the record
            return True

    def _update_held(self, doc, registry) -> None:
        try:
            self._dispatch.held = self._hard_refresh_pending_for_document(doc, registry)
        except Exception:  # noqa: BLE001 - what cannot be read stays held
            self._dispatch.held = True

    def _resume_after_refresh(self) -> None:
        """Go on with held work once a refresh has built an index this release can update."""
        if not self._dispatch.held:
            return
        try:
            from daecore.config import load_authority_document
            from daecore.workspace.registry import load_registry

            doc, registry = load_authority_document(), load_registry()
            validate_authority_document(doc, registry)
            self._update_held(doc, registry)
            if self._dispatch.held:
                return
            if self._corpus_revision_is_applied(doc, registry):
                self._dispatch.forget()  # The refresh applied them.
        except Exception:  # noqa: BLE001 - the next look tries again
            return
        self._dispatch.resume()

    def _report_out_of_reach(self, exc: OSError) -> None:
        """Say why the settings could not be taken in now. A later look tries again."""
        if isinstance(exc, TimeoutError):
            # Another process holds the locks while it saves a change, as `daecore add` can for some seconds.
            _event('config_deferred', reason='settings_locked')
        else:
            self._report(exc, _RESTORE_ACCESS)

    def _report(self, exc: BaseException, action: str) -> None:
        _event('config_invalid', 'error', action_hint=action, error_class=exception_text.type_name(exc))


def _event(kind: str, level: str = 'info', **fields) -> None:
    from daecore.observability.event_log import append_reindex_event

    append_reindex_event(kind, level, **fields)


def _scope_of(changes, registry) -> str | None:
    """The enabled workspace that a change concerns, every workspace when it concerns more, or None."""
    enabled = {entry.workspace_id for entry in registry.enabled_workspaces()}
    changed = [scope for scope in changes.changed_workspaces if scope in enabled]
    if len(changed) > 1 or (changes.global_corpus_change and enabled):
        return EVERY_WORKSPACE
    return changed[0] if changed else None


def _settings_at_start(baseline_doc) -> tuple:
    """The settings the service started with and the registered workspaces. Either is None when it cannot be read."""
    from daecore.config import load_authority
    from daecore.workspace.registry import load_registry

    if baseline_doc is not None:
        try:
            return baseline_doc, load_registry()
        except Exception:  # noqa: BLE001 - the first valid save reads it again
            return baseline_doc, None
    registry = None
    try:
        doc = load_authority('ordinary')
        registry = load_registry()
        validate_authority_document(doc, registry)
    except (AuthorityConfigError, OSError, ValueError):
        return None, registry
    return doc, registry


def start_config_observer(*, serving, baseline_doc=None) -> ConfigObserver | None:
    """Watch the settings from what this service started with."""
    baseline, registry = _settings_at_start(baseline_doc)
    watcher = serving.watchers
    observer = ConfigObserver(
        serving=serving,
        baseline_doc=baseline,
        apply_workspace_policy=watcher.apply_workspace_policy,
        apply_all_workspace_policies=watcher.apply_all_workspace_policies,
        hard_refresh_pending=baseline is not None,
    )
    if baseline is not None and registry is not None:
        observer._update_held(baseline, registry)
    observer.start(registry)
    return observer


__all__ = ['ConfigObserver', 'start_config_observer']
