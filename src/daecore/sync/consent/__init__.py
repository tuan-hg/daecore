"""Shared native-source consent and disconnect transactions.

Installation and ``sync connect`` grant consent through this planner, and a
sync grants it for an enabled workspace's own memory, which registering the
folder already approved. Disconnect revokes recall eligibility before mirror
cleanup. Expensive discovery and import run outside the consent writer lock.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from typing import Any

from daecore.memory.consent import (
    LIFECYCLE_CURRENT,
    LIFECYCLE_DISCONNECTED,
    LIFECYCLE_DISCONNECTING,
    LIFECYCLE_PENDING,
    SourceConsentError,
    source_transition_guard,
)
from daecore.sync.consent.contracts import ConnectPlan, ConsentOutcome, DisconnectPlan
from daecore.sync.consent.entries import (
    connect_registered_workspaces,
    decline_install_sources,
    grant_install_sources,
    read_entry,
    write_transition,
)
from daecore.sync.consent.plans import (
    plan_connect,
    plan_disconnect,
    revalidate_connect,
    revalidate_disconnect,
)


def apply_connect(plan: ConnectPlan) -> ConsentOutcome:
    """Grant consent if needed, then perform the first or unfinished mirror."""
    with source_transition_guard(plan.source_id):
        plan, sources = revalidate_connect(plan)
        if plan.already_current:
            return ConsentOutcome(
                plan=plan,
                reconciled=True,
                lifecycle=LIFECYCLE_CURRENT,
                detail='already consented and current',
            )
        write_transition(plan, lifecycle=LIFECYCLE_PENDING, expected_revision=plan.consent_revision)
        try:
            report = _import_sources(sources)
        except Exception as exc:  # noqa: BLE001 - consent already committed
            return _unfinished(
                _named_now(plan), LIFECYCLE_PENDING, [str(exc)],
                f'consent committed; initial reconciliation failed: {exc}',
            )
        # A source that took back the identity its kept memory carries can have a new name.
        return _mirrored(_named_now(plan), report)


def _mirrored(plan: ConnectPlan, report: Any) -> ConsentOutcome:
    """What the first or unfinished mirror came to."""
    errors = [str(error) for error in getattr(report, 'errors', ()) or ()]
    if int(getattr(report, 'transient_unavailable_sources', 0) or 0):
        errors.append('some memory folders could not be fully read')
    if errors:
        outcome = _unfinished(
            plan, LIFECYCLE_PENDING, errors, 'consent committed; initial reconciliation is incomplete')
        return replace(outcome, retry_helps=report.retry_helps)
    try:
        current = read_entry(plan.consent_key)
    except SourceConsentError as exc:
        return _unfinished(
            plan, LIFECYCLE_PENDING, [str(exc)],
            'initial mirror completed; its final state could not be confirmed',
        )
    if current.get('enabled') is not True or current.get('lifecycle') != LIFECYCLE_CURRENT:
        raise SourceConsentError(
            f'source {plan.source_ref} changed while its mirror was being built; '
            'rerun the command'
        )
    # A skipped file is a warning: the source is current without that item.
    skipped = ''.join(f'; skipped {item}' for item in getattr(report, 'skipped', ()) or ())
    return ConsentOutcome(
        plan=plan,
        reconciled=True,
        lifecycle=LIFECYCLE_CURRENT,
        detail='consented and mirrored' + skipped,
    )


def _unfinished(
    plan: ConnectPlan | DisconnectPlan, lifecycle: str, errors: list[str], detail: str,
) -> ConsentOutcome:
    return ConsentOutcome(plan=plan, reconciled=False, lifecycle=lifecycle, detail=detail, errors=errors)


def _named_now(plan: ConnectPlan) -> ConnectPlan:
    """The plan under the identity its consent names now, which reattaching kept memory can change."""
    from daecore.memory.consent import consent_state

    try:
        entry = consent_state().get(plan.consent_key) or {}
    except Exception:  # noqa: BLE001 - the outcome keeps the name it planned; its own error says why
        return plan
    if entry.get('source_id') and entry.get('source_ref'):
        return replace(plan, source_id=entry['source_id'], source_ref=entry['source_ref'])
    return plan


def apply_disconnect(plan: DisconnectPlan) -> ConsentOutcome:
    """Revoke eligibility first, then remove only Daecore's mirror."""
    with source_transition_guard(plan.source_id):
        plan = revalidate_disconnect(plan)
        if plan.already_disconnected:
            return ConsentOutcome(
                plan=plan,
                reconciled=True,
                lifecycle=LIFECYCLE_DISCONNECTED,
                detail='already disconnected with no residue',
            )
        revision = write_transition(
            plan, lifecycle=LIFECYCLE_DISCONNECTING, expected_revision=plan.consent_revision)
        try:
            _delete_mirror(plan)
        except Exception as exc:  # noqa: BLE001 - never restore consent
            return _unfinished(
                plan, LIFECYCLE_DISCONNECTING, [str(exc)],
                f'consent revoked; mirror cleanup is incomplete: {exc}',
            )
        try:
            write_transition(plan, lifecycle=LIFECYCLE_DISCONNECTED, expected_revision=revision)
        except SourceConsentError as exc:
            return _unfinished(
                plan, LIFECYCLE_DISCONNECTING, [str(exc)],
                'mirror removed; disconnect status is still pending confirmation',
            )
        return ConsentOutcome(
            plan=plan,
            reconciled=True,
            lifecycle=LIFECYCLE_DISCONNECTED,
            detail='disconnected; original source files were not changed',
        )


def unfinished_disconnections() -> tuple[str, ...]:
    """The references of sources whose consent is revoked but whose mirror remains."""
    from daecore.memory.consent import consent_state

    return tuple(
        str(entry['source_ref']) for entry in consent_state().values()
        if entry.get('lifecycle') == LIFECYCLE_DISCONNECTING
    )


def iter_disconnection_errors(consent_keys: Iterable[str]) -> Iterator[str]:
    """Disconnect gone sources, yielding failures before the next source can defer the pass.

    With its folders gone this is an ordinary disconnect: the mirror goes, the
    entry stands as a decision, and a folder that returns waits for `sync connect`.
    The report that named a source can be stale by now, so its absence is proved
    again under the lock that admits the disconnection. A disconnection that
    stopped partway finishes here first, because import no longer selects it and
    nothing else comes back to it.
    """
    from daecore.memory.consent import consent_state

    for source_ref in unfinished_disconnections():
        yield from apply_disconnect(plan_disconnect(source_ref)).errors
    entries = consent_state()
    for consent_key in consent_keys:
        entry = entries.get(consent_key)
        if entry is None:
            continue
        with source_transition_guard(entry['source_id']):
            if _every_folder_gone(consent_key):
                yield from apply_disconnect(plan_disconnect(entry['source_ref'])).errors


def _every_folder_gone(consent_key: str) -> bool:
    from daecore.memory.consent import consent_state
    from daecore.memory.native_folders import settle_folders
    from daecore.memory.native_import import (
        consented_native_memory_routes,
        refresh_native_memory_source,
    )

    routes = [
        refresh_native_memory_source(route)
        for route in consented_native_memory_routes() if route.consent_key == consent_key
    ]
    settled = settle_folders(routes, consent_state())
    return bool(settled) and all(
        route.absence is not None and route.absence.expired for route in settled
    )


def _import_sources(sources: list[Any]):
    from daecore.config import load_config
    from daecore.sync.reattach import import_native_sources

    return import_native_sources(load_config(), sources)


def _delete_mirror(plan: DisconnectPlan) -> None:
    from daecore.config import load_config
    from daecore.memory.native_import import remove_native_mirror

    remove_native_mirror(load_config(), plan.consent_key, plan.record_ids)


__all__ = [
    'ConnectPlan',
    'ConsentOutcome',
    'DisconnectPlan',
    'SourceConsentError',
    'apply_connect',
    'apply_disconnect',
    'connect_registered_workspaces',
    'decline_install_sources',
    'grant_install_sources',
    'iter_disconnection_errors',
    'plan_connect',
    'plan_disconnect',
    'unfinished_disconnections',
]
