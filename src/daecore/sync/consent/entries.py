"""Write native-source consent: first decisions, and one plan's transitions."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from daecore.memory.consent import (
    LIFECYCLE_DISCONNECTED,
    LIFECYCLE_DISCONNECTING,
    LIFECYCLE_PENDING,
    SourceConsentError,
)
from daecore.memory.native_providers import provider_for_kind
from daecore.sync.consent.contracts import ConnectPlan, DisconnectPlan, entry_revision, mirror_label
from daecore.sync.consent.plans import changed_since_review
from daecore.sync.identity import (
    carried_identity,
    consent_identity_fields,
    mint_native_source_ref,
)
from daecore.workspace.identity import qualified_name


def grant_install_sources(sources: list[Any], *, names: dict[str, str] | None = None) -> None:
    """Persist first-time installation consent as one atomic pending transition."""
    from daecore.memory.consent import (
        consent_state,
        consent_write_guard,
        save_consent_entries,
    )

    if not sources:
        return
    with consent_write_guard():
        entries = consent_state()
        if any(source.consent_key in entries for source in sources):
            raise SourceConsentError(
                'installation consent changed after source selection; rerun install'
            )
        _add_entries(entries, sources, names=names, lifecycle=LIFECYCLE_PENDING)
        save_consent_entries(entries)


def decline_install_sources(sources: list[Any], *, names: dict[str, str] | None = None) -> None:
    """Record sources a person left unticked, so nothing connects them on its own later."""
    from daecore.memory.consent import (
        consent_state,
        consent_write_guard,
        save_consent_entries,
    )

    if not sources:
        return
    with consent_write_guard():
        entries = consent_state()
        connected = sorted(
            str(entries[key].get('source_ref'))
            for key in {source.consent_key for source in sources}
            if entries.get(key, {}).get('enabled') is True
        )
        if connected:
            raise SourceConsentError(
                f"{', '.join(connected)} connected while setup was open, so leaving it "
                'unticked did not apply; use `daecore sync disconnect` to remove it'
            )
        undecided = [source for source in sources if source.consent_key not in entries]
        if undecided:
            _add_entries(entries, undecided, names=names, lifecycle=LIFECYCLE_DISCONNECTED)
            save_consent_entries(entries)


def replace_damaged_connections(chosen: list[Any], declined: list[Any], *, names: dict[str, str] | None = None) -> None:
    """Save the answers a person gave again in place of a damaged connection file, and keep a copy of that file.

    One write replaces the file. Without it for a moment, every refusal
    would be gone and a sync could connect memory the person refused.
    """
    from daecore.memory.consent import (
        DamagedConsentError,
        consent_state,
        consent_write_guard,
        keep_damaged_copy,
        save_consent_entries,
    )

    with consent_write_guard():
        try:
            consent_state()
        except DamagedConsentError:
            pass
        else:
            raise SourceConsentError('the agent memory connections changed while setup was open; rerun `daecore setup`')
        entries: dict[str, dict[str, Any]] = {}
        _add_entries(entries, declined, names=names, lifecycle=LIFECYCLE_DISCONNECTED)
        _add_entries(entries, chosen, names=names, lifecycle=LIFECYCLE_PENDING)
        keep_damaged_copy()
        save_consent_entries(entries)


def connect_registered_workspaces(sources: list[Any], registry: Any | None) -> tuple[str, ...]:
    """Connect workspace memory nobody has decided about, and return the keys connected.

    Registering a folder already said yes to that project, so its agent memory
    takes no second approval. Any existing entry is a decision, a disconnection
    included, and stands. That covers every folder it lists, even after
    regrouping gives one a new key: connecting it would override a no or mirror
    the folder twice. Disabling a workspace pauses it, so it connects nothing.
    Folders outside a workspace keep waiting for a person.
    """
    from daecore.memory.consent import (
        consent_state,
        consent_write_guard,
        save_consent_entries,
    )

    workspaces = registry.enabled_workspaces() if registry is not None else ()
    names = {entry.workspace_id: entry.display_name for entry in workspaces}
    with consent_write_guard():
        entries = consent_state()
        keys = _undecided_keys([source for source in sources if source.workspace_id in names], entries)
        if keys:
            _add_entries(
                entries,
                [source for source in sources if source.consent_key in keys],
                names=names,
                lifecycle=LIFECYCLE_PENDING,
            )
            save_consent_entries(entries)
    return tuple(sorted(keys))


def follow_workspaces(sources: Iterable[Any]) -> None:
    """Move each connection to the workspace a scan placed its folders in.

    A workspace that was removed and added again, or replaced by one that
    holds the same project, has a new id. The connection, or the refusal,
    goes with the project. A refusal made outside any workspace stays outside:
    it covers the folders it lists, not a workspace added later.
    """
    from daecore.memory.consent import (
        consent_state,
        consent_write_guard,
        save_consent_entries,
    )

    placed = {source.consent_key: source.workspace_id for source in sources if source.workspace_id is not None}

    def moved(entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            entry for key, entry in entries.items()
            if placed.get(key, entry['workspace_id']) != entry['workspace_id']
            and (entry['enabled'] or entry['workspace_id'] is not None)
        ]

    if not moved(consent_state()):
        return
    with consent_write_guard():
        entries = consent_state()
        for entry in moved(entries):
            others = {other['source_ref'] for other in entries.values() if other is not entry}
            entries[entry['consent_key']] = _in_workspace(entry, placed[entry['consent_key']], others)
        save_consent_entries(entries)


def _in_workspace(entry: dict[str, Any], workspace_id: str, taken: set[str]) -> dict[str, Any]:
    """The entry under another workspace, with its name kept unless another source there has it."""
    from daecore.memory.consent import utc_timestamp

    ref, source_id = entry['source_ref'], entry['source_id']
    if not provider_for_kind(entry['kind']).valid_source_ref(ref, source_id=source_id, workspace_id=workspace_id):
        ref = qualified_name(ref.rpartition('@')[0], workspace_id)
    if ref in taken:
        ref = mint_native_source_ref(kind=entry['kind'], consent_key=entry['consent_key'], source_id=source_id)
    return {**entry, 'workspace_id': workspace_id, 'source_ref': ref, 'updated_at': utc_timestamp()}


def _undecided_keys(sources: list[Any], entries: dict[str, dict[str, Any]]) -> set[str]:
    """Sources that hold files, have no entry and share no folder with one that has."""
    from daecore.workspace.identity import root_key

    listed = {root_key(path) for entry in entries.values() for path in entry.get('source_paths') or ()}
    undecided = [source for source in sources if source.consent_key not in entries]
    held = {source.consent_key for source in undecided if root_key(source.path) in listed}
    return {source.consent_key for source in undecided if source.files} - held


def _add_entries(
    entries: dict[str, dict[str, Any]],
    sources: list[Any],
    *,
    names: dict[str, str] | None,
    lifecycle: str,
) -> None:
    """Add one new consent entry per source; the caller holds the write guard and saves."""
    from daecore.sync.discovery import DamagedDiscoveryError, read_native_discovery

    grouped: dict[str, list[Any]] = {}
    for source in sources:
        grouped.setdefault(source.consent_key, []).append(source)
    try:
        discovered = {row.consent_key: row for row in read_native_discovery()}
    except DamagedDiscoveryError:
        discovered = {}
    for consent_key, source_group in grouped.items():
        plan = _first_plan(source_group, discovered.get(consent_key), names or {})
        entries[consent_key] = _next_entry(plan, previous={}, lifecycle=lifecycle)


def _first_plan(source_group: list[Any], discovered: Any, names: dict[str, str]) -> ConnectPlan:
    """The plan a first decision writes, under the identity discovery already gave the source, if any."""
    source = source_group[0]
    workspace = names.get(source.workspace_id or '')
    identity = consent_identity_fields(
        kind=source.kind,
        consent_key=source.consent_key,
        workspace_display=workspace,
        workspace_id=source.workspace_id,
        existing=carried_identity(discovered, source.workspace_id),
    )
    paths = tuple(sorted({str(item.path) for item in source_group}))
    return ConnectPlan(
        source_ref=identity['source_ref'],
        source_id=identity['source_id'],
        consent_key=source.consent_key,
        kind=source.kind,
        paths=paths,
        segments=tuple(sorted((str(item.path), str(getattr(item, 'segment_key', ''))) for item in source_group)),
        workspace_id=source.workspace_id,
        display_attribution=provider_for_kind(source.kind).display_name if workspace is None else workspace,
        already_current=False,
        mirror_path=mirror_label(source.kind, paths),
        consent_revision=entry_revision(None),
        fingerprint='',
        file_count=sum(len(item.files) for item in source_group),
    )


def write_transition(plan: ConnectPlan | DisconnectPlan, *, lifecycle: str, expected_revision: str) -> str:
    """Save one plan's next consent entry over the reviewed one, and return the new entry's revision."""
    from daecore.memory.consent import (
        NativeConsentError,
        consent_state,
        consent_write_guard,
        save_consent_entries,
    )
    from daecore.sync.discovery import NativeDiscoveryError

    try:
        with consent_write_guard():
            entries = consent_state()
            previous = dict(entries.get(plan.consent_key) or {})
            if entry_revision(previous or None) != expected_revision:
                raise changed_since_review(plan.source_ref)
            if not previous and _enabled(lifecycle):
                _require_discovered(plan)
            entry = _next_entry(plan, previous=previous, lifecycle=lifecycle)
            entries[plan.consent_key] = entry
            save_consent_entries(entries)
            return entry_revision(entry)
    except SourceConsentError:
        raise
    except (NativeConsentError, NativeDiscoveryError, OSError, TimeoutError) as exc:
        raise SourceConsentError(
            f'consent state for {plan.source_ref} could not be updated: {exc}'
        ) from exc


def _require_discovered(plan: ConnectPlan | DisconnectPlan) -> None:
    """Discovery owns the identity until this first grant. Its writer takes the consent lock too, so this check
    cannot go stale before the grant is saved."""
    from daecore.sync.discovery import read_native_discovery

    found = {(row.source_id, row.source_ref) for row in read_native_discovery() if row.consent_key == plan.consent_key}
    if (plan.source_id, plan.source_ref) not in found:
        raise changed_since_review(plan.source_ref)


def read_entry(consent_key: str) -> dict[str, Any]:
    from daecore.memory.consent import NativeConsentError, consent_state

    try:
        return dict(consent_state().get(consent_key) or {})
    except (NativeConsentError, OSError) as exc:
        raise SourceConsentError(
            f'native consent state could not be confirmed: {exc}'
        ) from exc


def _enabled(lifecycle: str) -> bool:
    return lifecycle not in {LIFECYCLE_DISCONNECTING, LIFECYCLE_DISCONNECTED}


def _next_entry(
    plan: ConnectPlan | DisconnectPlan, *, previous: dict[str, Any], lifecycle: str,
) -> dict[str, Any]:
    from daecore.memory.consent import utc_timestamp

    identity = consent_identity_fields(
        kind=plan.kind,
        consent_key=plan.consent_key,
        workspace_display=plan.display_attribution,
        workspace_id=plan.workspace_id,
        existing={**previous, 'source_id': plan.source_id, 'source_ref': plan.source_ref},
    )
    now = utc_timestamp()
    entry = {
        **previous,
        **identity,
        'kind': plan.kind,
        'enabled': _enabled(lifecycle),
        'source_paths': list(plan.paths),
        'source_segments': dict(plan.segments),
        'workspace_id': plan.workspace_id,
        'consent_key': plan.consent_key,
        'lifecycle': lifecycle,
        'consented_at': previous.get('consented_at') or now,
        'updated_at': now,
    }
    if lifecycle == LIFECYCLE_DISCONNECTED:
        entry['disconnected_at'] = now
        entry['imported_count'] = 0
    else:
        entry.pop('disconnected_at', None)
    return entry
