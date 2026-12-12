"""Give a reconnected agent-memory source back the identity its kept memory carries, then import it.

An uninstall that keeps memory keeps the store but not the consent and discovery files naming each source's
identity, so connecting the source again mints a new one. Its kept memories, and every citation of them, still
name the old one. Before each import, a connected source whose memories carry exactly one other identity takes it
back: any memory written under the new identity moves to it, then consent and discovery name it. A source whose
memories carry several other identities is the user's to resolve: they stay hidden and the import skips it.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any, NamedTuple


def import_native_sources(config: Any, sources: Sequence[Any], *, store: Any = None, **options: Any) -> Any:
    """Import native-memory sources as `import_native_memory_sources` does, each under the identity its kept
    memory carries; a source that cannot take one back is skipped, with its reason in the report's errors."""
    from daecore.memory.native_import import import_native_memory_sources
    from daecore.memory.store import MemoryStore

    owned_store = store is None
    store = store or MemoryStore(config)
    try:
        refused = reattach_sources(store, sources, mutation_scope=options.get('mutation_scope'))
        report = import_native_memory_sources(
            config, [source for source in sources if source.consent_key not in refused], store=store, **options,
        )
        report.errors.extend(refusal.reason for refusal in refused.values())
        report.needs_user.extend(refusal.reason for refusal in refused.values() if not refusal.retry_helps)
        return report
    finally:
        if owned_store:
            store.close()


class Refusal(NamedTuple):
    """Why a source cannot take back its identity, and whether importing again could change that."""

    reason: str
    retry_helps: bool


def reattach_sources(
    store: Any, sources: Sequence[Any], *, mutation_scope: Callable[[Any, Any], Any] | None = None,
) -> dict[str, Refusal]:
    """Give each connected source the identity its kept memory carries; return why, by consent key, for each
    source that cannot take one back."""
    from daecore import exception_text
    from daecore.memory.consent import SourceTransitionBusy, consent_state

    first: dict[str, Any] = {}
    for source in sources:
        first.setdefault(source.consent_key, source)
    refused = {}
    for consent_key, source in first.items():
        try:
            reason = _reattach(store, consent_key, source, mutation_scope)
        except SourceTransitionBusy:
            raise
        except Exception as exc:  # noqa: BLE001 - one source's failure leaves the others to import
            # The move is one transaction and consent changes before discovery, so the next import tries again.
            ref = consent_state().get(consent_key, {}).get('source_ref', consent_key)
            refused[consent_key] = Refusal(
                f'{ref}: its kept agent memory could not take back its identity: {exception_text.reason(exc)}', True)
            continue
        if reason is not None:
            # Each refusal names what the user does; importing again finds the same memory.
            refused[consent_key] = Refusal(reason, False)
    return refused


def _reattach(store: Any, consent_key: str, source: Any, mutation_scope) -> str | None:
    from daecore.memory.consent import consent_state, source_transition_guard
    from daecore.memory.native_import import (
        move_native_source,
        native_paths_outside,
        native_source_identities,
    )
    from daecore.workspace.scope import command_argument

    entry = consent_state().get(consent_key)
    if not entry or entry.get('enabled') is not True:
        return None
    current = entry['source_id']
    # The same order as an import: the source's transition guard, then its mutation unit, then the store.
    with source_transition_guard(current):
        entry = consent_state().get(consent_key)
        if not entry or entry.get('enabled') is not True or entry['source_id'] != current:
            return None  # Disconnected, or given its identity back, meanwhile.
        others = native_source_identities(store, consent_key) - {current}
        if not others:
            return None
        ref = entry['source_ref']
        selector = command_argument(ref)
        if len(others) > 1:
            return (
                f'{ref}: the agent memory kept from earlier installs carries {len(others)} source identities, so '
                f'it stays hidden; `daecore sync disconnect {selector}` removes it, and '
                f'`daecore sync connect {selector}` then mirrors the folder again'
            )
        [retained] = others
        # A held memory cannot be read to check its folder, and keeps its identity whatever moves: once released,
        # it could show a folder not approved again or name a second identity.
        if native_source_identities(store, consent_key, held=True):
            return f'{ref}: some of its kept agent memory is held for repair, so it stays hidden until released'
        # Memory kept from a folder this connection does not include was not approved again.
        if outside := native_paths_outside(store, consent_key, entry.get('source_paths') or ()):
            return (
                f'{ref}: its kept agent memory also comes from {len(outside)} file(s) outside the folders this '
                f'connection includes, such as {outside[0]}, so it stays hidden; register the project that holds '
                'those folders with `daecore add`, and they connect as one source'
            )
        with mutation_scope(source, None) if mutation_scope is not None else nullcontext():
            # Memory written under the new identity since connecting moves first. A crash after the move leaves
            # consent naming an identity no memory carries, which the next import puts right.
            move_native_source(store, consent_key, current, retained)
            _name_identity(consent_key, retained)
    return None


def _name_identity(consent_key: str, source_id: str) -> None:
    """Name the identity in consent, then in discovery, keeping the source's name when it still fits."""
    from daecore.memory.consent import (
        LIFECYCLE_PENDING,
        consent_state,
        consent_write_guard,
        save_consent_entries,
    )
    from daecore.memory.native_providers import validate_provider_identity
    from daecore.sync.discovery import rename_discovered_source
    from daecore.sync.identity import consent_identity_fields

    with consent_write_guard():
        entries = consent_state()
        entry = entries[consent_key]
        provider = validate_provider_identity(str(entry['kind']), consent_key)
        workspace_id = entry.get('workspace_id')
        ref = entry['source_ref']
        # A workspace's source is named by the workspace; an unregistered one by its identity.
        keeps_ref = provider.valid_source_ref(ref, source_id=source_id, workspace_id=workspace_id)
        identity = consent_identity_fields(
            kind=str(entry['kind']), consent_key=consent_key, workspace_id=workspace_id,
            existing={'source_id': source_id, 'source_ref': ref if keeps_ref else None},
        )
        # Pending until an import completes, which shows every kept memory to search again.
        entries[consent_key] = {**entry, **identity, 'lifecycle': LIFECYCLE_PENDING}
        # Consent is the identity authority, so it changes first: a crash before discovery follows leaves the next
        # scan to name it.
        save_consent_entries(entries)
        rename_discovered_source(consent_key, **identity)


__all__ = ['Refusal', 'import_native_sources', 'reattach_sources']
