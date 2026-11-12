"""Import native Claude Code / Codex memory files into Daecore memory.

This is the cross-runtime import path. It intentionally reads only
the dedicated host memory directories:

* ``projects/<encoded-project>/memory/`` under Claude Code's configuration
  folder, and the folder ``autoMemoryDirectory`` names in its user settings
* ``memories/`` and ``memories_v2/`` under ``$CODEX_HOME`` or ``~/.codex``

It does not scan rule files, instructions, skills or arbitrary project docs.

Imports land as Daecore generated-memory records. They are normalized through
the universal parser so large or structured native files become stable memory
chunks, but they are not embedded into the canonical corpus SQLite index
during import; recall consumes them through the generated-memory store.

The implementation lives in this package's modules. `discovery` runs every
provider's finder in one bounded pass; `claude` and `codex` find each host's
folders, and `claude` also places them in workspaces. `store_rules` says which
files in a store are memory, and `folder_scan` reads one folder as it is now.
`consented_routes` turns the folders consent already names into sources.
`mapping` owns file parsing, identity matching and record construction, and
`reconcile` owns mirror convergence. Consent lives in `daecore.memory.consent`.
This initializer is the package's whole interface: code outside it, tests
included, imports only this.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore.memory import consent as _consent
from daecore.memory.mirrored_documents import MAX_NATIVE_MEMORY_BYTES
from daecore.memory.native_folders import settle_folders
from daecore.memory.native_import.consented_routes import (
    consented_native_memory_routes,
    refresh_consented_native_memory_sources,
    select_consented_native_memory_sources,
)
from daecore.memory.native_import.contracts import (
    NativeImportReport,
    NativeMemoryChunk,
    NativeMemoryFile,
    NativeMemorySource,
    NativeReconciliation,
    SkippedItem,
)
from daecore.memory.native_import.discovery import discover_native_memory_sources
from daecore.memory.native_import.folder_scan import (
    is_importable_native_memory_file,
    refresh_native_memory_source,
)
from daecore.memory.native_import.mapping import _import_file
from daecore.memory.native_import.reconcile import (
    _new_reconciliation,
    _reconcile_native_records,
)
from daecore.memory.store import MemoryStore, StoreNotProvisionedError
from daecore.workspace.identity import root_key


def native_mirror_record_ids(
    config: Any,
    consent_key: str,
) -> tuple[str, ...]:
    """Return exact record ids for one native consent unit, held rows included."""

    try:
        store = MemoryStore(config, create=False)
    except StoreNotProvisionedError:
        return ()
    try:
        return store.database.read_native_mirror_record_ids(consent_key)
    finally:
        store.close()


def remove_native_mirror(
    config: Any,
    consent_key: str,
    record_ids: tuple[str, ...],
) -> int:
    """Delete exactly the operator-reviewed family set after consent is revoked.

    The caller owns consent revocation. This function deletes only the exact
    mirror population approved by the caller.
    """

    consent = _consent.consent_state().get(consent_key)
    if consent is None:
        if record_ids:
            raise ValueError(
                'native import consent changed after removal planning; re-run the plan'
            )
        return 0
    if (
        consent.get('enabled') is True
        or consent.get('lifecycle') not in {'disconnecting', 'disconnected'}
    ):
        raise ValueError(
            'native import consent must be revoked before mirror cleanup'
        )
    try:
        store = MemoryStore(config, create=False)
    except StoreNotProvisionedError:
        if record_ids:
            raise ValueError(
                'native mirror store changed after removal planning; re-run the plan'
            ) from None
        return 0
    try:
        with store._locked():
            return store.database.commit_native_mirror_removal(
                consent_key,
                set(record_ids),
            )
    finally:
        store.close()


def _report_blocked_files(paths: set[Path], report: NativeImportReport) -> None:
    for blocked_path in sorted(paths):
        try:
            blocked_size = blocked_path.stat().st_size
        except OSError as exc:
            report.errors.append(f'{blocked_path}: {exception_text.reason(exc)}')
        else:
            if blocked_size > MAX_NATIVE_MEMORY_BYTES:
                report.skipped.append(SkippedItem(
                    blocked_path,
                    f'{blocked_size} bytes is over the {MAX_NATIVE_MEMORY_BYTES}-byte limit for one file',
                ))
            else:
                report.errors.append(f'{blocked_path}: source file could not be read safely')


def import_native_memory_sources(
    config: Any,
    sources: list[NativeMemorySource] | tuple[NativeMemorySource, ...],
    *,
    touch_unchanged: bool = True,
    store: Any = None,
    reconciliation: NativeReconciliation | None = None,
    complete_source_set: bool = True,
    mutation_scope: (
        Callable[
            [NativeMemorySource, NativeMemoryFile | None],
            AbstractContextManager[None],
        ]
        | None
    ) = None,
) -> NativeImportReport:
    """Import selected native-memory sources into the generated-memory store.

    This path is fail-open per file: unreadable files are recorded in the
    report and do not abort the install flow.

    ``store``: reuse a caller-owned store instead of opening a fresh one. The
    daemon passes its singleton to reuse its connections and lock. Projection
    obligations commit in the canonical outbox and survive either store's close.

    ``touch_unchanged=False`` preserves an existing successful scan receipt
    byte-for-byte when every selected source is unchanged. Install uses that
    mode so an already-ready rerun remains non-mutating; explicit sync keeps
    the default timestamped scan receipt.

    ``complete_source_set=False`` marks a watcher-sized refresh containing
    only the changed physical directory. Its successful receipt merges that
    route into the saved consent inventory instead of replacing unscanned
    sibling directories. A pending source stays pending until a full-source
    reconciliation completes. Full discovery and catch-up keep the default.

    ``mutation_scope`` lets a daemon caller admit each source file as one
    externally coordinated mutation unit. It is entered once per file and
    once more with ``item=None`` for that logical source's reconciliation and receipt.
    The default keeps direct import behavior unchanged.

    A folder proved gone fails nothing: it waits in ``report.waiting_folders``
    until it leaves. A source that loses its last folder lands in
    ``report.gone_sources`` with nothing changed, for a caller that can
    disconnect it; any other caller's report simply repeats at the next sync.
    """
    owned_store = store is None
    store = store or MemoryStore(config)
    try:
        reconciliation = reconciliation or _new_reconciliation(config)
        grouped_sources: dict[str, list[NativeMemorySource]] = {}
        for source in sources:
            grouped_sources.setdefault(source.consent_key, []).append(source)
        report = NativeImportReport(
            sources_detected=len(grouped_sources),
            sources_selected=len(grouped_sources),
            files_seen=sum(len(source.files) for source in sources),
        )
        from daecore.memory.consent import source_transition_guard

        for consent_key, source_group in grouped_sources.items():
            selected = _consent.consent_state().get(consent_key)
            if not selected or selected.get('enabled') is not True:
                report.errors.append(f'{consent_key}: native source is not connected')
                continue
            source_id = selected['source_id']
            with source_transition_guard(source_id):
                consents = _consent.consent_state()
                current_consent = consents.get(consent_key)
                if (not current_consent or current_consent.get('enabled') is not True
                        or current_consent['source_id'] != source_id):
                    report.errors.append(
                        f'{consent_key}: native source is not connected'
                    )
                    continue
                reproject_unchanged = current_consent.get('lifecycle') == 'pending'
                changed_before = report.changed_records
                errors_before = len(report.errors)
                seen_record_ids: set[str] = set()
                blocked_source_paths: set[Path] = set()
                reconciliation_complete = True
                for source in source_group:
                    for item in source.files:
                        unit = (
                            mutation_scope(source, item)
                            if mutation_scope is not None
                            else nullcontext()
                        )
                        with unit:
                            try:
                                skipped_before = len(report.skipped)
                                imported, file_complete = _import_file(
                                    store, source, item, report, source_id=source_id,
                                    reproject_unchanged=reproject_unchanged,
                                )
                                seen_record_ids.update(imported)
                                if not file_complete:
                                    # Its earlier mirrors stay either way. Only a
                                    # failure that a retry could repair, not a size
                                    # refusal, keeps the source pending.
                                    blocked_source_paths.add(item.path)
                                    if len(report.skipped) == skipped_before:
                                        reconciliation_complete = False
                            except Exception as exc:  # noqa: BLE001 - fail-open import surface
                                report.errors.append(
                                    f'{item.path}: {exception_text.reason(exc)}'
                                )
                                blocked_source_paths.add(item.path)
                                reconciliation_complete = False
                representative = source_group[0]
                final_unit = (
                    mutation_scope(representative, None)
                    if mutation_scope is not None
                    else nullcontext()
                )
                with final_unit:
                    source_group = settle_folders(source_group, consents)
                    expired = {
                        root_key(route.path) for route in source_group
                        if route.absence is not None and route.absence.expired
                    }
                    if expired and expired >= {
                        root_key(path) for path in (
                            *current_consent['source_paths'], *(route.path for route in source_group),
                        )
                    }:
                        report.gone_sources.append(consent_key)
                        continue
                    report.waiting_folders.update({
                        route.path: route.absence.leaves_at for route in source_group
                        if route.absence is not None and not route.absence.expired
                    })
                    # Judged after the folders settle: a root proved gone is no
                    # longer a file that could not be read.
                    blocked_files = {Path(path) for route in source_group for path in route.blocked_files}
                    _report_blocked_files(blocked_files, report)
                    blocked_source_paths |= blocked_files
                    # A folder proved gone owes nothing more; an outage still does.
                    reconciliation_complete = reconciliation_complete and all(
                        route.absence is not None or (route.readable and route.scan_complete)
                        for route in source_group
                    )
                    imported_count = _reconcile_native_records(
                        store,
                        tuple(source_group),
                        seen_record_ids,
                        blocked_source_paths,
                        report,
                        reconciliation=reconciliation,
                        source_id=source_id,
                        reproject_unchanged=reproject_unchanged,
                    )
                    report.left_folders.extend(route.path for route in source_group
                                               if root_key(route.path) in expired)
                    prior_receipt = current_consent
                    complete = (
                        reconciliation_complete
                        and len(report.errors) == errors_before
                    )
                    if complete and (
                        touch_unchanged
                        or (complete_source_set and reproject_unchanged)
                        or report.changed_records > changed_before
                        or not prior_receipt.get('last_indexed_at')
                        or type(prior_receipt.get('imported_count')) is not int
                    ):
                        _consent.record_import_complete(
                            source_group,
                            imported_count=imported_count,
                            complete_source_set=complete_source_set,
                            departed=expired,
                        )
        return report
    finally:
        if owned_store:
            store.close()


__all__ = [
    'NativeImportReport',
    'NativeMemoryChunk',
    'NativeMemoryFile',
    'NativeMemorySource',
    'NativeReconciliation',
    'SkippedItem',
    'consented_native_memory_routes',
    'discover_native_memory_sources',
    'import_native_memory_sources',
    'is_importable_native_memory_file',
    'native_mirror_record_ids',
    'remove_native_mirror',
    'refresh_consented_native_memory_sources',
    'refresh_native_memory_source',
    'select_consented_native_memory_sources',
]
