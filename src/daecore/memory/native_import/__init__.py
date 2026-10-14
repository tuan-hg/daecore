"""Import native Claude Code / Codex memory files into Daecore memory.

This is the cross-runtime import path. It intentionally reads only
the dedicated host memory directories:

* ``~/.claude/projects/<encoded-project>/memory/``
* ``~/.codex/memories/`` or ``$CODEX_HOME/memories/``

It does not scan rule files, instructions, skills, rollout summaries, or
arbitrary project docs.

Imports land as Daecore generated-memory records. They are normalized through
the universal parser so large or structured native files become stable memory
chunks, but they are not embedded into the canonical corpus SQLite index
during import; recall consumes them through the generated-memory store.

The implementation lives in this package's modules: `discovery` finds and scans
each provider's files and maps them to workspaces; `mapping` owns file parsing,
identity matching and record construction; and `reconcile` owns mirror
convergence. Consent lives in `daecore.memory.consent`. This initializer is the
package's whole interface: code outside it, tests included, imports only this.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from daecore import exception_text
from daecore.memory import consent as _consent
from daecore.memory.mirrored_documents import MAX_NATIVE_MEMORY_BYTES
from daecore.memory.native_import.contracts import (
    NativeImportReport,
    NativeMemoryChunk,
    NativeMemoryFile,
    NativeMemorySource,
    NativeReconciliation,
    SkippedItem,
)
from daecore.memory.native_import.discovery import (  # noqa: F401
    consented_native_memory_routes,
    discover_native_memory_sources,
    is_importable_native_memory_file,
    refresh_consented_native_memory_sources,
    refresh_native_memory_source,
    select_consented_native_memory_sources,
)
from daecore.memory.native_import.mapping import _import_file
from daecore.memory.native_import.reconcile import (
    _new_reconciliation,
    _reconcile_native_records,
)
from daecore.memory.store import MemoryStore, StoreNotProvisionedError
from daecore.paths import home

# Default for `import_native_memory_sources(classifier=...)`: resolve via
# `load_default()`. An explicit instance (seam tests inject a deterministic one)
# or `None` (force the observation-residual degraded path) is used verbatim.
_AUTO_CLASSIFIER: Any = object()


def native_mirror_record_ids(
    config_or_root: Any,
    consent_key: str,
) -> tuple[str, ...]:
    """Return exact record ids for one native consent unit, held rows included."""

    cfg = _memory_store_config(config_or_root)
    try:
        store = MemoryStore(cfg, create=False)
    except StoreNotProvisionedError:
        return ()
    try:
        return store.backend.read_native_mirror_record_ids(consent_key).get(
            consent_key,
            (),
        )
    finally:
        store.close()


def remove_native_mirror(
    config_or_root: Any,
    consent_key: str,
    record_ids: tuple[str, ...],
) -> int:
    """Delete exactly the operator-reviewed family set after consent is revoked.

    The caller owns consent revocation. This function deletes only the exact
    mirror population approved by the caller.
    """

    cfg = _memory_store_config(config_or_root)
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
        store = MemoryStore(cfg, create=False)
    except StoreNotProvisionedError:
        if record_ids:
            raise ValueError(
                'native mirror store changed after removal planning; re-run the plan'
            ) from None
        return 0
    try:
        with store._locked():
            return store.backend.commit_native_mirror_removal(
                consent_key,
                set(record_ids),
            )
    finally:
        store.close()


def import_native_memory_sources(
    config_or_root: Any,
    sources: list[NativeMemorySource] | tuple[NativeMemorySource, ...],
    *,
    classifier: Any = _AUTO_CLASSIFIER,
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
    daemon passes its singleton so imported records enqueue their projection
    obligations on the instance the drainer reads; a throwaway store's
    obligations are discarded with it, leaving imports unrecallable until the
    next refresh.

    ``touch_unchanged=False`` preserves an existing successful scan receipt
    byte-for-byte when every selected source is unchanged. Install uses that
    mode so an already-ready rerun remains non-mutating; explicit sync keeps
    the default timestamped scan receipt.

    ``complete_source_set=False`` marks a watcher-sized refresh containing
    only the changed physical directory. Its successful receipt merges that
    route into the saved consent inventory instead of replacing unscanned
    sibling directories. A pending source stays pending until a full-source
    reconciliation completes. Full discovery and catch-up keep the default.

    Classify-only: `classifier` defaults to the resolved comprehension
    classifier (``load_default()``), threaded down so every imported record's
    routing facets come from the classifier, not the declared `memory_type`.
    Pass an explicit instance (seam tests inject a deterministic one) or ``None``
    to force the observation-residual degraded path.

    ``mutation_scope`` lets a daemon caller admit each source file as one
    externally coordinated mutation unit. It is entered once per file and
    once more with ``item=None`` for that logical source's reconciliation and receipt.
    The default keeps direct import behavior unchanged.
    """
    cfg = _memory_store_config(config_or_root)
    owned_store = store is None
    store = store or MemoryStore(cfg)
    try:
        reconciliation = reconciliation or _new_reconciliation(cfg)
        if classifier is _AUTO_CLASSIFIER:
            # Resolve ONCE per run. None (no staged bundle / missing inference deps)
            # degrades imports to the observation residual — the same posture as a
            # free-form write with no model. Resolution is offline (never downloads).
            from daecore.inference.roles import classifier as _cc
            try:
                classifier = _cc.load_default()
            except Exception:  # noqa: BLE001 — classifier load must never block import
                classifier = None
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
                current_consent = _consent.consent_state().get(consent_key)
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
                blocked_source_paths = {
                    Path(path)
                    for source in source_group
                    for path in source.blocked_files
                }
                for blocked_path in sorted(blocked_source_paths):
                    try:
                        blocked_size = blocked_path.stat().st_size
                    except OSError as exc:
                        report.errors.append(
                            f'{blocked_path}: {exception_text.reason(exc)}'
                        )
                    else:
                        if blocked_size > MAX_NATIVE_MEMORY_BYTES:
                            report.skipped.append(SkippedItem(
                                blocked_path,
                                f'{blocked_size} bytes is over the '
                                f'{MAX_NATIVE_MEMORY_BYTES}-byte limit for one file',
                            ))
                        else:
                            report.errors.append(
                                f'{blocked_path}: source file could not be read safely'
                            )
                reconciliation_complete = all(
                    source.readable and source.scan_complete
                    for source in source_group
                )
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
                                    store, source, item, report, classifier, source_id=source_id,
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
                        )
        return report
    finally:
        if owned_store:
            store.close()


def _memory_store_config(config_or_root: Any) -> Any:
    memory_root = getattr(config_or_root, 'memory_root', None)
    repo_root = getattr(config_or_root, 'repo_root', None)
    if memory_root is not None or repo_root is not None:
        return config_or_root
    root = Path(config_or_root)
    return SimpleNamespace(
        repo_root=root,
        memory_root=home() / 'memory',
    )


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
