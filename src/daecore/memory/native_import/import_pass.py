"""One import pass over connected sources: read each file, settle each folder, converge the mirror, record the receipt."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES
from daecore.memory import consent as _consent
from daecore.memory.native_folders import settle_folders
from daecore.memory.native_import.contracts import (
    NativeImportReport,
    NativeMemoryFile,
    NativeMemorySource,
    NativeReconciliation,
    SkippedItem,
)
from daecore.memory.native_import.mapping import _import_file, _source_relative_key
from daecore.memory.native_import.reconcile import (
    _new_reconciliation,
    _path_identity,
    _reconcile_native_records,
)
from daecore.memory.store import MemoryStore
from daecore.workspace.identity import root_key

MutationScope = Callable[[NativeMemorySource, NativeMemoryFile | None], AbstractContextManager[None]]
OUTSIDE_LINK = 'a link that leads outside the memory folder, which Daecore does not follow'


def import_native_memory_sources(
    config: Any,
    sources: list[NativeMemorySource] | tuple[NativeMemorySource, ...],
    *,
    touch_unchanged: bool = True,
    store: Any = None,
    reconciliation: NativeReconciliation | None = None,
    complete_source_set: bool = True,
    mutation_scope: MutationScope | None = None,
    file: Path | None = None,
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

    ``file`` narrows the pass to one changed file of the folders given, read
    just now: the file is imported when they still list it, and only the
    passages stored for it, or for files below it when it was a folder, are
    judged present or missing, since a read of one file concludes nothing about
    another. A deletion counts only as ``reconciliation`` names it. No folder
    settles and no receipt changes; a passage left awaiting removal gets its
    second look from its folders' next full pass.
    """
    owned_store = store is None
    store = store or MemoryStore(config)
    try:
        reconciliation = reconciliation or _new_reconciliation(config)
        grouped_sources: dict[str, list[NativeMemorySource]] = {}
        for source in sources:
            grouped_sources.setdefault(source.consent_key, []).append(source)
        wanted = None if file is None else _path_identity(file)
        report = NativeImportReport(
            sources_detected=len(grouped_sources),
            sources_selected=len(grouped_sources),
            files_seen=sum(wanted is None or _path_identity(item.path) == wanted
                           for source in sources for item in source.files),
        )
        import_pass = _ImportPass(
            config, store, report, reconciliation,
            touch_unchanged=touch_unchanged, complete_source_set=complete_source_set, mutation_scope=mutation_scope,
        )
        for consent_key, source_group in grouped_sources.items():
            if file is None:
                import_pass.import_source(consent_key, source_group)
            else:
                import_pass.refresh_file(consent_key, source_group, file)
        for item in report.skipped:
            report.file_outcomes.setdefault(item.path, None)
        return report
    finally:
        if owned_store:
            store.close()


def native_file_event(sources: tuple[NativeMemorySource, ...], path: Path, *, gone: bool) -> bool:
    """Whether a change at ``path`` concerns one file's passages alone: a file its freshly read folders list, or a
    path below a folder root whose deletion was observed. A folder root, or anything else the read does not account
    for, asks for its folders' full pass."""
    key = _path_identity(path)
    if any(_path_identity(source.path) == key for source in sources):
        return False
    return gone or any(_path_identity(item.path) == key for source in sources for item in source.files)


@dataclass
class _SourceImport:
    """One connected source inside a pass: its connection as read under the guard, and what the pass has found."""

    consent_key: str
    source_id: str
    consent: dict[str, Any]
    reproject_unchanged: bool
    changed_before: int
    errors_before: int
    seen_record_ids: set[str] = field(default_factory=set)
    blocked_paths: set[Path] = field(default_factory=set)
    # Each file read whole, by its path within the source: where it is now.
    read_files: dict[str, Path] = field(default_factory=dict)
    complete: bool = True


class _ImportPass:
    """What every source of one pass shares: the store, the report and the caller's choices."""

    def __init__(
        self,
        config: Any,
        store: Any,
        report: NativeImportReport,
        reconciliation: NativeReconciliation,
        *,
        touch_unchanged: bool,
        complete_source_set: bool,
        mutation_scope: MutationScope | None,
    ) -> None:
        self.config = config
        self.store = store
        self.report = report
        self.reconciliation = reconciliation
        self.touch_unchanged = touch_unchanged
        self.complete_source_set = complete_source_set
        self.mutation_scope = mutation_scope
        self._geometry: Any = None

    def _passage_geometry(self) -> Any:
        if self._geometry is None:
            from daecore.inference import passage_geometry

            # An import never downloads a model; until one is prepared, the pass waits for it.
            self._geometry = passage_geometry.passage_geometry_for_config(self.config, prepared_only=True)
        return self._geometry

    def import_source(self, consent_key: str, source_group: list[NativeMemorySource]) -> None:
        """Import one source's folders while nothing else may connect or disconnect it."""
        with self._connected(consent_key) as connected:
            if connected is None:
                return
            state, consents = connected
            self._read_files(source_group, state)
            with self._unit(source_group[0], None):
                self._settle_and_record(source_group, consents, state)

    def refresh_file(self, consent_key: str, source_group: list[NativeMemorySource], path: Path) -> None:
        """Refresh one file of one source while nothing else may connect or disconnect it."""
        with self._connected(consent_key) as connected:
            if connected is None:
                return
            state, _consents = connected
            self._read_files(source_group, state, only=_path_identity(path))
            # A file the folder read could not judge stays unjudged here too.
            state.blocked_paths.update(Path(blocked) for route in source_group for blocked in route.blocked_files)
            with self._unit(source_group[0], None):
                _reconcile_native_records(
                    self.store, tuple(source_group), state.seen_record_ids, state.blocked_paths, self.report,
                    reconciliation=self.reconciliation, source_id=state.source_id,
                    reproject_unchanged=state.reproject_unchanged, read_files=state.read_files, paths=(path,),
                )

    @contextmanager
    def _connected(self, consent_key: str) -> Iterator[tuple[_SourceImport, dict[str, dict[str, Any]]] | None]:
        """The source's import state and the consents read under its transition guard, held for the block; None,
        with the error reported, when the source is not connected."""
        selected = _consent.consent_state().get(consent_key)
        if not selected or selected.get('enabled') is not True:
            self.report.errors.append(f'{consent_key}: native source is not connected')
            yield None
            return
        source_id = selected['source_id']
        with _consent.source_transition_guard(source_id):
            consents = _consent.consent_state()
            current_consent = consents.get(consent_key)
            if (not current_consent or current_consent.get('enabled') is not True
                    or current_consent['source_id'] != source_id):
                self.report.errors.append(
                    f'{consent_key}: native source is not connected'
                )
                yield None
                return
            yield _SourceImport(
                consent_key, source_id, current_consent,
                reproject_unchanged=current_consent.get('lifecycle') == 'pending',
                changed_before=self.report.changes,
                errors_before=len(self.report.errors),
            ), consents

    def _unit(self, source: NativeMemorySource, item: NativeMemoryFile | None) -> AbstractContextManager[None]:
        return self.mutation_scope(source, item) if self.mutation_scope is not None else nullcontext()

    def _read_files(self, source_group: list[NativeMemorySource], state: _SourceImport, *,
                    only: str | None = None) -> None:
        """Import every file, or the one ``only`` names, each as its own unit; a file that fails is kept for a
        later pass."""
        report = self.report
        for source in source_group:
            for item in source.files:
                if only is not None and _path_identity(item.path) != only:
                    continue
                # Tokenizers that cannot load are the operation's failure, never a file's: it stops the pass.
                geometry = self._passage_geometry()
                with self._unit(source, item):
                    try:
                        skipped_before = len(report.skipped)
                        imported, file_complete = _import_file(
                            self.store, source, item, report, source_id=state.source_id,
                            reproject_unchanged=state.reproject_unchanged,
                            touch_unchanged=self.touch_unchanged,
                            geometry=geometry,
                        )
                        state.seen_record_ids.update(imported)
                        if file_complete:
                            state.read_files[_source_relative_key(source, item)] = item.path
                            report.file_outcomes[item.path] = None
                        else:
                            # Its earlier mirrors stay either way. Only a
                            # failure that a retry could repair, not a skip,
                            # keeps the source pending.
                            state.blocked_paths.add(item.path)
                            if len(report.skipped) == skipped_before:
                                state.complete = False
                    except Exception as exc:  # noqa: BLE001 - fail-open import surface
                        report.file_error(item.path, exception_text.reason(exc))
                        state.blocked_paths.add(item.path)
                        state.complete = False

    def _settle_and_record(
        self,
        source_group: list[NativeMemorySource],
        consents: dict[str, dict[str, Any]],
        state: _SourceImport,
    ) -> None:
        """Settle what each folder's absence means, converge the mirror, and record the receipt it earned."""
        report = self.report
        source_group = settle_folders(source_group, consents)
        expired = {
            root_key(route.path) for route in source_group
            if route.absence is not None and route.absence.expired
        }
        if expired and expired >= {
            root_key(path) for path in (
                *state.consent['source_paths'], *(route.path for route in source_group),
            )
        }:
            report.gone_sources.append(state.consent_key)
            return
        report.waiting_folders.update({
            route.path: route.absence.leaves_at for route in source_group
            if route.absence is not None and not route.absence.expired
        })
        # Judged after the folders settle: a root proved gone is no
        # longer a file that could not be read.
        blocked_files = {Path(path) for route in source_group for path in route.blocked_files}
        outside_links = {Path(path) for route in source_group for path in route.outside_links}
        _report_blocked_files(blocked_files, report, outside_links=outside_links)
        state.blocked_paths |= blocked_files
        # A folder proved gone owes nothing more; an outage still does.
        state.complete = state.complete and all(
            route.absence is not None or (route.readable and route.scan_complete)
            for route in source_group
        )
        imported_count = _reconcile_native_records(
            self.store,
            tuple(source_group),
            state.seen_record_ids,
            state.blocked_paths,
            report,
            reconciliation=self.reconciliation,
            source_id=state.source_id,
            reproject_unchanged=state.reproject_unchanged,
            read_files=state.read_files,
        )
        report.left_folders.extend(route.path for route in source_group
                                   if root_key(route.path) in expired)
        if self._receipt_owed(state):
            _consent.record_import_complete(
                source_group,
                imported_count=imported_count,
                complete_source_set=self.complete_source_set,
                departed=expired,
            )

    def _receipt_owed(self, state: _SourceImport) -> bool:
        """Whether this source read whole and its saved receipt should change."""
        prior_receipt = state.consent
        complete = state.complete and len(self.report.errors) == state.errors_before
        return complete and (
            self.touch_unchanged
            or (self.complete_source_set and state.reproject_unchanged)
            or self.report.changes > state.changed_before
            or not prior_receipt.get('last_indexed_at')
            or type(prior_receipt.get('imported_count')) is not int
        )


def _report_blocked_files(paths: set[Path], report: NativeImportReport, *, outside_links: set[Path]) -> None:
    for blocked_path in sorted(paths):
        if blocked_path in outside_links:
            # Daecore never follows it, so reading again cannot help until the link changes.
            report.skipped.append(SkippedItem(blocked_path, OUTSIDE_LINK))
            continue
        try:
            blocked_size = blocked_path.stat().st_size
        except OSError as exc:
            report.file_error(blocked_path, exception_text.reason(exc))
        else:
            if blocked_size > MAX_NATIVE_MEMORY_BYTES:
                report.skipped.append(SkippedItem(
                    blocked_path,
                    f'{blocked_size} bytes is over the {MAX_NATIVE_MEMORY_BYTES}-byte limit for one file',
                ))
            else:
                report.file_error(blocked_path, 'source file could not be read safely')
