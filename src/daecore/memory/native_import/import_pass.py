"""Import connected agent memory one file at a time and reconcile each source."""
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
    """Import whole sources or one freshly observed file. Only a full pass settles folders and saves receipts."""
    owned_store = store is None
    store = store or MemoryStore(config)
    try:
        reconciliation = reconciliation or _new_reconciliation(config)
        grouped_sources, report = _group_sources(sources, file)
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


def _group_sources(sources, file):
    grouped: dict[str, list[NativeMemorySource]] = {}
    for source in sources:
        grouped.setdefault(source.consent_key, []).append(source)
    return grouped, NativeImportReport(
        sources_detected=len(grouped),
        sources_selected=len(grouped),
        files_seen=sum(len(source.files) for source in sources) if file is None else 0,
    )


def native_file_event(sources: tuple[NativeMemorySource, ...], path: Path, *, gone: bool) -> bool:
    """Only a listed file or a deletion below a source root can skip full reconciliation."""
    key = _path_identity(path)
    if any(_path_identity(source.path) == key for source in sources):
        return False
    # Try the listed spelling first. An event can also name a link to the same file.
    return gone or _listed_path(sources, str(path)) or any(_matching_files(sources, key))


def _listed_path(sources, path):
    return any(str(item.path) == path for source in sources for item in source.files)


def _matching_files(sources, key):
    for source in sources:
        for item in source.files:
            if _path_identity(item.path) == key:
                yield source, item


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


def _still_connected(entry, source_id):
    return bool(entry and entry.get('enabled') is True and entry['source_id'] == source_id)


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
            for source in source_group:
                for item in source.files:
                    self._read_file(source, item, state)
            with self._unit(source_group[0], None):
                self._settle_and_record(source_group, consents, state)

    def refresh_file(self, consent_key: str, source_group: list[NativeMemorySource], path: Path) -> None:
        """Refresh one file of one source while nothing else may connect or disconnect it."""
        with self._connected(consent_key) as connected:
            matches = _matching_files(source_group, _path_identity(path))
            if connected is None:
                self.report.files_seen += sum(1 for _ in matches)
                return
            state, _consents = connected
            for source, item in matches:
                self.report.files_seen += 1
                self._read_file(source, item, state)
            # A file the folder read could not judge stays unjudged here too.
            state.blocked_paths.update(Path(blocked) for route in source_group for blocked in route.blocked_files)
            with self._unit(source_group[0], None):
                _reconcile_native_records(
                    self.store, tuple(source_group), state, self.report, self.reconciliation, paths=(path,),
                )

    @contextmanager
    def _connected(self, consent_key: str) -> Iterator[tuple[_SourceImport, dict[str, dict[str, Any]]] | None]:
        """Hold the same enabled source identity throughout the import, or record its refusal."""
        selected = _consent.consent_state().get(consent_key)
        if not selected or selected.get('enabled') is not True:
            self.report.errors.append(f'{consent_key}: native source is not connected')
            yield None
            return
        source_id = selected['source_id']
        with _consent.source_transition_guard(source_id):
            consents = _consent.consent_state()
            current_consent = consents.get(consent_key)
            if not _still_connected(current_consent, source_id):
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

    def _read_file(self, source: NativeMemorySource, item: NativeMemoryFile, state: _SourceImport) -> None:
        # A tokenizer failure stops the pass. A failed file keeps its previous mirror.
        geometry = self._passage_geometry()
        report = self.report
        with self._unit(source, item):
            try:
                skipped_before = len(report.skipped)
                imported, complete = _import_file(
                    self.store, source, item, report, source_id=state.source_id,
                    reproject_unchanged=state.reproject_unchanged,
                    touch_unchanged=self.touch_unchanged, geometry=geometry,
                )
                state.seen_record_ids.update(imported)
                if complete:
                    state.read_files[_source_relative_key(source, item)] = item.path
                    report.file_outcomes[item.path] = None
                    return
                state.blocked_paths.add(item.path)
                if len(report.skipped) == skipped_before:
                    state.complete = False
            except Exception as exc:  # noqa: BLE001 - continue with the next file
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
        expired = _expired_folders(source_group)
        if expired and expired.issuperset(_known_folders(source_group, state.consent)):
            report.gone_sources.append(state.consent_key)
            return
        _folder_evidence(source_group, state, report)
        imported_count = _reconcile_native_records(
            self.store, tuple(source_group), state, report, self.reconciliation,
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


def _expired_folders(routes):
    return {root_key(route.path) for route in routes if route.absence is not None and route.absence.expired}


def _known_folders(routes, consent):
    return {root_key(path) for path in consent['source_paths']} | {root_key(route.path) for route in routes}


def _folder_evidence(routes, state, report):
    # Settle first so a root proved absent no longer counts as a read failure.
    for route in routes:
        if route.absence is None:
            if not route.readable or not route.scan_complete:
                state.complete = False
        elif not route.absence.expired:
            report.waiting_folders[route.path] = route.absence.leaves_at
    blocked = {Path(path) for route in routes for path in route.blocked_files}
    outside = {Path(path) for route in routes for path in route.outside_links}
    _report_blocked_files(blocked, report, outside_links=outside)
    state.blocked_paths.update(blocked)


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
