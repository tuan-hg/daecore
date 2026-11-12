"""One full pass over every provider's native memory, as `daecore sync` and the daemon's daily pass both run it.

The order is fixed. The scan is recorded before a workspace's memory is
connected, because the first grant takes its identity from that record. What
to read is chosen after connecting, so memory connected by this pass is read
by it. A connected folder the scan no longer names is still read while it is
on disk, so the record is written again with it: `daecore sources` shows that
record, and it must show what sync reads.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import Any


class FullScan:
    """Find every folder, record the scan, connect undecided workspace memory, and choose what to read.

    ``admission`` guards the writes for a caller that must be admitted to
    mutate; it yields whether the caller may write. ``recorded`` stays true
    once the scan is recorded and workspace memory connected, even when
    choosing what to read then fails. It turns false again when the pass
    reads a folder it was then refused leave to record, so the caller can
    tell the record is behind and run the pass again.
    """

    def __init__(self, *, admission: Callable[[], AbstractContextManager[bool]] | None = None) -> None:
        self._admission = admission or (lambda: nullcontext(True))
        self.discovered: list[Any] = []
        self.rows: tuple[Any, ...] = ()
        self.consent: dict[str, dict[str, Any]] = {}
        self.sources: list[Any] = []
        self.recorded = False

    def run(self) -> bool:
        """Run the pass; False means admission was refused and nothing was written."""
        from daecore.memory.consent import consent_state
        from daecore.memory.native_import import (
            discover_native_memory_sources,
            select_consented_native_memory_sources,
        )
        from daecore.sync.consent import connect_registered_workspaces
        from daecore.sync.discovery import persist_native_discovery
        from daecore.workspace.registry import load_registry

        self.discovered = discover_native_memory_sources(include_empty=True)
        registry = load_registry()
        names = {
            entry.workspace_id: entry.display_name
            for entry in (registry.workspaces if registry is not None else ())
        }
        with self._admission() as admitted:
            if not admitted:
                return False
            self.rows = persist_native_discovery(self.discovered, complete_scan=True, workspace_display=names)
            connect_registered_workspaces(self.discovered, registry)
        self.recorded = True
        self.consent = consent_state()
        self.sources = select_consented_native_memory_sources(
            self.discovered, state=self.consent, include_all_consent=True,
        )
        self._record_folders_read_beyond_the_scan(names)
        return True

    def _record_folders_read_beyond_the_scan(self, names: dict[str, str]) -> None:
        """Write the scan record again when this pass reads a connected folder the scan did not name."""
        from daecore.sync.discovery import persist_native_discovery
        from daecore.workspace.identity import root_key

        named = {(source.consent_key, root_key(source.path)) for source in self.discovered}
        beyond = [
            source for source in self.sources
            if source.readable and (source.consent_key, root_key(source.path)) not in named
        ]
        if not beyond:
            return
        # One source has one workspace in the record: the scan's, where the scan names the source.
        scanned_workspace = {source.consent_key: source.workspace_id for source in self.discovered}
        beyond = [
            replace(source, workspace_id=scanned_workspace[source.consent_key])
            if source.consent_key in scanned_workspace else source
            for source in beyond
        ]
        with self._admission() as admitted:
            if not admitted:
                self.recorded = False
                return
            self.rows = persist_native_discovery(
                [*self.discovered, *beyond], complete_scan=True, workspace_display=names,
            )


__all__ = ['FullScan']
