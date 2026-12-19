"""Which consented agent-memory source owns a path."""
from __future__ import annotations

from pathlib import Path

from daecore.server.watch.file_memo import FileMemo
from daecore.server.watch.relevance import lexically_within_or_equal
from daecore.server.watch.workspaces import existing_roots


def _consent_path() -> Path:
    from daecore.memory.consent import consent_path

    return consent_path()


def _read_routes() -> list:
    from daecore.memory.native_import import consented_native_memory_routes

    return list(consented_native_memory_routes())


class NativeSources:
    """Cheap event-routing descriptors from consent, without tree scans.

    They are consulted for every filesystem notification, while consent changes
    only on explicit grants, so they are kept until the consent file changes.
    Only the descriptors are cached; the import path still refreshes the source
    immediately before use.
    """

    def __init__(self) -> None:
        self._routes = FileMemo(_consent_path, _read_routes)

    def routes(self) -> list:
        try:
            return list(self._routes.get())
        except Exception:  # noqa: BLE001 - native event routing is best-effort
            return []

    def source_for(self, path: Path):
        return next((source for source in self.routes() if lexically_within_or_equal(path, source.path)), None)

    def takes(self, path: Path) -> bool:
        """Whether a consented source imports the file at ``path``."""
        source = self.source_for(path)
        if source is None:
            return False
        try:
            return imports(source, path)
        except Exception:  # noqa: BLE001 - an unclassifiable path is left to corpus routing
            return False

    def watch_specs(self, _config=None) -> list[tuple[Path, bool]]:
        """Resolve consented native-memory roots for their separate observer."""
        from daecore.workspace.identity import root_key

        return existing_roots((source.path for source in self.routes()), root_key)


def imports(source, path: Path) -> bool:
    """Whether ``path`` is a file that importing ``source`` reads."""
    from daecore.memory.native_import import is_importable_native_memory_file

    return is_importable_native_memory_file(source, path)
