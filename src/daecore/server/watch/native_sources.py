"""Which consented agent-memory source owns a path."""
from __future__ import annotations

from pathlib import Path

from daecore import file_probe
from daecore.server.watch.file_memo import FileMemo
from daecore.server.watch.relevance import lexically_within_or_equal
from daecore.workspace.identity import root_key


def _consent_path() -> Path:
    from daecore.memory.consent import consent_path

    return consent_path()


def _read_routes() -> list:
    from daecore.memory.native_import import consented_watch_routes

    return consented_watch_routes()


class NativeSources:
    """Cache consent for routing. The importer checks each folder again before use."""

    def __init__(self) -> None:
        self._routes = FileMemo(_consent_path, _read_routes)
        self._resolved = {}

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

    def watch_routes(self):
        """An unreadable ledger cannot establish which watches to remove."""
        return tuple(self._routes.get())

    def watch_specs(self, routes, watched):
        """Retain a known watch on access failure. Never register a guessed path."""
        resolved = {}
        for source in routes:
            try:
                root = source.path.resolve(strict=True)
                if file_probe.path_is_dir(root):
                    resolved[source] = root
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                prior = self._resolved.get(source)
                if prior is not None and root_key(prior) in watched:
                    resolved[source] = prior
        self._resolved = resolved
        roots = {}
        for path in resolved.values():
            roots.setdefault(root_key(path), path)
        return [(root, True) for root in roots.values()]


def imports(source, path: Path) -> bool:
    """Whether ``path`` is a file that importing ``source`` reads."""
    from daecore.memory.native_import import is_importable_native_memory_file

    return is_importable_native_memory_file(source, path)
