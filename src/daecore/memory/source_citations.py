"""Citations that quote a source file, judged by the file itself each time a reply asks."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, NamedTuple

from daecore.documents.locators import DocumentLocator, locator_from_binding
from daecore.documents.resolution import fold_path
from daecore.documents.source_quotes import holds_quote, read_source_quote
from daecore.storage.index.citation_reading import NOT_AVAILABLE, CitationReading, IndexCitationView
from daecore.storage.index.name_inventory import ScannedFiles
from daecore.workspace.files import FileUnread, ProjectFiles

# A name that more files share, such as `__init__.py`, says too little about where one of them moved.
_SAME_NAME_MAX = 32


class SourceJudgment(NamedTuple):
    """What became of a quote, and for changed words what they were and what stands there now."""

    reading: CitationReading
    words: tuple[str, str] | None = None


class SourceCitations:
    """The source files that citations quote, as one reply finds them."""

    def __init__(self, conn, roots: Mapping[str, str]) -> None:
        self._files, self._scans = ProjectFiles(roots), ScannedFiles(conn)

    def read(self, entry: Mapping[str, Any], view: IndexCitationView) -> SourceJudgment | None:
        """Judge one stored quote for the reader of ``view``; None when its file could not be read just now."""
        locator = locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=None)
        if not view.admits_scope(locator.scope):
            return SourceJudgment(NOT_AVAILABLE)
        scope = view.effective_scope(locator.scope)
        policy = view.visibility(scope)
        # A folder registered as its own workspace keeps its files to itself.
        if not _admits(policy, locator.path):
            return SourceJudgment(NOT_AVAILABLE)
        try:
            file = self._files.read(scope, locator.path)
            if file is None:
                return self._gone(locator, scope, policy)
        except FileUnread as exc:
            return SourceJudgment(NOT_AVAILABLE) if exc.closed else None
        found = read_source_quote(locator, file.text)
        return SourceJudgment(CitationReading(found.status, view.held_document(scope, locator.path), locator.path),
                              found.words)

    def _gone(self, locator: DocumentLocator, scope: str, policy) -> SourceJudgment:
        """A quote whose file is gone: it moved when exactly one other file of that name holds the quote."""
        named = [path for path in self._scans.named(scope, PurePosixPath(locator.path).name) if _admits(policy, path)]
        holding = [path for path in named if self._holds(scope, path, locator.quote or '')] if (
            len(named) <= _SAME_NAME_MAX) else []
        if len(holding) == 1:
            return SourceJudgment(CitationReading('current', path=holding[0], moved=True))
        return SourceJudgment(CitationReading('stale', path=locator.path))

    def _holds(self, scope: str, path: str, quote: str) -> bool:
        try:
            file = self._files.read(scope, path)
        except FileUnread as exc:
            if exc.closed:
                return False
            raise
        return file is not None and holds_quote(file.text, quote)


def _admits(policy, path: str) -> bool:
    return policy.admits('corpus', path, fold_path(path))


__all__ = ['SourceCitations', 'SourceJudgment']
