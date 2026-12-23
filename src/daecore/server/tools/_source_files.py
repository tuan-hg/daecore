"""The source file a citation names, found by its path and read as it is now."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from daecore.documents.identity import document_id
from daecore.documents.resolution import document_path
from daecore.memory.records.citations import CitationError
from daecore.storage.index.name_inventory import ScannedFiles
from daecore.workspace.files import FILE_BYTES_MAX, FileUnread, ProjectFiles

Place = tuple[str, str]
"""A workspace and a path in it."""

_CLOSED = {
    'private': 'Daecore never reads it: it can hold secrets, belongs to a tool, or lies outside its project',
    'too_large': f'it is larger than {FILE_BYTES_MAX // 1024 ** 2} MiB',
    'not_text': 'it is not a text file',
}


class SourceFiles:
    """The source files one write's citations name, among the workspaces ``view`` selects. ``relative_to`` are the ones a
    relative path is read in."""

    def __init__(self, conn, view, roots: Mapping[str, str], relative_to: Sequence[str]) -> None:
        self._view, self._relative_to = view, relative_to
        self._files, self._scans = ProjectFiles(roots), ScannedFiles(conn)

    def at(self, spec: str) -> dict[str, Any]:
        """The one file a path names as a request writes it: the file at that path, else the one whose path ends with it.

        The quote must stand in the file, so text after ``#``, such as a line number, decides nothing and is left out.
        """
        for written in dict.fromkeys((spec, spec.partition('#')[0])):
            path, absolute = document_path(written)
            found = self._read(spec, self._located((None,) if absolute else self._relative_to, path))
            if not found and not absolute:
                found = self._read(spec, self._ending(path))
            if len(found) == 1:
                return found[0]
            if found:
                raise CitationError('ambiguous_name', 'the path matches several files: '
                                    + ', '.join(target['path'] for target in found[:3])
                                    + '; give a longer or absolute path', field='target_path')
        raise CitationError('not_indexed', f'no file is at {spec} in an enabled workspace{self._namesakes(spec)}',
                            field='target_path')

    def quoted(self, workspace: str, path: str) -> dict[str, Any]:
        """The file a saved citation quotes, where the citation names it."""
        found = self._read(path, self._located((workspace,), path))
        if not found:
            raise CitationError('not_indexed', f'{path} is not there any more; edit the citation to the file that holds '
                                'its words now, or remove it')
        return found[0]

    def _located(self, workspaces: Iterable[str | None], path: str) -> list[Place]:
        """Where a path lies: the innermost workspace that holds it keeps it."""
        places = [self._view.locate(workspace, path) for workspace in workspaces]
        return [place for place in places if place is not None]

    def _namesakes(self, spec: str) -> str:
        """The files of the same name in other folders, for a path that names none."""
        name = document_path(spec.partition('#')[0])[0].rpartition('/')[2]
        found = [path for workspace in self._relative_to for path in self._scans.named(workspace, name)]
        return f'; files of that name: {", ".join(found[:3])}' if found else ''

    def _ending(self, path: str) -> list[Place]:
        return [place for workspace in self._relative_to for found in self._scans.named(workspace, path)
                for place in self._located((workspace,), found)]

    def _read(self, spec: str, places: Iterable[Place]) -> list[dict[str, Any]]:
        found = {}
        for workspace, path in places:
            try:
                file = self._files.read(workspace, path)
            except FileUnread as exc:
                raise _unread(spec, exc) from exc
            if file is not None:
                found[workspace, file.path] = {
                    'id': document_id(workspace, file.path), 'content': '', 'scope': workspace, 'path': file.path,
                    'outline': None, 'input_digest': '', 'source_text': file.text,
                }
        return list(found.values())


def _unread(spec: str, exc: FileUnread) -> CitationError:
    if exc.closed:
        why = exc.detail or _CLOSED[exc.reason]
        return CitationError('invalid_request', f'{spec} cannot be quoted: {why}', field='target_path')
    if exc.reason == 'settings_invalid':
        return CitationError('settings_invalid', f'{spec} cannot be quoted while the settings file has a mistake, because '
                             f'its ignore rules say which files agents may read. {exc.detail}')
    return CitationError('citation_lookup_failed', f'{spec} could not be read just now; retry', retryable=True)


__all__ = ['SourceFiles']
