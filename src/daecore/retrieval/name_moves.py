"""Optional exact-content move hints, using the shared sanitized Git reader."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath

from daecore.file_read import lexical_path, open_checked_regular, regular_file_stamp

_OBJECT = re.compile(r'(?:[0-9a-f]{40}|[0-9a-f]{64})\Z')
_FILE_MODES = frozenset({'100644', '100755'})
_MAX_COMMITS = 128
_TIMEOUT = 5.0


def _relative(value):
    return (isinstance(value, str) and bool(value) and '\0' not in value
            and not PurePosixPath(value).is_absolute() and '..' not in PurePosixPath(value).parts)


class NameMoves:
    """One observation round's Git proof; failures simply omit the hint.

    A hint follows one exact deletion/addition pair on a linear ancestry,
    bounded to 128 commits. Merges, edits, ambiguous pairs and longer history
    supply no hint. None of these optional limits weakens absence evidence.
    """

    def __init__(self, git):
        self.git = git
        self._trees, self._chains, self._changes = {}, {}, {}
        self._witnesses, self._moves = {}, {}

    def _tree(self, repo):
        key = (repo.top, repo.head)
        if key not in self._trees:
            result = repo.inspect(['ls-tree', '-r', '-z', repo.head], timeout=_TIMEOUT)
            tree = {}
            for field in result.stdout.split('\0'):
                if not field:
                    continue
                info, path = field.split('\t', 1)
                mode, kind, blob = info.split()
                if mode in _FILE_MODES and kind == 'blob' and _OBJECT.fullmatch(blob):
                    tree[path] = blob
            self._trees[key] = tree
        return self._trees[key]

    def _clean(self, repo, path, root):
        absolute = repo.top / path
        # Hash the held file itself: status/diff can trust index flags that
        # deliberately hide changes. Only the shared inspector's builtin
        # checkout conversions apply; configured filter programs are absent.
        with open_checked_regular(absolute, root=root) as descriptor:
            before = regular_file_stamp(os.fstat(descriptor))
            result = repo.inspect(['hash-object', '--stdin', f'--path={path}'], timeout=_TIMEOUT, stdin=descriptor)
            return (result.stdout.strip() == self._tree(repo).get(path)
                    and before == regular_file_stamp(os.fstat(descriptor))
                    and before == regular_file_stamp(absolute.stat()) and self.git.unchanged(repo))

    def witness(self, root: Path, path: str) -> str | None:
        """Bind a unique eligible live path to its clean committed contents."""
        key = (root, path)
        if key in self._witnesses:
            return self._witnesses[key]
        witness = None
        try:
            if not _relative(path):
                return None
            absolute = lexical_path(root / path)
            repo = self.git.repository_for(absolute, boundary=root)
            if repo is not None:
                relative = absolute.relative_to(repo.top).as_posix()
                blob = self._tree(repo).get(relative)
                if blob is not None and relative not in repo.uncommitted and self._clean(repo, relative, root):
                    witness = json.dumps((str(repo.top), repo.head, relative, blob), ensure_ascii=False, separators=(',', ':'))
        except (OSError, ValueError, TypeError, subprocess.SubprocessError):
            pass
        self._witnesses[key] = witness
        return witness

    def _chain(self, repo, earlier):
        key = (repo.top, earlier, repo.head)
        if key not in self._chains:
            repo.inspect(['merge-base', '--is-ancestor', earlier, repo.head], timeout=_TIMEOUT)
            result = repo.inspect(['rev-list', '--reverse', '--topo-order', '--parents',
                                   f'--max-count={_MAX_COMMITS + 1}', repo.head, '^' + earlier], timeout=_TIMEOUT)
            chain, parent = [], earlier
            for line in result.stdout.splitlines():
                fields = line.split()
                if len(fields) != 2 or fields[1] != parent or not _OBJECT.fullmatch(fields[0]):
                    raise ValueError('move ancestry is not a complete linear chain')
                chain.append((parent, fields[0]))
                parent = fields[0]
            if parent != repo.head or len(chain) > _MAX_COMMITS:
                raise ValueError('move ancestry exceeds its bound')
            self._chains[key] = chain
        return self._chains[key]

    def _diff(self, repo, parent, commit):
        key = (repo.top, parent, commit)
        if key not in self._changes:
            result = repo.inspect(['diff-tree', '--no-commit-id', '--no-renames', '--raw', '-r', '-z',
                                   '--no-abbrev', parent, commit], timeout=_TIMEOUT)
            parts = result.stdout.split('\0')
            if parts.pop() != '' or len(parts) % 2:
                raise ValueError('malformed move changes')
            changes = {}
            for header, path in zip(parts[::2], parts[1::2], strict=True):
                old_mode, new_mode, old_blob, new_blob, status = header.removeprefix(':').split()
                if status not in {'A', 'D', 'M', 'T'} or not _relative(path):
                    raise ValueError('unsupported move change')
                changes[path] = (status, old_mode, new_mode, old_blob, new_blob)
            self._changes[key] = changes
        return self._changes[key]

    def moved_to(self, root: Path, witness: str | None, *, eligible_paths) -> str | None:
        """Return an extant eligible destination for one unambiguous exact move."""
        if witness is None:
            return None
        key = (root, witness)
        if key in self._moves:
            return self._moves[key]
        destination = None
        try:
            top, earlier, path, blob = json.loads(witness)
            if not (isinstance(top, str) and isinstance(earlier, str) and isinstance(blob, str)
                    and _OBJECT.fullmatch(earlier) and _OBJECT.fullmatch(blob) and _relative(path)):
                return None
            repo = self.git.repository_for(Path(top) / path, boundary=root)
            if repo is None or repo.top != Path(top):
                return None
            current, moved = path, False
            for parent, commit in self._chain(repo, earlier):
                changes = self._diff(repo, parent, commit)
                change = changes.get(current)
                if change is None:
                    continue
                status, old_mode, _new_mode, old_blob, _new_blob = change
                if moved or status != 'D' or old_mode not in _FILE_MODES or old_blob != blob:
                    return None
                removed = [name for name, row in changes.items() if row[0] == 'D' and row[1] in _FILE_MODES and row[3] == blob]
                added = [name for name, row in changes.items() if row[0] == 'A' and row[2] in _FILE_MODES and row[4] == blob]
                if removed != [current] or len(added) != 1:
                    return None
                current, moved = added[0], True
            if moved and self._tree(repo).get(current) == blob and current not in repo.uncommitted:
                absolute = lexical_path(repo.top / current)
                relative = absolute.relative_to(root).as_posix()
                if (relative in eligible_paths and self.git.repository_for(absolute, boundary=root) is repo
                        and self._clean(repo, current, root)):
                    destination = relative
        except InterruptedError:
            raise
        except (OSError, ValueError, TypeError, subprocess.SubprocessError):
            pass
        self._moves[key] = destination
        return destination


__all__ = ['NameMoves']
