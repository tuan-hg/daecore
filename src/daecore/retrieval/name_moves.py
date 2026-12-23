"""Optional exact-content move hints, using the shared sanitized Git reader."""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from daecore.file_read import lexical_path, open_checked_regular, regular_file_stamp

_OBJECT = re.compile(r'(?:[0-9a-f]{40}|[0-9a-f]{64})\Z')
_FILE_MODES = frozenset({'100644', '100755'})
_MAX_COMMITS = 128
_TIMEOUT = 5.0
# What a failed or malformed Git answer raises: the hint is optional, so it is left out.
_NO_HINT = (OSError, ValueError, TypeError, subprocess.SubprocessError)


def _relative(value):
    return (isinstance(value, str) and bool(value) and '\0' not in value
            and not PurePosixPath(value).is_absolute() and '..' not in PurePosixPath(value).parts)


def _object(value):
    return isinstance(value, str) and _OBJECT.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class _Witness:
    """One file's committed contents, as a check found them while the file was there."""

    top: str
    commit: str
    path: str
    blob: str

    @classmethod
    def decode(cls, text: str) -> _Witness:
        value = cls(*json.loads(text))
        if not (isinstance(value.top, str) and _object(value.commit) and _object(value.blob) and _relative(value.path)):
            raise ValueError('malformed move witness')
        return value

    def encode(self) -> str:
        return json.dumps((self.top, self.commit, self.path, self.blob), ensure_ascii=False, separators=(',', ':'))


@dataclass(frozen=True, slots=True)
class _Change:
    """One path's line in a commit's raw diff."""

    old_mode: str
    new_mode: str
    old_blob: str
    new_blob: str
    status: str

    def removes(self, blob: str) -> bool:
        return self.status == 'D' and self.old_mode in _FILE_MODES and self.old_blob == blob

    def adds(self, blob: str) -> bool:
        return self.status == 'A' and self.new_mode in _FILE_MODES and self.new_blob == blob


def _parse_changes(output: str) -> dict[str, _Change]:
    *parts, end = output.split('\0')
    if end or len(parts) % 2:
        raise ValueError('malformed move changes')
    changes = {}
    for header, path in zip(parts[::2], parts[1::2], strict=True):
        change = _Change(*header.removeprefix(':').split())
        if change.status not in {'A', 'D', 'M', 'T'} or not _relative(path):
            raise ValueError('unsupported move change')
        changes[path] = change
    return changes


def _parse_chain(output: str, earlier: str) -> list[tuple[str, str]]:
    """Each commit after ``earlier`` with its parent, oldest first."""
    chain, parent = [], earlier
    for line in output.splitlines():
        commit, *parents = line.split()
        if parents != [parent] or not _object(commit):
            raise ValueError('move ancestry is not a complete linear chain')
        chain.append((parent, commit))
        parent = commit
    return chain


def _only_move(changes: dict[str, _Change], path: str, blob: str) -> str | None:
    """Where one commit moved ``path`` with its contents unchanged, if no other file could be its source or copy."""
    removed = [name for name, change in changes.items() if change.removes(blob)]
    added = [name for name, change in changes.items() if change.adds(blob)]
    return added[0] if removed == [path] and len(added) == 1 else None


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
        if key not in self._witnesses:
            try:
                self._witnesses[key] = self._committed(root, path)
            except _NO_HINT:
                self._witnesses[key] = None
        return self._witnesses[key]

    def _committed(self, root: Path, path: str) -> str | None:
        if not _relative(path):
            return None
        absolute = lexical_path(root / path)
        repo = self.git.repository_for(absolute, boundary=root)
        if repo is None:
            return None
        relative = absolute.relative_to(repo.top).as_posix()
        blob = self._tree(repo).get(relative)
        if blob is None or not self._live(repo, relative, root):
            return None
        return _Witness(str(repo.top), repo.head, relative, blob).encode()

    def _live(self, repo, path, root):
        return path not in repo.uncommitted and self._clean(repo, path, root)

    def _chain(self, repo, earlier):
        key = (repo.top, earlier, repo.head)
        if key not in self._chains:
            repo.inspect(['merge-base', '--is-ancestor', earlier, repo.head], timeout=_TIMEOUT)
            result = repo.inspect(['rev-list', '--reverse', '--topo-order', '--parents',
                                   f'--max-count={_MAX_COMMITS + 1}', repo.head, '^' + earlier], timeout=_TIMEOUT)
            chain = _parse_chain(result.stdout, earlier)
            if len(chain) > _MAX_COMMITS or (chain[-1][1] if chain else earlier) != repo.head:
                raise ValueError('move ancestry exceeds its bound')
            self._chains[key] = chain
        return self._chains[key]

    def _diff(self, repo, parent, commit):
        key = (repo.top, parent, commit)
        if key not in self._changes:
            result = repo.inspect(['diff-tree', '--no-commit-id', '--no-renames', '--raw', '-r', '-z',
                                   '--no-abbrev', parent, commit], timeout=_TIMEOUT)
            self._changes[key] = _parse_changes(result.stdout)
        return self._changes[key]

    def moved_to(self, root: Path, witness: str | None, *, eligible_paths) -> str | None:
        """Return an extant eligible destination for one unambiguous exact move."""
        if witness is None:
            return None
        key = (root, witness)
        if key not in self._moves:
            try:
                self._moves[key] = self._destination(root, _Witness.decode(witness), eligible_paths)
            except InterruptedError:
                raise
            except _NO_HINT:
                self._moves[key] = None
        return self._moves[key]

    def _destination(self, root: Path, witness: _Witness, eligible_paths) -> str | None:
        top = Path(witness.top)
        repo = self.git.repository_for(top / witness.path, boundary=root)
        if repo is None or repo.top != top:
            return None
        current = self._followed(repo, witness)
        if current is None or self._tree(repo).get(current) != witness.blob:
            return None
        absolute = lexical_path(repo.top / current)
        relative = absolute.relative_to(root).as_posix()
        # A nested repository may own the destination now.
        owned = relative in eligible_paths and self.git.repository_for(absolute, boundary=root) is repo
        return relative if owned and self._live(repo, current, root) else None

    def _followed(self, repo, witness: _Witness) -> str | None:
        """Where the witnessed file went, or None unless exactly one commit since then changed it, by moving it."""
        moved = None
        for parent, commit in self._chain(repo, witness.commit):
            changes = self._diff(repo, parent, commit)
            if (moved or witness.path) not in changes:
                continue
            if moved is not None:
                return None
            moved = _only_move(changes, witness.path, witness.blob)
            if moved is None:
                return None
        return moved


__all__ = ['NameMoves']
