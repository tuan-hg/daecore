"""Decide who takes a due file now: the declaration that names it, discovery, or nobody because it left.

A due file's mark says only why it was queued. Its turn looks at the file again, so these decisions read the disk, the
ledger and the workspace's rules, and change none of them.
"""
from __future__ import annotations

import json
import stat
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from daecore import file_probe
from daecore.config import SourceConfig
from daecore.eligibility.declared import DeclaredWalk, selected_by
from daecore.eligibility.discovery import DiscoveredFile, consider_discovered
from daecore.eligibility.file_evidence import file_exclusion
from daecore.eligibility.survey import below_failed_listing
from daecore.filesystem_walk import renamed_by_case
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.ledger_comparison import MASS_LOSS_FILES, held_passages
from daecore.retrieval.workspace_rules import WorkspaceRules
from daecore.storage.index import file_ledger
from daecore.storage.index.file_ledger import LedgerFile, LedgerWorkspace

# A due row and the source that reads its file, or None when the file leaves.
type Choice = tuple[LedgerFile, SourceConfig | None]

# How many of a gone file's siblings owed nothing its turn looks at for one still there, before it asks for a look.
_WITNESSES = 8
_UNRECORDED = object()


class FileOwners:
    """Who takes each due file of one workspace, under its rules and ``recorded``, what its last walk saw.

    ``write_pending`` writes the file whose write waits, so that the guards count it."""

    def __init__(self, conn, rules: WorkspaceRules, ignore_rules, recorded: LedgerWorkspace, *, now: datetime,
                 write_pending: Callable[[], object] | None = None):
        self._conn, self._workspace_id, self._root, self._sources = conn, rules.workspace_id, Path(rules.root), rules.sources
        self._ignore_rules, self._recorded, self._now, self._write_pending = ignore_rules, recorded, now, write_pending
        self._recorded_ignore = {path: digest for path, _in_tree, digest in json.loads(recorded.ignore_files)}

    def choose(self, key: str, *, preparing_after: LedgerFile | None = None) -> Choice | str | None:
        """The due row with the source that reads it, or with None when the file leaves. A word says why it gets neither:
        ``policy`` when an ignore file changed, ``confirm`` when only a complete look can prove its loss, and
        ``unexamined`` when it cannot be looked at. None means it is not due. A file read ahead while
        ``preparing_after`` is read is chosen again at its own turn."""
        row = file_ledger.read_file(self._conn, self._workspace_id, key, due_at=ledger_rows.ledger_time(self._now))
        if row is None or (preparing_after is not None and not _may_prepare(row, preparing_after)):
            return None
        if awaits_membership(key, row, self._recorded):
            return 'unexamined'
        return self._examine(row, ahead=preparing_after is not None)

    def _examine(self, row: LedgerFile, *, ahead: bool) -> Choice | str | None:
        """Look at the file as it is now: the owner that takes it, or what its absence proves."""
        path = self._root / row.source_path
        try:
            info = file_probe.path_stat(path)
            if info is None and ahead:
                return None  # Nothing to read ahead. Its own turn decides what the absence proves.
            if info is None and not root_available(self._root):
                return 'unexamined'
            renamed = (info is not None or row.pending != 'withdraw') and renamed_by_case(
                path, self._root, deletion_hint=info is None)
        except OSError:
            return 'unexamined'
        if renamed or info is None:
            return self._missing(row, renamed=renamed)
        return self._discovered(row, path, info) if row.lane == 'discovered' else self._declared(row, path, info)

    def _missing(self, row: LedgerFile, *, renamed: bool) -> Choice | str:
        """A loss a look proved, with its guards, leaves. One only this turn saw leaves when it is isolated, and a file
        renamed after its read was marked needs a look to enroll the new spelling."""
        leaves = row.pending == 'withdraw' or (not renamed and self._isolated(row))
        return (row, None) if leaves else 'confirm'

    def _declared(self, row: LedgerFile, path: Path, info) -> Choice | str:
        if file_exclusion(info):
            return row, None
        declaration = self._sources.get(row.source_name)
        if row.selected_as is not None and declaration is not None and selected_by(
                declaration.path, declaration.files, self._root, row.selected_as, path):
            return row, declaration
        # Its owner no longer reaches it by the path recorded for it: only a complete look proves it lost.
        return (row, None) if row.pending == 'withdraw' else 'confirm'

    def _discovered(self, row: LedgerFile, path: Path, info) -> Choice | str:
        if None not in self._sources or not stat.S_ISREG(info.st_mode):
            return row, None
        decision = consider_discovered(self._root, path, ignore_rules=self._ignore_rules)
        if any(self._recorded_ignore.get(read, _UNRECORDED) != digest
               for read, _in_tree, digest in self._ignore_rules.ignore_files()):
            return 'policy'
        if isinstance(decision, DiscoveredFile):
            return row, self._sources[None]
        return (row, None) if decision.examined else 'unexamined'

    def _anchored(self, row: LedgerFile) -> bool:
        """Whether a file's absence proves it gone: the folder its owner takes it from is there now. The workspace's
        root is, or no turn runs. A file a declaration names is its own anchor, so its absence proves nothing."""
        if row.lane == 'discovered':
            return True
        declaration = self._sources.get(row.source_name)
        return declaration is not None and DeclaredWalk(
            declaration.path, declaration.files, self._root).kind == 'folder'

    def _isolated(self, row: LedgerFile) -> bool:
        """Whether a file its turn found gone is an isolated delete, which leaves on its turn: its absence proves it
        gone, the folder it lay in is still there, and each guard that could hold its loss has a witness that the
        loss is not whole, a sibling the guard counts that is owed nothing and still there. Any other loss is
        suspected to be part of a larger one, which only a complete look can decide."""
        if not self._anchored(row):
            return False
        if self._write_pending is not None:
            self._write_pending()  # Its guards count the rows and passages the pending write settles.
        try:
            if not file_probe.path_is_dir((self._root / row.source_path).parent):
                return False  # Its folder went with it: moved, removed, or on a drive no longer there.
        except OSError:
            return False
        name = row.source_name if row.lane == 'declared' else None
        if name is not None and self._guarded(name):
            # A sibling under its declaration witnesses the workspace's guard too.
            return self._witnessed(name)
        return not self._guarded(None) or self._witnessed(None)

    def _guarded(self, name: str | None) -> bool:
        """Whether a guard could hold a loss in the workspace (``name`` None) or in one declaration: it holds more
        files than a whole loss may take unheld, or it is a declaration that holds passages."""
        if file_ledger.count_files(self._conn, self._workspace_id, name) > MASS_LOSS_FILES:
            return True
        return name is not None and held_passages(self._conn, self._workspace_id, name)

    def _witnessed(self, name: str | None) -> bool:
        for key in file_ledger.unmarked_files(self._conn, self._workspace_id, name, limit=_WITNESSES):
            try:
                info = file_probe.path_stat(self._root / key)
            except OSError:
                continue
            if info is not None and stat.S_ISREG(info.st_mode):
                return True
        return False


def _may_prepare(row: LedgerFile, current: LedgerFile) -> bool:
    """Whether a file can be read ahead while ``current`` is. Discovery caches a folder's ignore files on first use:
    leave that first look to the actual turn so an edit during the preceding read is still observed."""
    if row.pending != 'read' or row.verdict is not None:
        return False
    return row.lane != 'discovered' or (
        current.lane == 'discovered'
        and row.source_path.rpartition('/')[0] == current.source_path.rpartition('/')[0])


def awaits_membership(key: str, row: LedgerFile | None, workspace: LedgerWorkspace) -> bool:
    """A watched turn uses the last membership decision, including the spelling the ledger actually recorded."""
    listing = workspace.listing
    if key in listing.unresolved:
        return True
    if not listing.inaccessible:
        return False
    path = workspace.selection_path(row) if row else None
    if path is None and row and row.source_name in workspace.anchors:
        path = workspace.anchors[row.source_name][0]
    return below_failed_listing(key, listing.inaccessible, path)


def root_available(root: Path) -> bool:
    try:
        return file_probe.path_is_dir(root)
    except OSError:
        return False


__all__ = ['FileOwners', 'awaits_membership', 'root_available']
