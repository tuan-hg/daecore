"""What a build shows while it brings a workspace up to date.

A heading names the workspace, and one live row under it names the work happening now: finding its files,
looking for changes, or indexing the files that changed, each with its count and the folder or file it is on.
When the workspace is done, one result line stays and says what the wait achieved.
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter

from daecore import term
from daecore.retrieval.ledger_comparison import SettleWatch, SweepResult

# How the result line counts a file read again, by why the comparison found it due.
_REASON_KIND = {'new': 'new', 'changed': 'changed', 'local': 'changed', 'owner': 'changed',
                'reader': 'reindexed', 'retry': 'reindexed'}
# The result line's kinds, in the order it names them.
_KINDS = ('new', 'changed', 'reindexed', 'removed', 'left out', 'could not be read')
# The live row repaints at most this often while files pass quickly.
_REPAINT_SECONDS = 0.1


class WorkspaceProgress(SettleWatch):
    """One workspace's part of a build on ``stream``: its phases on one live row under its heading, then
    its result line from :meth:`finish`. ``position`` of ``count`` places it among the workspaces one run
    works on, when there is more than one. Without ``report``, as in the background service, its progress
    still reaches observers but no result line is written. While ``unfinished``, files are left for a later part
    of the same run, which goes on with this object, so its one line counts them all."""

    def __init__(self, name: str, position: int | None, count: int | None, root, *, stream=None,
                 report: bool = True) -> None:
        self.name = name
        self.heading = (name, f'workspace {position} of {count}' if position and count and count > 1 else None)
        self._root = os.fspath(root)
        self._stream = stream if stream is not None else sys.stderr
        self._report = report
        self.unfinished = False
        self._bar: term.Progress | None = None
        self._phase: str | None = None
        self._shown = 0.0
        self._found = 0
        self._read = 0
        self._files = 0
        self._started = time.monotonic()
        self._reasons: dict[str, str] = {}
        self._kinds: Counter[str] = Counter()

    def found(self, path: str) -> None:
        """A survey found an eligible file at ``path``."""
        bar = self._show('Finding files', tally='found')
        self._found += 1
        if self._due():
            bar.update(self._found)
            folder = self._relative(path).rpartition('/')[0]
            bar.set_place(f'{folder}/' if folder else '')

    def compare(self, done: int, total: int, key: str) -> None:
        bar = self._show('Looking for changes', total=total)
        self._files = total
        if done == total or self._due():
            bar.set_place(key)
            bar.update(done)

    def looked(self, result: SweepResult) -> None:
        self._reasons.update(result.due)

    def reads(self, total: int) -> None:
        self._read = 0
        self._show('Indexing files', total=total, again=True)

    def turn(self, key: str) -> None:
        # A slow file is named while it runs: its place is shown before its read starts.
        if self._bar is not None and self._phase == 'Indexing files':
            self._bar.set_place(key)

    def turned(self, key: str, outcome: str | None) -> None:
        kind = self._kind(key, outcome)
        if kind:
            self._kinds[kind] += 1
        if self._bar is not None and self._phase == 'Indexing files':
            self._read += 1
            self._bar.update(self._read)

    def close(self, status: str = 'ok') -> None:
        """End the live row without a result line."""
        if self._bar is not None:
            bar, self._bar, self._phase = self._bar, None, None
            bar.close(status)

    def finish(self) -> None:
        """End the live row and leave the workspace's result line."""
        self.close()
        if self.unfinished or not self._report:
            return
        term.step('ok', self.name, detail=self.result(),
                  elapsed=term.fmt_secs(time.monotonic() - self._started), persistent=True, stream=self._stream)

    def result(self) -> str:
        """What the build did to the workspace's files: ``312 files · 3 new · 28 changed · 1 removed``,
        ``312 files indexed`` when every file was new to the index, or ``312 files · no changes``."""
        files = term.count(self._files, 'file')
        changes = [f'{self._kinds[kind]:,} {kind}' for kind in _KINDS if self._kinds[kind]]
        if self._files and self._kinds['new'] == self._files and len(changes) == 1:
            return f'{files} indexed'
        return f' {term.glyph("·", self._stream)} '.join([files, *(changes or ['no changes'])])

    def __enter__(self) -> WorkspaceProgress:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.close('interrupted' if issubclass(exc_type, KeyboardInterrupt) else 'fail')

    def _show(self, label: str, *, total: int | None = None, tally: str | None = None,
              again: bool = False) -> term.Progress:
        """The live row for ``label``, opened when the work moves on to it, or again for a new round."""
        if self._phase != label or again:
            self.close()
            self._phase, self._shown = label, 0.0
            if label == 'Finding files':
                self._found = 0
            self._bar = term.Progress(label, total, tally=tally, heading=self.heading, settle=False,
                                      stream=self._stream)
            self._bar.__enter__()
        return self._bar

    def _due(self) -> bool:
        now = time.monotonic()
        if now - self._shown < _REPAINT_SECONDS:
            return False
        self._shown = now
        return True

    def _relative(self, path: str) -> str:
        try:
            return os.path.relpath(path, self._root).replace(os.sep, '/')
        except ValueError:  # another drive: keep the path as written
            return path

    def _kind(self, key: str, outcome: str | None) -> str | None:
        reason = _REASON_KIND.get(self._reasons.get(key, ''), 'changed')
        if outcome == 'indexed':
            return reason
        if outcome == 'reused':
            # Unchanged text kept its passages: news only to an index that held nothing for the file.
            return 'new' if reason == 'new' else None
        return {'withdrawn': 'removed', 'left_out': 'left out', 'attempt': 'could not be read',
                'retry_read': 'could not be read'}.get(outcome or '')


def report_memory_search(memories: int, seconds: float, *, stream=None) -> None:
    """The memory-search result line beside the workspaces' lines: ``Memory search · 2m 10s — 4,215 memories``."""
    term.step('ok', 'Memory search', detail=term.count(memories, 'memory', 'memories'), elapsed=term.fmt_secs(seconds),
              persistent=True, stream=stream if stream is not None else sys.stderr)


__all__ = ['WorkspaceProgress', 'report_memory_search']
