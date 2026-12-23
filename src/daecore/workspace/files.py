"""A registered project's file as it is now, read without waiting long for its drive."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Literal

from daecore.documents.text import normalize_document_text
from daecore.file_read import FileTooLargeError, read_regular_observation, regular_file_stamp
from daecore.filesystem_walk import INTRINSIC_SKIP_DIRS
from daecore.ignore_policy import WorkspaceIgnore
from daecore.text_decoding import decode_text
from daecore.workspace.path_spelling import listed_names, stored_spelling

ANSWER_SECONDS = 0.5
"""How long one file may hold a reply. A local file takes about a millisecond; a drive that is gone can take a minute."""
PATIENCE_SECONDS = 1.0
"""How long the files of one project may hold a whole reply, beyond ``FILE_SECONDS`` for each: a slow drive answers for
the first few, and the rest wait for a later reply."""
FILE_SECONDS = 0.02
FILE_BYTES_MAX = 1024 * 1024
FILES_KEPT = 64
"""How many opened files one reader keeps, so reading a whole store holds a bounded amount of text."""
KEPT_BYTES_MAX = 32 * 1024 * 1024
"""How much text of unchanged files a process keeps between replies, enough for about 1,500 source files."""
_SETTLED_NS = 3_000_000_000

Unread = Literal['private', 'ignored', 'too_large', 'not_text', 'unreadable', 'not_answering', 'settings_invalid']


class FileUnread(Exception):
    """A file's present text is not known; ``reason`` says why, and ``detail`` names the ignore rule or setting behind it."""

    def __init__(self, reason: Unread, detail: str = '') -> None:
        super().__init__(reason)
        self.reason, self.detail = reason, detail

    @property
    def closed(self) -> bool:
        """Whether Daecore never reads such a file, rather than failing to read it now."""
        return self.reason in ('private', 'ignored', 'too_large', 'not_text')


@dataclass(frozen=True, slots=True)
class FileText:
    """A file's normalized text, and its path in the project as its folders spell it."""

    path: str
    text: str


# Each project whose drive has not answered yet, with the read still waiting on it.
_unanswered: dict[str, threading.Thread] = {}
_unanswered_lock = threading.Lock()


def _within_time[T](project: str, read: Callable[[], T]) -> T:
    """``read()``, given up after ``ANSWER_SECONDS``. Until a given-up read ends, the project is not asked again, so a
    dead drive holds one reply once and keeps one thread."""
    with _unanswered_lock:
        if (waiting := _unanswered.get(project)) is not None and waiting.is_alive():
            raise FileUnread('not_answering')
        _unanswered.pop(project, None)
    outcome: dict[str, T] = {}
    failure: list[BaseException] = []

    def run() -> None:
        try:
            outcome['read'] = read()
        except BaseException as exc:  # noqa: BLE001 - carried to the caller's thread
            failure.append(exc)

    thread = threading.Thread(target=run, name='daecore-project-file', daemon=True)
    thread.start()
    thread.join(ANSWER_SECONDS)
    if thread.is_alive():
        with _unanswered_lock:
            _unanswered[project] = thread
        raise FileUnread('not_answering')
    if failure:
        raise failure[0]
    return outcome['read']


class _KeptTexts:
    """The texts this process read last. Each serves again while its file keeps its size and its time of change, so a
    view of every memory opens only the files that changed since the last one."""

    def __init__(self) -> None:
        self._texts: OrderedDict[Path, tuple[tuple, bytes]] = OrderedDict()
        self._size, self._lock = 0, threading.Lock()

    def read(self, path: Path, root: Path) -> str:
        """The normalized text of a file inside ``root``, which the caller has admitted."""
        with self._lock:
            kept = self._texts.get(path)
        if kept is not None and kept[0] == regular_file_stamp(path.stat()):
            return kept[1].decode('utf-8')
        data, stamp = read_regular_observation(path, max_bytes=FILE_BYTES_MAX, root=root)
        text = decode_text(data).text
        if '\0' in text:
            raise FileUnread('not_text')
        text = normalize_document_text(text)
        # A file changed moments ago can change again within the same tick of a coarse clock, unseen by its time.
        if time.time_ns() - stamp[-1] > _SETTLED_NS:
            self._keep(path, stamp, text.encode('utf-8'))
        return text

    def _keep(self, path: Path, stamp: tuple, text: bytes) -> None:
        with self._lock:
            self._size += len(text) - len(self._texts.pop(path, (None, b''))[1])
            self._texts[path] = stamp, text
            while self._size > KEPT_BYTES_MAX:
                self._size -= len(self._texts.popitem(last=False)[1][1])


_kept_texts = _KeptTexts()


def _private(path: str) -> bool:
    """Whether a path is never opened, whatever the project's rules say: a file of secrets, or a tool's own folder."""
    parts = PurePosixPath(path.lower()).parts
    return bool(parts) and (parts[-1] == '.env' or parts[-1].startswith('.env.')
                            or not INTRINSIC_SKIP_DIRS.isdisjoint(parts))


class ProjectFiles:
    """The files of registered projects as one reply sees them, each opened once under its project's ignore rules."""

    def __init__(self, roots: Mapping[str, str], *, clock: Callable[[], float] = time.monotonic) -> None:
        self._roots, self._clock = roots, clock
        self._patience: dict[str, float] = {}
        self._rules: dict[str, WorkspaceIgnore] = {}
        self._listed = cache(listed_names)
        self._read: OrderedDict[tuple[str, str], FileText | FileUnread | None] = OrderedDict()

    def read(self, workspace_id: str, path: str) -> FileText | None:
        """The file at a workspace-relative path, None when the project holds none; ``FileUnread`` when it cannot be
        known."""
        key = workspace_id, path
        if key not in self._read:
            try:
                self._read[key] = self._open(workspace_id, path)
            except FileUnread as exc:
                self._read[key] = exc
            if len(self._read) > FILES_KEPT:
                self._read.popitem(last=False)
        self._read.move_to_end(key)
        found = self._read[key]
        if isinstance(found, FileUnread):
            # A kept exception raised again would grow its traceback with every citation of the file.
            raise FileUnread(found.reason, found.detail)
        return found

    def _open(self, workspace_id: str, path: str) -> FileText | None:
        root = self._roots.get(workspace_id)
        if root is None:
            raise FileUnread('unreadable')
        if _private(path):
            raise FileUnread('private')
        if (patience := self._patience.get(workspace_id, PATIENCE_SECONDS)) <= 0:
            raise FileUnread('not_answering')
        rules = self._rules.get(workspace_id) or _ignore_rules(workspace_id)
        asked = self._clock()
        try:
            return _within_time(root, lambda: self._observe(workspace_id, Path(root), path, rules))
        except FileTooLargeError as exc:
            raise FileUnread('too_large') from exc
        except OSError as exc:
            raise FileUnread('unreadable') from exc
        finally:
            self._patience[workspace_id] = min(PATIENCE_SECONDS, patience + FILE_SECONDS - (self._clock() - asked))

    def _observe(self, workspace_id: str, root: Path, path: str, rules) -> FileText | None:
        """The file itself, on the thread that may wait for the drive."""
        base = root.resolve(strict=True)
        try:
            actual = (base / path).resolve(strict=True)
        except (FileNotFoundError, NotADirectoryError):
            return None
        if not actual.is_relative_to(base):
            raise FileUnread('private')
        if not actual.is_file():
            return None
        spelled = stored_spelling(actual.relative_to(base).as_posix(), base, listed=self._listed)
        if callable(rules):
            rules = self._rules[workspace_id] = rules(base)
        if _private(spelled):
            raise FileUnread('private')
        if rule := rules.exclusion_rule(path) or rules.exclusion_rule(spelled):
            raise FileUnread('ignored', _rule_words(rule, base))
        return FileText(spelled, _kept_texts.read(actual, base))


def _rule_words(rule: Mapping[str, str | None], root: Path) -> str:
    """An ignore rule as a reply names it. A settings file outside the project is not located for the agent."""
    if rule['pattern'] is None:
        return f'{rule["path"]} is a linked Git worktree, which is its own workspace'
    source = Path(rule['source'])
    if source.is_absolute():
        source = source.relative_to(root).as_posix() if source.is_relative_to(root) else "your Git ignore settings"
    return f'the pattern "{rule["pattern"]}" in {source} leaves out {rule["path"]}'


def _ignore_rules(workspace_id: str) -> Callable[[Path], WorkspaceIgnore]:
    """How to build a project's ignore rules from its folder and the patterns configured for it now."""
    from daecore.config import (
        AuthorityConfigError,
        authority_config_path,
        load_authority_document,
        resolve_workspace_policy,
        setting_at_fault,
    )

    settings = authority_config_path()
    try:
        patterns = resolve_workspace_policy(load_authority_document(settings), workspace_id).ignore_patterns
    except AuthorityConfigError as exc:
        # The last accepted settings may lack a rule this file adds, so they cannot stand in for it here.
        raise FileUnread('settings_invalid', setting_at_fault(exc, settings) or f'{settings.name} is not valid') from exc
    except (OSError, ValueError) as exc:
        # Without the rules nobody can say that the file may be read.
        raise FileUnread('unreadable') from exc
    return lambda root: WorkspaceIgnore(root, patterns)


__all__ = ['ANSWER_SECONDS', 'FILES_KEPT', 'FILE_BYTES_MAX', 'FILE_SECONDS', 'FileText', 'FileUnread', 'KEPT_BYTES_MAX',
           'PATIENCE_SECONDS', 'ProjectFiles']
