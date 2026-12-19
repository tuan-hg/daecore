"""Whether a change to a file or folder can change what a workspace holds."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from daecore.config import Config
from daecore.filesystem_walk import logical_relative_path
from daecore.ignore_policy import WorkspaceIgnore

# Ignore rules per workspace root and pattern tuple, kept until an ignore file
# of that workspace changes.
_IGNORE_RULES_LIMIT = 64
_ignore_rules_lock = threading.Lock()
_ignore_rules: dict[tuple[str, tuple[str, ...]], WorkspaceIgnore] = {}


@dataclass
class _IndexAnswer:
    """The index's last answer for one workspace: whether it walked under ``rules`` as they had consulted
    ``consulted``, when it was asked, and whether a comparison was asked for while it disagreed."""

    rules: WorkspaceIgnore
    consulted: tuple
    agrees: bool
    asked_at: float
    compared: bool = False


# An answer is trusted this long, so a walk under other rules is noticed within it; the watcher's own
# comparison of a workspace makes the next decision ask again at once.
_ANSWER_SECONDS = 5.0
_answers: dict[str, _IndexAnswer] = {}


def _config_ignore_rules(config: Config) -> WorkspaceIgnore:
    """The served config's ignore rules: repository ignore files, then its patterns.

    Every filesystem event is routed through these rules, so one instance per
    workspace root keeps the ignore files it has read until
    `forget_ignore_rules` drops it after one of them changes.
    """
    patterns = tuple(getattr(config, 'ignore_patterns', ()))
    key = (_root_key(config.repo_root), patterns)
    with _ignore_rules_lock:
        rules = _ignore_rules.get(key)
        if rules is None:
            if len(_ignore_rules) >= _IGNORE_RULES_LIMIT:
                _ignore_rules.clear()
            rules = _ignore_rules[key] = WorkspaceIgnore(Path(config.repo_root), patterns)
    return rules


def forget_ignore_rules(root: Path) -> None:
    """Drop the cached rules of the workspace at ``root``; the next event reads them again."""
    key = _root_key(root)
    with _ignore_rules_lock:
        for cached in [cached for cached in _ignore_rules if cached[0] == key]:
            del _ignore_rules[cached]


def forget_index_answer(root: Path) -> None:
    """Ask the index again at the next decision for the workspace at ``root``, as after a comparison of it."""
    with _ignore_rules_lock:
        _answers.pop(_root_key(root), None)


def _index_agrees(config: Config) -> bool:
    """Whether the index last walked the workspace under the ignore rules held here for it.

    Only then does a path those rules exclude hold no passages, so a change there needs no turn and no
    comparison. Until a walk applies changed rules, such a path goes on: its turn withdraws what it held
    without reading it. An agreement is reused only for the same rules that have consulted no other ignore
    file since. A disagreement is reused for its whole time, even across new rules, and reads the rules
    again, so a walk under newer rules is agreed with next time. An index that cannot answer agrees with
    nothing.
    """
    from daecore.retrieval import applied_rules

    rules = _config_ignore_rules(config)
    consulted = rules.ignore_files()
    key = _root_key(config.repo_root)
    now = time.monotonic()
    with _ignore_rules_lock:
        held = _answers.get(key)
    if held is not None and now - held.asked_at < _ANSWER_SECONDS and (
            not held.agrees or (held.rules is rules and held.consulted == consulted)):
        return held.agrees
    try:
        agrees = applied_rules.index_walked_under(config, consulted)
    except Exception:  # noqa: BLE001 - an index that cannot answer agrees with nothing
        agrees = False
    if not agrees:
        forget_ignore_rules(Path(config.repo_root))
    with _ignore_rules_lock:
        if len(_answers) >= _IGNORE_RULES_LIMIT:
            _answers.clear()
        _answers[key] = _IndexAnswer(rules, consulted, agrees, now)
    return agrees


def _comparison_owed(config: Config) -> bool:
    """Whether a change to a folder the rules exclude asks for a comparison of the workspace.

    Only while the index disagrees, and once per disagreement: the comparison that applies the rules covers
    every folder, so later changes add nothing to it.
    """
    if _index_agrees(config):
        return False
    with _ignore_rules_lock:
        held = _answers.get(_root_key(config.repo_root))
        if held is not None:
            if held.compared:
                return False
            held.compared = True
    return True


def is_corpus_event_candidate(path: Path) -> bool:
    """Cheap parser-surface filter before workspace, ignore, or index reads."""

    from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES

    return path.suffix.lower() in PARSER_DOCUMENT_SUFFIXES


def is_ignore_file_event(path: Path) -> bool:
    """Whether ``path`` is a `.gitignore` or a repository's `.git/info/exclude`."""
    if os.path.normcase(path.name) == '.gitignore':
        return True
    parent = path.parent
    return (
        os.path.normcase(path.name) == 'exclude'
        and os.path.normcase(parent.name) == 'info'
        and os.path.normcase(parent.parent.name) == '.git'
    )


def declared_source_may_hold(config: Config, abs_path: Path) -> bool:
    """Whether a declaration of the event's workspace can select this path.

    A declaration takes files of any suffix, so a path the suffix filter drops
    still goes on to routing when it lies where a declaration can select it.
    """
    from daecore.eligibility.declared import within_declaration

    root = Path(config.repo_root)
    return any(
        within_declaration(source.path, root, abs_path)
        for source in getattr(config, 'sources', ()) if getattr(source, 'origin', 'declared') != 'discovered'
    )


def discovery_enters(config: Config, folder: str) -> bool:
    """Whether the discovery walk enters ``folder``, given relative to the workspace root.

    The walk enters every folder from the root down except an intrinsic one such as `.git`
    and one the ignore layers exclude, and none while discovery is switched off.
    """
    from daecore.eligibility.boundaries import enters_intrinsic

    if not config.discovery.enabled:
        return False
    if folder in ('', '.'):
        return True
    return not (enters_intrinsic(PurePosixPath(folder).parts)
                or _config_ignore_rules(config).is_ignored(folder, is_dir=True))


def ignore_file_matters(config: Config, path: Path) -> bool:
    """Whether a changed ignore file can change what discovery offers.

    A `.gitignore` inside a folder discovery never enters cannot; the
    repository's `info/exclude` always can.
    """
    if os.path.normcase(path.name) != '.gitignore':
        return True
    return discovery_enters(config, logical_relative_path(path.parent, config.repo_root))


def file_event_matters(config: Config, file: str | Path) -> bool:
    """Whether a change to ``file``, inside the workspace, can change what the workspace holds.

    A declaration may select it, or discovery enters its folder and the ignore layers leave the
    file itself. A file inside an intrinsic folder such as `.git` never counts. Any other file
    counts unless the index agrees it last walked the workspace under these rules, because until
    then it may still hold passages. A file that cannot be judged counts.
    """
    from daecore.eligibility.boundaries import enters_intrinsic

    path = Path(file)
    try:
        if declared_source_may_hold(config, path):
            return True
        relative = logical_relative_path(path, config.repo_root)
        folder = PurePosixPath(relative).parent
        if enters_intrinsic(folder.parts):
            return False
        if (discovery_enters(config, folder.as_posix())
                and not _config_ignore_rules(config).is_ignored(relative, is_dir=False)):
            return True
        return not _index_agrees(config)
    except Exception:  # noqa: BLE001 - a file that cannot be judged reaches its turn
        return True


def folder_event_matters(config: Config, folder: str | Path) -> bool:
    """Whether a change to ``folder`` can change which files the workspace takes.

    Only a folder strictly inside the workspace that no walk enters cannot: an intrinsic
    folder, or one discovery does not enter where no declaration selects anything at or
    below it. While the index disagrees that it last walked the workspace under these
    rules, the first such folder still counts, once, so a comparison applies them. A
    declaration ignores the ignore layers, so both directions count. A folder that cannot
    be judged counts, so the workspace is compared rather than a change missed.
    """
    from daecore.eligibility.boundaries import enters_intrinsic
    from daecore.eligibility.declared import within_declaration

    root, path = Path(config.repo_root), Path(folder)
    if not lexically_within_or_equal(path, root) or lexically_within_or_equal(root, path):
        return True
    try:
        relative = logical_relative_path(path, root)
        if enters_intrinsic(PurePosixPath(relative).parts):
            return False
        if discovery_enters(config, relative):
            return True
        for source in getattr(config, 'sources', ()):
            if getattr(source, 'origin', 'declared') == 'discovered':
                continue
            anchor = Path(source.path).expanduser()
            if within_declaration(source.path, root, path) or within_declaration(
                    str(path), root, anchor if anchor.is_absolute() else root / anchor):
                return True
        return _comparison_owed(config)
    except Exception:  # noqa: BLE001 - a folder that cannot be judged is compared, never skipped
        return True


def _root_key(root) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(root)))


def lexically_within_or_equal(path: str | Path, root: str | Path) -> bool:
    """Whether ``path`` is ``root`` or under it, comparing normalized absolute text without resolving links."""
    path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
    root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
    return path_text == root_text or path_text.startswith(root_text + os.sep)
