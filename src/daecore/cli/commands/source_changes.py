"""`daecore sources --ignore` and `--declare`: save lines in a workspace's settings and show what they change."""
from __future__ import annotations

import os
import re
import sys
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore import term
from daecore.status.sources import (
    SourceSelectionError,
    path_in_workspace,
    selected_workspace,
)
from daecore.workspace.intake_settings import toml_string

_FILES_SHOWN = 10
# A shell such as Git Bash turns `/drafts/` into a full path before Daecore sees it.
_FULL_PATH = re.compile(r'!?(?:[A-Za-z]:[\\/]|\\\\)')


@dataclass(frozen=True)
class _Effect:
    """The files that saved lines take out of the index or put into it, or why they could not be counted."""

    excluded: tuple[str, ...] = ()
    included: tuple[str, ...] = ()
    cited: tuple[str, ...] | None = ()
    unknown: str | None = None


@dataclass(frozen=True)
class SourceChange:
    """One change to a workspace's settings, as a person and a program are told about it."""

    kind: str
    entry: object
    settings: Path
    lines: tuple[str, ...]
    saved: bool
    effect: _Effect = _Effect()

    def payload(self) -> dict:
        effect = self.effect
        known = effect.unknown is None
        return {
            'workspace': {'workspace_id': self.entry.workspace_id, 'name': self.entry.display_name},
            'change': self.kind, 'saved': self.saved, 'settings_path': str(self.settings), 'lines': list(self.lines),
            'excluded': list(effect.excluded) if known else None,
            'newly_included': list(effect.included) if known else None,
            'memory_cites': None if effect.cited is None or not known else list(effect.cited),
            'not_counted': effect.unknown,
        }


def save_change(args) -> SourceChange:
    if args.ignore:
        return _ignore(args.workspace, args.ignore)
    return _declare(args.workspace, args.declare, tuple(args.files or ()))


def _policy(entry):
    from daecore.config import load_authority_document, resolve_workspace_policy

    document = load_authority_document()
    return document, resolve_workspace_policy(document, entry.workspace_id)


def _ignore(workspace, lines) -> SourceChange:
    from daecore.ignore_policy import pattern_problem
    from daecore.workspace.section_text import with_ignore_lines
    from daecore.workspace.settings_writes import extend_section

    for line in lines:
        if issue := pattern_problem(line):
            raise SourceSelectionError(f'--ignore {issue}')
        if _FULL_PATH.match(line):
            raise SourceSelectionError(f'--ignore needs a pattern such as /drafts/, not the full path {line}. '
                                       'In Git Bash, put MSYS_NO_PATHCONV=1 before the command')
    entry, _ = selected_workspace(workspace, '--ignore')
    document, policy = _policy(entry)
    own = document.stanzas[entry.workspace_id].ignore_patterns
    new = ()
    for line in lines:
        if not _in_force(line, (*own, *new)):
            new = (*new, line)
    if not new:
        return SourceChange('ignore', entry, document.path, tuple(dict.fromkeys(lines)), saved=False)
    effect = _effect(entry, policy, patterns=new)
    with _by_hand(entry, tuple(f'{toml_string(line)},' for line in new), 'to its ignore patterns'):
        extend_section(entry.workspace_id, document.content_sha256,
                       lambda text: with_ignore_lines(text, entry.workspace_id, new), ignore=new)
    return SourceChange('ignore', entry, document.path, new, saved=True, effect=effect)


@contextmanager
def _by_hand(entry, lines: tuple[str, ...], place: str):
    """Give a person the lines to add when Daecore cannot extend the section they wrote."""
    from daecore.workspace.section_text import SectionNotEditable

    try:
        yield
    except SectionNotEditable as exc:
        raise ValueError(f"{entry.display_name}'s section in daecore.toml is written in a form Daecore cannot extend. "
                         f"Add this {place} yourself: {' '.join(lines)}") from exc


def _in_force(line: str, patterns: tuple[str, ...]) -> bool:
    """Whether these patterns hold the line already, with no later one of the other kind that could override it."""
    if line not in patterns:
        return False
    after = patterns[len(patterns) - patterns[::-1].index(line):]
    return all(later.startswith('!') == line.startswith('!') for later in after)


def _declare(workspace, source_path: str, files: tuple[str, ...]) -> SourceChange:
    from daecore.workspace.section_text import source_block, with_source
    from daecore.workspace.settings_writes import extend_section

    entry, base = selected_workspace(workspace, '--declare')
    relative = path_in_workspace(entry, base, source_path, '--declare')
    _require_right_kind(Path(entry.root_path) / relative, relative, files)
    document, policy = _policy(entry)
    same = next((source for source in policy.sources
                 if os.path.normcase(source.path.strip('/')) == os.path.normcase(relative)), None)
    if same is not None and same.files != files:
        raise SourceSelectionError(f'{relative} is already declared as {same.name}; change its files lines in {document.path}')
    # The table's first line holds the workspace's ID, which only the file itself shows.
    block = tuple(source_block(entry.workspace_id, same.name if same else _name(relative, policy.sources), relative, files)[1:])
    if same is not None:
        return SourceChange('declare', entry, document.path, block, saved=False)
    source = _source(entry, relative, files, policy.sources)
    effect = _effect(entry, policy, sources=(source,))
    with _by_hand(entry, block, 'as one of its sources'):
        extend_section(entry.workspace_id, document.content_sha256, lambda text: with_source(
            text, entry.workspace_id, source.name, source.path, source.files), source=source)
    return SourceChange('declare', entry, document.path, block, saved=True, effect=effect)


def _require_right_kind(path: Path, relative: str, files: tuple[str, ...]) -> None:
    from daecore import file_probe

    if not file_probe.path_exists(path):
        raise SourceSelectionError(f'{relative} does not exist in this workspace')
    if file_probe.path_is_dir(path):
        if not files:
            raise SourceSelectionError(f'{relative} is a folder; add --files "*.html" to index one kind of file, or '
                                       '--files "*" to index every file in it that Daecore can read')
    elif files:
        raise SourceSelectionError(f'{relative} is one file; --files is only for a folder')


def _source(entry, relative: str, files: tuple[str, ...], declared):
    """The declared source, refused here for whatever a build would refuse it for."""
    from daecore.config import ConfigError, parse_sources
    from daecore.eligibility.survey_walk import survey_workspace

    table = {'name': _name(relative, declared), 'path': relative, **({'files': list(files)} if files else {})}
    try:
        source, = parse_sources([table])
        survey_workspace(Path(entry.root_path), declarations=[source], discovers=False, ignore_rules=None, strict=True)
    except (ConfigError, ValueError) as exc:
        raise SourceSelectionError(f'--declare refused {relative}: {exc}') from exc
    return source


def _name(relative: str, declared) -> str:
    """A source name made from the file or folder name: ``records/Daily Builds.csv`` becomes ``daily_builds``."""
    stem = unicodedata.normalize('NFKD', Path(relative).stem).encode('ascii', 'ignore').decode().lower()
    name = re.sub(r'[^a-z0-9]+', '_', stem).strip('_')
    name = (name if name[:1].isalpha() else f'source_{name}'.rstrip('_'))[:32]
    taken, number, candidate = {source.name for source in declared}, 2, name
    while candidate in taken:
        ending = f'_{number}'
        candidate, number = f'{name[:32 - len(ending)]}{ending}', number + 1
    return candidate


def _effect(entry, policy, **added) -> _Effect:
    """What the lines change, worked out before they are saved. A folder that cannot be listed does not stop the save."""
    from daecore import exception_text
    from daecore.status.source_review import listing_change

    try:
        change = listing_change(Path(entry.root_path), policy, **added)
    except (OSError, RuntimeError) as exc:
        return _Effect(unknown=exception_text.error_kind(exc) if isinstance(exc, OSError) else
                       'Daecore could not read every folder of the workspace')
    excluded = tuple(change['excluded'])
    return _Effect(excluded, tuple(change['newly_included']), _cited(entry, excluded))


def _cited(entry, excluded: tuple[str, ...]) -> tuple[str, ...] | None:
    from daecore.status.source_review import cited_files
    from daecore.workspace.registry import load_registry

    if not excluded:
        return ()
    try:
        return tuple(cited_files(load_registry(), entry.workspace_id, excluded))
    except Exception:  # noqa: BLE001 - an index that cannot answer never stops a change to the settings
        return None


def render_change(change: SourceChange, *, verbose: bool) -> None:
    out, name = sys.stdout, change.entry.display_name
    ignore = change.kind == 'ignore'
    term.header('Sources', stream=out)
    if change.saved:
        term.section(f'Added to {name} in {change.settings}', stream=out)
    else:
        term.section(f'Already saved for {name} in {change.settings}', stream=out)
    for line in change.lines:
        _write(f'{toml_string(line)},' if ignore else line)
    if not change.saved:
        term.summary('Nothing to save', stream=out)
        return
    _render_effect(change.effect, ignore=ignore, verbose=verbose)
    saved, undo = (('Source saved', 'this source') if not ignore else ('Ignore pattern saved', 'this line')
                   if len(change.lines) == 1 else ('Ignore patterns saved', 'these lines'))
    term.summary(saved, notes=(_when_indexed(change.entry), f'To undo this, delete {undo} from daecore.toml'), stream=out)


def _write(line: str) -> None:
    term.emit_line(f'  {line}', stream=sys.stdout, required=True)


def _render_effect(effect: _Effect, *, ignore: bool, verbose: bool) -> None:
    out = sys.stdout
    if effect.unknown is not None:
        term.step('warn', 'The affected files were not counted', detail=effect.unknown, stream=out)
        return
    for paths, title in ((effect.excluded, f"Daecore will no longer index {term.count(len(effect.excluded), 'file')}"),
                         (effect.included, f"Daecore will index {term.count(len(effect.included), 'more file')}")):
        if not paths:
            continue
        term.section(title, stream=out)
        for line in _some(paths, verbose):
            _write(line)
    if effect.cited:
        term.step('warn', f"Saved memories cite {term.count(len(effect.cited), 'of these files', 'of these files')}",
                  detail=', '.join(_some(effect.cited, verbose)), stream=out)
    elif effect.cited is None:
        term.step('info', 'Memories that cite these files were not checked', stream=out)
    if not effect.excluded and not effect.included:
        term.step('info', 'No indexed file changes now' if ignore else 'Daecore already indexes everything this source names',
                  detail='files you add later can match' if ignore else None, stream=out)


def _some(paths: tuple[str, ...], verbose: bool) -> tuple[str, ...]:
    """The first few paths and how many more there are, or all of them."""
    more = 0 if verbose else len(paths) - _FILES_SHOWN
    return paths if more <= 0 else (*paths[:_FILES_SHOWN], f'and {more:,} more')


def _when_indexed(entry) -> str:
    """When search follows the saved lines."""
    from daecore.server.watch.update_policy import automatic_sync_enabled
    from daecore.sync.watcher_evidence import read_watcher_evidence

    if entry.disabled:
        return f'Search changes after you enable {entry.display_name}'
    if automatic_sync_enabled() and read_watcher_evidence()[0]:
        return 'Daecore updates search in the background'
    return 'Run `daecore sync` to update search'


__all__ = ['SourceChange', 'render_change', 'save_change']
