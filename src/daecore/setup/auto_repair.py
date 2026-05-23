"""Auto-repair scrubs for orphaned Daecore wiring.

Both scrubs are idempotent — safe to call repeatedly — and return the
count of items removed so callers can report drift. They operate on a
project root plus a caller-supplied list of just-deleted file paths;
neither walks the filesystem to discover orphans on its own. Callers
own the "what was deleted" tracking.

``scrub_settings_json_orphan_blocks`` removes hook blocks from workspace
``.claude/settings.json`` when the underlying hook command references a
file the migrate step just deleted.
``scrub_dispatcher_orphan_entries`` removes dispatcher chain entries
under ``.claude/hooks/chains/*.js`` whose target hook file is absent.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

_QUOTED_PATH_RE = re.compile(r"""["'](?P<path>[^"']+?\.js)["']""")


def _path_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path))).replace('\\', '/')


def _command_path_tokens(command: str) -> list[str]:
    tokens: list[str] = [m.group('path') for m in _QUOTED_PATH_RE.finditer(command)]
    for token in command.split():
        stripped = token.strip().strip('"\'')
        if stripped.endswith('.js') and stripped not in tokens:
            tokens.append(stripped)
    return tokens


def _normalise_command_path(project_root: Path, token: str) -> Path:
    expanded = (
        token.replace('${CLAUDE_PROJECT_DIR}', str(project_root))
        .replace('$CLAUDE_PROJECT_DIR', str(project_root))
        .replace('%CLAUDE_PROJECT_DIR%', str(project_root))
    )
    path = Path(expanded)
    if path.is_absolute():
        return path
    parts = path.parts
    if parts and parts[0] == 'hooks':
        return project_root / '.claude' / path
    return project_root / path


def _command_references_removed_file(
    project_root: Path,
    command: str,
    removed_file_keys: set[str],
) -> bool:
    for token in _command_path_tokens(command):
        if _path_key(_normalise_command_path(project_root, token)) in removed_file_keys:
            return True
    return False


def _dispatcher_targets_removed_file(
    dispatcher: Path,
    line: str,
    removed_file_keys: set[str],
) -> bool:
    for quoted in re.findall(r"""["'](?P<target>\.\./[^"']+)["']""", line):
        target = dispatcher.parent / quoted
        if target.suffix != '.js':
            target = target.with_suffix('.js')
        if _path_key(target) in removed_file_keys:
            return True
    return False


def scrub_settings_json_orphan_blocks(
    project_root: Path,
    removed_files: list[Path],
) -> int:
    """Remove hook blocks from ``.claude/settings.json`` whose
    ``hooks[].command`` references a just-deleted file.

    Returns the number of blocks scrubbed. Idempotent: no-op when
    ``settings.json`` is absent, malformed, or contains no matching
    orphans.
    """
    settings_path = project_root / '.claude' / 'settings.json'
    if not settings_path.is_file():
        return 0
    try:
        data = json.loads(settings_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return 0
    hooks_section = data.get('hooks')
    if not isinstance(hooks_section, dict):
        return 0

    removed_file_keys = {_path_key(p) for p in removed_files}
    if not removed_file_keys:
        return 0

    scrubbed = 0
    for event_name, entries in list(hooks_section.items()):
        if not isinstance(entries, list):
            continue
        kept = []
        for entry in entries:
            if not isinstance(entry, dict):
                kept.append(entry)
                continue
            commands = entry.get('hooks', [])
            references_removed = any(
                isinstance(cmd, dict)
                and _command_references_removed_file(
                    project_root,
                    str(cmd.get('command', '')),
                    removed_file_keys,
                )
                for cmd in commands
            )
            if references_removed:
                scrubbed += 1
            else:
                kept.append(entry)
        hooks_section[event_name] = kept

    if scrubbed > 0:
        tmp = settings_path.with_suffix(settings_path.suffix + '.daecore-migrate.tmp')
        tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, settings_path)
    return scrubbed


def scrub_dispatcher_orphan_entries(
    project_root: Path,
    removed_files: list[Path],
) -> int:
    """Remove ``['name', '../sub/<stem>']`` lines from
    ``.claude/hooks/chains/*.js`` when ``<stem>`` is a just-deleted hook.

    Returns total lines removed. Line-based scan avoids a JS parser
    dependency; adjacent comments may be orphaned in the kept output.
    """
    chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if not chains_dir.is_dir():
        return 0
    removed_file_keys = {_path_key(p) for p in removed_files}
    if not removed_file_keys:
        return 0

    total_removed = 0
    for dispatcher in sorted(chains_dir.glob('*.js')):
        try:
            text = dispatcher.read_text(encoding='utf-8')
        except OSError:
            continue
        lines = text.splitlines(keepends=True)
        kept = []
        dropped = 0
        for line in lines:
            if _dispatcher_targets_removed_file(dispatcher, line, removed_file_keys):
                dropped += 1
                continue
            kept.append(line)
        if dropped > 0:
            tmp = dispatcher.with_suffix('.js.daecore-migrate.tmp')
            tmp.write_text(''.join(kept), encoding='utf-8')
            os.replace(tmp, dispatcher)
            total_removed += dropped
    return total_removed


__all__ = [
    'scrub_settings_json_orphan_blocks',
    'scrub_dispatcher_orphan_entries',
]
