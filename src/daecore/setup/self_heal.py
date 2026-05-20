"""Self-heal scrubs for orphaned Daecore wiring.

Both scrubs are idempotent — safe to call repeatedly — and return the
count of items removed so callers can report drift. They operate on a
project root plus a caller-supplied list of just-deleted file paths;
neither walks the filesystem to discover orphans on its own. Callers
own the "what was deleted" tracking.

``scrub_settings_json_orphan_blocks`` removes ``_daecore_owned`` hook
blocks from workspace ``.claude/settings.json`` when the underlying
hook command file no longer exists on disk.
``scrub_dispatcher_orphan_entries`` removes dispatcher chain entries
under ``.claude/hooks/chains/*.js`` whose target hook file is absent.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def scrub_settings_json_orphan_blocks(
    project_root: Path,
    removed_files: list[Path],
) -> int:
    """Remove ``_daecore_owned`` hook blocks from ``.claude/settings.json``
    whose ``hooks[].command`` references a just-deleted file.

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

    removed_names = {p.name for p in removed_files}
    scrubbed = 0
    for event_name, entries in list(hooks_section.items()):
        if not isinstance(entries, list):
            continue
        kept = []
        for entry in entries:
            if not isinstance(entry, dict) or '_daecore_owned' not in entry:
                kept.append(entry)
                continue
            commands = entry.get('hooks', [])
            references_removed = any(
                isinstance(cmd, dict)
                and any(name in str(cmd.get('command', '')) for name in removed_names)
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
    stems = {p.stem for p in removed_files}
    if not stems:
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
            if any(f'/{stem}\'' in line or f'/{stem}"' in line for stem in stems):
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
