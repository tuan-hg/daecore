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

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from daecore._atomic_file import atomic_write_bytes
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect

_QUOTED_PATH_RE = re.compile(r"""["'](?P<path>[^"']+?\.js)["']""")


@dataclass(frozen=True)
class FileSnapshot:
    """Exact bytes and identity captured for compare-and-swap validation."""

    path: Path
    exists: bool
    content_hash: str | None
    payload: bytes | None


@dataclass(frozen=True)
class ScrubFilePlan:
    """One frozen orphan-reference edit derived from ``snapshot``."""

    snapshot: FileSnapshot
    output: bytes | None
    removed_count: int = 0


@dataclass(frozen=True)
class ProjectArtifactMigrationPlan:
    """Exact legacy removals and cleanup edits resolved before approval."""

    project_root: Path
    artifacts: tuple[FileSnapshot, ...]
    settings: ScrubFilePlan
    dispatchers: tuple[ScrubFilePlan, ...]
    dispatcher_members: tuple[Path, ...]

    @property
    def removed_count(self) -> int:
        return len(self.artifacts)

    @property
    def scrubbed_count(self) -> int:
        return self.settings.removed_count + sum(
            plan.removed_count for plan in self.dispatchers
        )


def _snapshot(path: Path) -> FileSnapshot:
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return FileSnapshot(path, False, None, None)
    return FileSnapshot(
        path,
        True,
        hashlib.sha256(payload).hexdigest(),
        payload,
    )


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


def _plan_settings_json_orphan_blocks(
    project_root: Path,
    removed_files: list[Path],
) -> ScrubFilePlan:
    settings = _snapshot(project_root / '.claude' / 'settings.json')
    if settings.payload is None:
        return ScrubFilePlan(settings, None)
    try:
        data = json.loads(settings.payload.decode('utf-8'))
    except json.JSONDecodeError:
        return ScrubFilePlan(settings, settings.payload)
    hooks_section = data.get('hooks')
    if not isinstance(hooks_section, dict):
        return ScrubFilePlan(settings, settings.payload)

    removed_file_keys = {_path_key(p) for p in removed_files}
    if not removed_file_keys:
        return ScrubFilePlan(settings, settings.payload)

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

    output = (
        (json.dumps(data, indent=2) + '\n').encode('utf-8')
        if scrubbed
        else settings.payload
    )
    return ScrubFilePlan(settings, output, scrubbed)


def _plan_dispatcher_orphan_entries(
    project_root: Path,
    removed_files: list[Path],
) -> tuple[tuple[ScrubFilePlan, ...], tuple[Path, ...]]:
    chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if not chains_dir.is_dir():
        return (), ()
    removed_file_keys = {_path_key(p) for p in removed_files}
    members = tuple(sorted(chains_dir.glob('*.js')))
    plans: list[ScrubFilePlan] = []
    for dispatcher in members:
        snapshot = _snapshot(dispatcher)
        if snapshot.payload is None:
            plans.append(ScrubFilePlan(snapshot, None))
            continue
        text = snapshot.payload.decode('utf-8')
        lines = text.splitlines(keepends=True)
        kept = []
        dropped = 0
        for line in lines:
            if _dispatcher_targets_removed_file(dispatcher, line, removed_file_keys):
                dropped += 1
                continue
            kept.append(line)
        output = ''.join(kept).encode('utf-8') if dropped else snapshot.payload
        plans.append(ScrubFilePlan(snapshot, output, dropped))
    return tuple(plans), members


def resolve_project_artifact_migration(
    project_root: Path,
    artifacts: list[Path],
) -> ProjectArtifactMigrationPlan:
    """Resolve every migration deletion and scrub against exact bytes."""
    artifact_snapshots = tuple(_snapshot(path) for path in artifacts)
    missing = [str(snapshot.path) for snapshot in artifact_snapshots if not snapshot.exists]
    if missing:
        raise OSError(f'legacy artifact changed during plan resolution: {missing[0]}')
    settings = _plan_settings_json_orphan_blocks(project_root, artifacts)
    dispatchers, members = _plan_dispatcher_orphan_entries(project_root, artifacts)
    return ProjectArtifactMigrationPlan(
        project_root=project_root,
        artifacts=artifact_snapshots,
        settings=settings,
        dispatchers=dispatchers,
        dispatcher_members=members,
    )


def _snapshot_mismatch(snapshot: FileSnapshot) -> str | None:
    try:
        actual = _snapshot(snapshot.path)
    except OSError as exc:
        return f'{snapshot.path}: could not validate preimage: {exc}'
    if actual.exists != snapshot.exists:
        return f'{snapshot.path}: existence changed after plan resolution'
    if actual.content_hash != snapshot.content_hash:
        return f'{snapshot.path}: content changed after plan resolution'
    return None


def validate_project_artifact_migration(
    plan: ProjectArtifactMigrationPlan,
) -> str | None:
    """Return the first stale-plan reason, or ``None`` when still applicable."""
    current_members = tuple(sorted(
        (plan.project_root / '.claude' / 'hooks' / 'chains').glob('*.js')
    ))
    if current_members != plan.dispatcher_members:
        return 'legacy dispatcher membership changed after plan resolution'
    snapshots = (
        *plan.artifacts,
        plan.settings.snapshot,
        *(item.snapshot for item in plan.dispatchers),
    )
    for snapshot in snapshots:
        mismatch = _snapshot_mismatch(snapshot)
        if mismatch:
            return mismatch
    return None


def apply_project_artifact_migration(
    plan: ProjectArtifactMigrationPlan,
) -> tuple[int, int]:
    """Apply one validated migration plan without rediscovery."""
    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)
    mismatch = validate_project_artifact_migration(plan)
    if mismatch:
        raise OSError(mismatch)
    removed = 0
    for snapshot in plan.artifacts:
        mismatch = _snapshot_mismatch(snapshot)
        if mismatch:
            raise OSError(mismatch)
        snapshot.path.unlink()
        removed += 1
    scrubbed = 0
    for scrub in (plan.settings, *plan.dispatchers):
        if not scrub.removed_count:
            continue
        mismatch = _snapshot_mismatch(scrub.snapshot)
        if mismatch:
            raise OSError(mismatch)
        if scrub.output is None or not atomic_write_bytes(scrub.snapshot.path, scrub.output):
            raise OSError(f'could not publish migration scrub: {scrub.snapshot.path}')
        scrubbed += scrub.removed_count
    return removed, scrubbed


def scrub_settings_json_orphan_blocks(
    project_root: Path,
    removed_files: list[Path],
) -> int:
    """Compatibility wrapper for one immediate settings scrub."""
    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)
    plan = _plan_settings_json_orphan_blocks(project_root, removed_files)
    if not plan.removed_count:
        return 0
    if _snapshot_mismatch(plan.snapshot) or plan.output is None:
        return 0
    return plan.removed_count if atomic_write_bytes(plan.snapshot.path, plan.output) else 0


def scrub_dispatcher_orphan_entries(
    project_root: Path,
    removed_files: list[Path],
) -> int:
    """Compatibility wrapper for immediate dispatcher scrubs."""
    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)
    plans, _members = _plan_dispatcher_orphan_entries(project_root, removed_files)
    total = 0
    for plan in plans:
        if not plan.removed_count or plan.output is None:
            continue
        if _snapshot_mismatch(plan.snapshot):
            continue
        if atomic_write_bytes(plan.snapshot.path, plan.output):
            total += plan.removed_count
    return total


__all__ = [
    'ProjectArtifactMigrationPlan',
    'apply_project_artifact_migration',
    'resolve_project_artifact_migration',
    'scrub_settings_json_orphan_blocks',
    'scrub_dispatcher_orphan_entries',
    'validate_project_artifact_migration',
]
