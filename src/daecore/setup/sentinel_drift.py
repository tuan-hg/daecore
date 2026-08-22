"""Setup-owned sentinel drift inspection for assurance repair adapters."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from daecore.sentinel import (
    BreachKind,
    BreachReport,
    SentinelKey,
    SentinelRegistry,
    parse_ownership_line,
    verify_owned_text,
)
from daecore.setup.hook_manifest import (
    HOSTS,
    SCOPES,
    ManagedHook,
    hook_path,
    managed_hooks,
)


class SentinelFixAction(Enum):
    """How ``doctor --fix`` may remediate a setup sentinel issue."""

    BACKUP_THEN_SETUP = 'backup_then_setup'
    SETUP_ONLY = 'setup_only'
    BLOCK = 'block'


@dataclass(frozen=True)
class SetupSentinelIssue:
    """Sentinel issue at a known Daecore setup target path."""

    path: Path
    expected_key: SentinelKey
    detail: str
    action: SentinelFixAction
    breach_kind: BreachKind | None = None


def iter_hook_target_paths(project_root: Path) -> list[tuple[Path, ManagedHook]]:
    """Every managed hook target, at every scope it can occupy.

    Doctor used to watch four Claude paths, so a drifted `post`, `precompact`,
    or `lib` file — and every Cursor and Codex hook — was invisible to
    sentinel inspection and repair. The manifest is now the whole set.

    Retired tombstones are included, and that does not make them healthy
    requirements: :func:`collect_setup_sentinel_issues` classifies a target
    only when the file is actually on disk, so an absent tombstone is silence
    while a leftover one stays recognisable for backup and removal. Nothing
    deploys them — that set is :data:`ACTIVE_HOOKS`, and only the planner
    reads it.
    """
    return [
        (hook_path(entry, scope=scope, project_root=project_root), entry)
        for scope in SCOPES
        for host in HOSTS
        for entry in managed_hooks(host, scope=scope)
    ]


def collect_setup_sentinel_issues(project_root: Path) -> list[SetupSentinelIssue]:
    """Collect sentinel drift at known Daecore hook target paths."""
    registry = SentinelRegistry()
    issues: list[SetupSentinelIssue] = []
    for path, target in iter_hook_target_paths(project_root):
        if not path.exists():
            continue
        expected_key = SentinelKey.parse(target.ownership_key)
        if expected_key is None:
            raise ValueError(f'invalid hook target sentinel key: {target.ownership_key!r}')
        try:
            text = path.read_text(encoding='utf-8')
        except OSError:
            continue
        issue = classify_setup_sentinel_text(
            text,
            path=path,
            expected_key=expected_key,
            registry=registry,
        )
        if issue is not None:
            issues.append(issue)
    return issues


def classify_setup_sentinel_text(
    text: str,
    *,
    path: Path,
    expected_key: SentinelKey,
    registry: SentinelRegistry,
) -> SetupSentinelIssue | None:
    """Classify a single hook file's sentinel state."""
    ownership = parse_ownership_line(text, comment_prefix='//')
    if ownership is None:
        report = verify_owned_text(text, comment_prefix='//', registry=registry)
        kind = report.breach_kind if report else None
        detail = f'{path.name} has no parseable `{expected_key}@<version>` ownership line'
        if kind is not None:
            detail += f' ({kind.value})'
        return SetupSentinelIssue(
            path=path,
            expected_key=expected_key,
            detail=detail,
            action=SentinelFixAction.BACKUP_THEN_SETUP,
            breach_kind=kind,
        )

    observed_key, _observed_version = ownership
    if observed_key != expected_key:
        return SetupSentinelIssue(
            path=path,
            expected_key=expected_key,
            detail=(
                f'{path.name} is owned by {observed_key}, expected {expected_key}; '
                'refusing automatic overwrite'
            ),
            action=SentinelFixAction.BLOCK,
            breach_kind=BreachKind.UNKNOWN_KEY,
        )

    if observed_key in registry.retired_keys():
        # A retired key is not active ownership, so the ordinary verifier must
        # reject it. For cleanup only, validate it against the frozen retired
        # version and content hash before allowing backup/removal. Modified or
        # version-drifted files still fail closed.
        cleanup_registry = SentinelRegistry(
            keys={str(key): version for key, version in registry.all_items().items()},
            retired={},
        )
        report = verify_owned_text(
            text,
            comment_prefix='//',
            registry=cleanup_registry,
        )
        if report is None:
            return SetupSentinelIssue(
                path=path,
                expected_key=expected_key,
                detail=(
                    f'{path.name} carries retired sentinel {observed_key}; '
                    'backup and removal required'
                ),
                action=SentinelFixAction.BACKUP_THEN_SETUP,
            )
        return SetupSentinelIssue(
            path=path,
            expected_key=expected_key,
            detail=_report_detail(path, report),
            action=SentinelFixAction.BLOCK,
            breach_kind=report.breach_kind,
        )

    report = verify_owned_text(text, comment_prefix='//', registry=registry)
    if report is None:
        return None
    return SetupSentinelIssue(
        path=path,
        expected_key=expected_key,
        detail=_report_detail(path, report),
        action=_action_for_report(report),
        breach_kind=report.breach_kind,
    )


def _action_for_report(report: BreachReport) -> SentinelFixAction:
    if report.breach_kind in {
        BreachKind.OWNERSHIP_WITHOUT_MARKER,
        BreachKind.MARKER_PARSE_FAILED,
        BreachKind.VERSION_DRIFT,
    }:
        return SentinelFixAction.SETUP_ONLY
    if report.breach_kind is BreachKind.MARKER_WITHOUT_OWNERSHIP:
        return SentinelFixAction.BACKUP_THEN_SETUP
    return SentinelFixAction.BLOCK


def _report_detail(path: Path, report: BreachReport) -> str:
    observed = f'observed={report.observed}' if report.observed is not None else 'observed=<none>'
    expected = f'expected={report.expected}' if report.expected is not None else 'expected=<none>'
    return f'{path.name} sentinel breach: {report.breach_kind.value} ({observed}, {expected})'
