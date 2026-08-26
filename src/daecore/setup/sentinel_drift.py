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
from daecore.setup.hosts import HOST_INTEGRATIONS, ArtifactSpec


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


def iter_whole_file_targets() -> list[tuple[Path, ArtifactSpec]]:
    """Every managed whole-file script target across the host inventory.

    The host inventory contains only live managed files, so an obsolete
    local hook cannot become a permanent product compatibility path.
    """
    return [
        (path, artifact)
        for integration in HOST_INTEGRATIONS
        for artifact in integration.artifacts
        for path in integration.artifact_paths(artifact)
        if artifact.kind == 'whole-file-js'
    ]


def _artifact_ownership_key(artifact: ArtifactSpec) -> str:
    """The `_daecore_owned` key a whole-file artifact carries, sans version."""
    substring = artifact.removal.sentinel_substring or ''
    key = substring.rpartition(':')[2].strip()
    return key.rsplit('@', 1)[0]


def collect_setup_sentinel_issues() -> list[SetupSentinelIssue]:
    """Collect sentinel drift at known Daecore-owned script target paths."""
    registry = SentinelRegistry()
    issues: list[SetupSentinelIssue] = []
    for path, artifact in iter_whole_file_targets():
        if not path.exists():
            continue
        ownership_key = _artifact_ownership_key(artifact)
        expected_key = SentinelKey.parse(ownership_key)
        if expected_key is None:
            raise ValueError(f'invalid artifact sentinel key: {ownership_key!r}')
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
