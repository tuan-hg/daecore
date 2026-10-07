"""Build host-by-host setup plans from the host inventory + templates + engines.

The planner is one generic walk over :data:`daecore.setup.hosts.HOST_INTEGRATIONS`:
each host's artifact rows name the template asset, target path, and merge
engine, so adding or changing a host integration is a data change in the
inventory, not a new planning function. A retired entry still on disk is
planned for removal: by its file's current engine when a current row manages
that file, else on its own. Nothing in here writes to disk.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.setup.merge._publish import publish_text, render_diff
from daecore.setup.merge.json_patch import JsonPatchEngine
from daecore.setup.merge.markdown_section import MarkdownSectionEngine
from daecore.setup.merge.toml_block import TomlBlockEngine
from daecore.setup.merge.types import (
    MergeAction,
    MergeEngine,
    MergePlan,
    SetupError,
    require_setup_write_authority,
)
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine

from . import template_root
from .hosts import (
    CONSTITUTION_SECTION,
    HOST_INTEGRATIONS,
    ArtifactSpec,
    HostIntegration,
    RetiredArtifact,
)
from .render import RenderParams, render


@dataclass
class HostPlan:
    """All planned actions for a single host."""

    host: str
    enabled: bool
    items: list[PlanItem] = field(default_factory=list)
    skip_reason: str | None = None
    planning_error: str | None = None


@dataclass
class PlanItem:
    """One target file: engine + path + computed `MergePlan`."""

    target_path: Path
    engine: MergeEngine
    template_text: str
    template_hash: str
    merge_plan: MergePlan
    expected_exists: bool | None = None
    expected_content_hash: str | None = None
    preimage_error: str | None = None


@dataclass(frozen=True)
class _TargetSnapshot:
    """Exact target bytes used to compute one merge payload and its CAS."""

    text: str | None
    exists: bool
    content_hash: str | None


def _read_target_snapshot(path: Path) -> _TargetSnapshot:
    """Read a target once so planning and compare-and-swap share a preimage."""
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return _TargetSnapshot(text=None, exists=False, content_hash=None)
    return _TargetSnapshot(
        text=payload.decode('utf-8'),
        exists=True,
        content_hash=hashlib.sha256(payload).hexdigest(),
    )


def _engine_for(artifact: ArtifactSpec, retired: tuple[RetiredArtifact, ...] = ()) -> MergeEngine:
    if artifact.kind == 'markdown-section':
        return MarkdownSectionEngine(CONSTITUTION_SECTION)
    if artifact.kind == 'json-patch':
        return JsonPatchEngine()
    if artifact.kind == 'toml-block':
        # Retired entries in this file go with its next write.
        same_file = [entry for entry in retired if entry.relpath == artifact.relpath]
        return TomlBlockEngine(
            retired_sentinels=[sentinel for entry in same_file for sentinel in entry.removal.sentinels],
            retired_tables=[table for entry in same_file for table in entry.tables],
        )
    if artifact.kind == 'whole-file-js':
        return WholeFileSentinelEngine('.js')
    raise SetupError(f'unknown artifact kind {artifact.kind!r}')


def build_plan(
    *,
    enabled_hosts: dict[str, bool],
    render_params: RenderParams,
) -> list[HostPlan]:
    """Compute a per-host plan list ready for confirm + apply.

    `enabled_hosts` is the post-detection user choice (or `--host` flag);
    a host that is `enabled=False` still appears in the return list so
    the CLI can render "skipping host=cursor (not enabled)" lines.
    """
    plans: list[HostPlan] = []
    for integration in HOST_INTEGRATIONS:
        if not enabled_hosts.get(integration.key, False):
            plans.append(HostPlan(
                host=integration.key, enabled=False, skip_reason='not selected',
            ))
            continue
        # A single host's parser/permission error must not abort sibling
        # hosts — record the failure and continue.
        try:
            plans.append(_plan_host(integration, render_params))
        except (SetupError, OSError, ValueError) as exc:
            detail = f'planning error: {exc}'
            plans.append(HostPlan(
                host=integration.key,
                enabled=False,
                skip_reason=detail,
                planning_error=detail,
            ))
    return plans


def _plan_host(
    integration: HostIntegration,
    params: RenderParams,
) -> HostPlan:
    items = [
        _plan_artifact(integration, artifact, target, params)
        for artifact in integration.artifacts
        for target in integration.artifact_paths(artifact)
    ]
    current = {artifact.relpath for artifact in integration.artifacts}
    for retired in integration.retired:
        if retired.relpath not in current:
            item = _plan_retired(integration, retired)
            if item is not None:
                items.append(item)
    return HostPlan(host=integration.key, enabled=True, items=items)


class _RetiredRemoval:
    """Applies the reviewed removal of a retired entry from a file no current
    row manages; `_plan_retired` plans it with uninstall's removal rules."""

    name = 'retired-removal'

    def plan(self, existing, template, version, *, template_hash) -> MergePlan:
        raise SetupError('a retired entry is planned from its removal, not from a template')

    def apply(self, path: Path, plan: MergePlan) -> None:
        if not plan.is_writable:
            return
        require_setup_write_authority()
        if plan.payload is None:
            path.unlink()  # Only the retired entry lived here.
        else:
            publish_text(path, plan.payload)


def _plan_retired(integration: HostIntegration, retired: RetiredArtifact) -> PlanItem | None:
    """A removal for a retired entry still on disk, or None when it is gone."""
    from daecore.setup.uninstall import UninstallItem, resolve_uninstall_plan

    target = integration.retired_path(retired)
    removal = retired.removal
    [resolved] = resolve_uninstall_plan([UninstallItem(
        target_path=target, kind=removal.kind, sentinels=list(removal.sentinels),
        json_paths=list(removal.json_paths), md_section=removal.md_section,
        sentinel_substring=removal.sentinel_substring, rationale=retired.rationale,
    )])
    if resolved.planned_status == 'noop':
        return None
    if resolved.planned_status != 'removed':
        raise SetupError(f'cannot plan removing {retired.rationale.lower()}: {resolved.planned_detail}')
    existing = target.read_text(encoding='utf-8')
    payload = resolved.payload.decode('utf-8') if resolved.payload is not None else None
    return PlanItem(
        target_path=target,
        engine=_RetiredRemoval(),
        template_text='',
        template_hash='',
        merge_plan=MergePlan(
            action=MergeAction.STALE_REFRESH,
            target_path=target,
            payload=payload,
            diff_preview=render_diff(existing, payload or ''),
            rationale=f'{retired.rationale}: {resolved.planned_detail}.',
        ),
        expected_exists=True,
        expected_content_hash=resolved.preimage_hash,
    )


def _plan_artifact(
    integration: HostIntegration,
    artifact: ArtifactSpec,
    target: Path,
    params: RenderParams,
) -> PlanItem:
    template_path = template_root().joinpath(*artifact.template.split('/'))
    raw_template = template_path.read_text(encoding='utf-8')
    rendered = render(raw_template, params)
    # `{{host_root}}` is a planner-stage fact, not a render parameter: the
    # same template row could serve two hosts with different roots, so the
    # substitution happens here where the root is known. Forward slashes keep
    # the value valid inside JSON strings on Windows.
    rendered = rendered.replace(
        '{{host_root}}', str(integration.root()).replace('\\', '/'),
    )
    template_hash = compute_content_hash(normalise_newlines(raw_template))
    engine = _engine_for(artifact, integration.retired)
    snapshot = _read_target_snapshot(target)
    merge_plan = engine.plan(
        snapshot.text,
        rendered,
        params.daecore_version,
        template_hash=template_hash,
    )
    merge_plan.target_path = target
    return PlanItem(
        target_path=target,
        engine=engine,
        template_text=rendered,
        template_hash=template_hash,
        merge_plan=merge_plan,
        expected_exists=snapshot.exists,
        expected_content_hash=snapshot.content_hash,
    )
