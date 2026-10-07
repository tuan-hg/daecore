"""Build host-by-host setup plans from the host inventory + templates + engines.

The planner is one generic walk over :data:`daecore.setup.hosts.HOST_INTEGRATIONS`:
each host's artifact rows name the template asset, target path, and merge
engine, so adding or changing a host integration is a data change in the
inventory, not a new planning function. Nothing in here writes to disk.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.setup.merge.json_patch import JsonPatchEngine
from daecore.setup.merge.markdown_section import MarkdownSectionEngine
from daecore.setup.merge.toml_block import TomlBlockEngine
from daecore.setup.merge.types import MergeEngine, MergePlan, SetupError
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine

from . import template_root
from .hosts import (
    CONSTITUTION_SECTION,
    HOST_INTEGRATIONS,
    ArtifactSpec,
    HostIntegration,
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


def _engine_for(artifact: ArtifactSpec) -> MergeEngine:
    if artifact.kind == 'markdown-section':
        return MarkdownSectionEngine(CONSTITUTION_SECTION)
    if artifact.kind == 'json-patch':
        return JsonPatchEngine()
    if artifact.kind == 'toml-block':
        from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

        # A tool table under Daecore's own MCP server configures a tool only
        # while that tool is in production.
        return TomlBlockEngine(production_tools=PUBLIC_MCP_TOOL_NAMES)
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
    return HostPlan(host=integration.key, enabled=True, items=items)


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
    engine = _engine_for(artifact)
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
