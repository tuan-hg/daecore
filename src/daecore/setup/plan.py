"""Build host-by-host setup plans from the host inventory + templates + engines.

The planner is one generic walk over :data:`daecore.setup.hosts.HOST_INTEGRATIONS`:
each host's artifact rows name the template asset, target path, and merge
engine, so adding or changing a host integration is a data change in the
inventory, not a new planning function. A target setup recorded that no
current row declares any longer is planned for removal with the rules it was
recorded with (:mod:`daecore.setup.record`). Nothing in here writes to disk.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from daecore.exception_text import SINCE_REVIEW
from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.setup.merge._publish import publish_text, remove_file, render_diff
from daecore.setup.merge.json_patch import JsonPatchEngine
from daecore.setup.merge.markdown_section import MarkdownSectionEngine
from daecore.setup.merge.syntax import syntax_of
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
    HOST_KEYS,
    MANAGED_INTEGRATIONS,
    ArtifactSpec,
    HostIntegration,
    shares_file,
    validate_opencode_configuration,
)
from .record import RecordedTarget, read_record, retired_targets
from .render import RenderParams, render


@dataclass
class HostPlan:
    """All planned actions for a single host."""

    host: str
    enabled: bool
    items: list[PlanItem] = field(default_factory=list)
    skip_reason: str | None = None
    planning_error: str | None = None
    evaluated: bool = False
    """The planner read every target of this host, including its recorded
    ones, so a later skip of the host is a decision about what it found."""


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
    retires: RecordedTarget | None = None
    """The recorded target this item removes Daecore's content from."""
    replan: Callable[[str], tuple[MergePlan, str | None]] | None = None
    """Plans the same change again on newer text of a file other programs also write, with the digest of
    Daecore's entry in that text; ``None`` for a file Daecore owns outright, which must still hold the
    bytes the review read."""
    reviewed_entry: str | None = None
    """The digest of Daecore's entry in the bytes the review read; a write needs it unchanged."""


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
    syntax = syntax_of(artifact.kind)
    if syntax is not None and artifact.kind.endswith('-patch'):
        return JsonPatchEngine(syntax, yields=artifact.yields)
    if artifact.kind == 'toml-block':
        from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

        # A tool table under Daecore's own MCP server configures a tool only
        # while that tool is in production.
        return TomlBlockEngine(production_tools=frozenset(MCP_ENTRYPOINT_OPERATION_TYPES))
    if artifact.kind == 'whole-file-js':
        return WholeFileSentinelEngine('.js')
    if artifact.kind == 'skill-file':
        from daecore.setup.merge.skill_file import SkillFileEngine

        return SkillFileEngine()
    raise SetupError(f'unknown artifact kind {artifact.kind!r}')


def build_plan(
    *,
    enabled_hosts: dict[str, bool],
    render_params: RenderParams,
) -> list[HostPlan]:
    """Compute a per-host plan list ready for confirm + apply.

    `enabled_hosts` is the post-detection user choice (or `--host` flag);
    a host that is `enabled=False` still appears in the return list so
    the CLI can render "skipping host=grok (not enabled)" lines. A host
    only the record still names is planned when every current host is
    selected, as refresh, update and Doctor select them.
    """
    try:
        retired = retired_targets(read_record())
    except (SetupError, OSError, ValueError) as exc:
        # Without the record, what earlier versions wrote cannot be told
        # apart from nothing; no host plans against a guess.
        detail = f'planning error: {exc}'
        return [
            HostPlan(host=key, enabled=False, skip_reason=detail, planning_error=detail)
            if key == 'shared' or enabled_hosts.get(key, False)
            else HostPlan(host=key, enabled=False, skip_reason='not selected')
            for key in (*HOST_KEYS, 'shared')
        ]
    by_host: dict[str, list[RecordedTarget]] = {}
    for target in retired:
        by_host.setdefault(target.host, []).append(target)

    plans: list[HostPlan] = []
    for integration in MANAGED_INTEGRATIONS:
        if integration.key != 'shared' and not enabled_hosts.get(integration.key, False):
            plans.append(HostPlan(
                host=integration.key, enabled=False, skip_reason='not selected',
            ))
            continue
        # A single host's parser/permission error must not abort sibling
        # hosts — record the failure and continue.
        try:
            plans.append(_plan_host(integration, render_params, by_host.get(integration.key, ())))
        except (SetupError, OSError, ValueError) as exc:
            detail = f'planning error: {exc}'
            plans.append(HostPlan(
                host=integration.key,
                enabled=False,
                skip_reason=detail,
                planning_error=detail,
            ))
    if all(enabled_hosts.get(key, False) for key in HOST_KEYS):
        for host in sorted(set(by_host) - {*HOST_KEYS, 'shared'}):
            try:
                plans.append(HostPlan(host=host, enabled=True, items=_plan_retired(by_host[host]), evaluated=True))
            except (SetupError, OSError, ValueError) as exc:
                detail = f'planning error: {exc}'
                plans.append(HostPlan(host=host, enabled=False, skip_reason=detail, planning_error=detail))
    return plans


def _plan_host(
    integration: HostIntegration,
    params: RenderParams,
    retired: list[RecordedTarget] | tuple[()] = (),
) -> HostPlan:
    items = [
        _plan_artifact(integration, artifact, target, params)
        for artifact in integration.artifacts
        for target in integration.artifact_paths(artifact)
    ]
    # A skill file is a whole document: one that is not Daecore's refuses the
    # host it belongs to, never just its own write.
    if any(
        item.engine.name == 'skill-file' and item.merge_plan.action is MergeAction.ORPHAN_FILE_NO_MARKER
        for item in items
    ):
        raise SetupError('a setup skill target is not Daecore-owned; preserve it before retrying setup')
    items.extend(_plan_retired(retired))
    error = next((item.preimage_error for item in items if item.preimage_error), None)
    return HostPlan(host=integration.key, enabled=error is None, items=items,
                    planning_error=error, skip_reason=error, evaluated=True)


class _RetiredRemoval:
    """Applies the reviewed removal of Daecore's content from a recorded
    target no current row declares; `_plan_retired` plans it with
    uninstall's removal rules."""

    name = 'retired-removal'

    def __init__(self, *, skill_file: bool):
        self.skill_file = skill_file

    def plan(self, existing, template, version, *, template_hash) -> MergePlan:
        raise SetupError('a retired target is planned from its recorded removal, not from a template')

    def apply(self, path: Path, plan: MergePlan, *, preimage: str | None) -> None:
        if not plan.is_writable:
            return
        require_setup_write_authority()
        if self.skill_file:
            from daecore.setup.merge.skill_file import validate_skill_path

            validate_skill_path(path)
        if plan.payload is None:
            remove_file(path, preimage=preimage)  # Only Daecore's content lived here.
        else:
            publish_text(path, plan.payload, preimage=preimage)


def _plan_retired(targets) -> list[PlanItem]:
    """Keep shared targets in the plan even when the review found nothing left to remove."""
    from daecore.setup.uninstall import review_removal
    from daecore.setup.uninstall_types import UninstallItem

    items: list[PlanItem] = []
    for target in targets:
        removal = target.removal
        resolved, existing = review_removal(UninstallItem(
            target_path=target.target_path, kind=removal.kind, sentinels=list(removal.sentinels),
            json_paths=list(removal.json_paths), md_section=removal.md_section,
            rationale=target.rationale,
        ))
        shared = shares_file(removal.kind)
        if not shared and resolved.planned_status in ('noop', 'skip'):
            continue
        action = _retired_action(resolved)
        if action.is_writable:
            action.diff_preview = render_diff(existing.decode('utf-8'), action.payload or '')
        items.append(PlanItem(
            target_path=target.target_path,
            engine=_RetiredRemoval(skill_file='shared.skill.daecore-management@1' in removal.sentinels),
            template_text='',
            template_hash='',
            merge_plan=action,
            expected_exists=resolved.preimage_exists,
            expected_content_hash=resolved.preimage_hash,
            retires=target,
            replan=_retired_replan(resolved) if shared else None,
            reviewed_entry=resolved.reviewed_entry,
        ))
    return items


def _retired_action(resolved) -> MergePlan:
    if resolved.planned_status == 'noop':
        return MergePlan(action=MergeAction.NOOP, target_path=resolved.target_path,
                         rationale="Nothing of Daecore's is left in it.")
    if resolved.planned_status != 'removed':
        raise SetupError(f'cannot plan removing {resolved.rationale}: {resolved.planned_detail}')
    if resolved.unlink == (resolved.payload is not None):
        raise SetupError(f'removing {resolved.rationale} resolved to an ambiguous outcome')
    return MergePlan(
        action=MergeAction.STALE_REFRESH,
        target_path=resolved.target_path,
        payload=None if resolved.unlink else resolved.payload.decode('utf-8'),
        rationale=f'No longer installed: {resolved.rationale} ({resolved.planned_detail}).',
    )


def _retired_replan(reviewed) -> Callable[[str], tuple[MergePlan, str | None]]:
    from daecore.setup.uninstall import recheck_removal

    def replan(text: str) -> tuple[MergePlan, str | None]:
        resolved = recheck_removal(reviewed, text.encode('utf-8'))
        return _retired_action(resolved), resolved.reviewed_entry
    return replan


def _plan_artifact(
    integration: HostIntegration,
    artifact: ArtifactSpec,
    target: Path,
    params: RenderParams,
) -> PlanItem:
    configuration_error = None
    if integration.key == 'opencode' and artifact.kind == 'jsonc-patch':
        try:
            validate_opencode_configuration(target)
        except (SetupError, OSError, ValueError) as exc:
            # Retain parsed ownership so an unmanaged host's valid native
            # layout cannot block refresh/check of unrelated managed hosts.
            configuration_error = str(exc)
    if artifact.kind == 'skill-file':
        from daecore.setup.merge.skill_file import validate_skill_path

        validate_skill_path(target)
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
    with _named(target, disposable=artifact.yields):
        snapshot = _read_target_snapshot(target)
    shared = shares_file(artifact.removal.kind)
    if artifact.host_creates and not snapshot.exists:
        merge_plan = MergePlan(
            action=MergeAction.AWAITS_HOST_FILE,
            target_path=target,
            rationale=(
                f'{integration.title} has not created {target.name} yet, and creating it here '
                f'would replace the defaults {integration.title} writes; start {integration.title} '
                'once, then run daecore setup again.'
            ),
        )
    else:
        with _named(target, disposable=artifact.yields):
            merge_plan = engine.plan(snapshot.text, rendered, params.daecore_version, template_hash=template_hash)
    merge_plan.target_path = target
    reviewed = engine.entry_digest(snapshot.text, rendered) if shared else None
    return PlanItem(
        target_path=target,
        engine=engine,
        template_text=rendered,
        template_hash=template_hash,
        merge_plan=merge_plan,
        expected_exists=snapshot.exists,
        expected_content_hash=snapshot.content_hash,
        preimage_error=configuration_error,
        replan=_replan(engine, target, rendered, params.daecore_version, template_hash, reviewed) if shared else None,
        reviewed_entry=reviewed,
    )


@contextmanager
def _named(target: Path, *, disposable: bool):
    """Name the file in a refusal, and say what to do with one that only Daecore's entry needs."""
    try:
        yield
    except (SetupError, ValueError) as exc:
        raise SetupError(f"{target}{' must be repaired or deleted' if disposable else ''}: {exc}") from exc


def _replan(engine: MergeEngine, target: Path, rendered: str, version: str,
            template_hash: str, reviewed: str | None) -> Callable[[str], tuple[MergePlan, str | None]]:
    def replan(text: str) -> tuple[MergePlan, str | None]:
        entry = engine.entry_digest(text, rendered)
        try:
            plan = engine.plan(text, rendered, version, template_hash=template_hash)
        except SetupError as exc:
            # An edit inside the entry can also make the file invalid. Keep both causes visible.
            if entry != reviewed:
                raise SetupError(f"{SINCE_REVIEW['entry']}: {exc}") from exc
            raise
        plan.target_path = target
        return plan, entry
    return replan
