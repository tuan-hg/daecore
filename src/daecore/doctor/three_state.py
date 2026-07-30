"""Three-state doctor render layer.

Post-Archon doctor surface. Takes an existing :class:`DoctorFinding`
list (already populated by the encrypted-storage check functions)
and partitions it into the three-state view:

 - **INTERNAL — Archon handling**: in-flight repairs (REPAIR_STARTED,
 schema_drift_detected, orphan_lock_cleanup, daemon_revived_after_crash,
 forget_pending, archon_blocked_repair).
 - **ESCALATION — upstream patch required**: Archon-detected failures
 that exhaust the catalog (per autonomy-boundary handoff).
 - **ESCALATION — operator hardware action**: hardware-level issues
 (fs_virtualization_detected, disk_full_after_archival, keychain_unreachable,
 tpm_unavailable_after_opt_in, launcher_script_missing).

Healthy-system-silent invariant: when all three sections are empty,
the surface emits a single ``HEALTHY: N checks passed silently`` line —
no operator-actionable signal means no operator-visible noise.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from daecore.doctor.signals import DoctorFinding

HANDOFF_TEMPLATES_FILENAME = 'handoff_templates.yaml'
"""Operator-editable template file for ESCALATION hand-off prompts.

Operators can edit this to match their preferred AI agent's prompt
style; edits survive ``daecore update`` because the file lives under
``~/.daecore/`` (not the package).
"""


# Signal-name partitioning. The sets below are stored in canonical
# kebab-case form to match the strings that ``doctor/checks.py``
# emits via ``DoctorFinding(name=...)``. The lookup in
# :func:`partition_findings` folds underscore-form inputs through
# :func:`_canonical_signal_name` so a legacy ``bi_temporal_skew_detected``
# emission still resolves to the right bucket without a parallel set.
_INTERNAL_HANDLING_SIGNALS: frozenset[str] = frozenset({
    'layer-repair-in-progress',
    'schema-drift-detected',
    'orphan-lock-cleanup',
    'daemon-revived-after-crash',
    'forget-pending',
    'archon-blocked-repair',
    'bi-temporal-skew-detected',
    'workspace-registry',
    'maintenance-fence',
    # reconciler-readback emits ACTIVATION (status-routed first) on a loud
    # BREACH_SIGNAL/REPAIR_BLOCKED_EXTERNAL state; its only non-loud emission is
    # an advisory WARN (DRIFT_DETECTED or a malformed snapshot). Routing that
    # WARN here keeps it out of the three-state exit gate (internal_handling is
    # excluded), so transient drift never fails install or a standalone doctor
    # run — matching the JSON/flat paths and the check's documented contract.
    'reconciler-readback',
})

_OPERATOR_HARDWARE_SIGNALS: frozenset[str] = frozenset({
    'fs-virtualization',
    'fs-virtualization-detected',
    'disk-full-after-archival',
    'keychain-unreachable',
    'keychain-unreachable-at-startup',
    'tpm-unavailable-after-opt-in',
    'launcher-script-missing',
    'machine-derived-tier-refused',
    'project-key-decrypt-fail',
})

_BREACH_SIGNALS: frozenset[str] = frozenset({
    'breach-chain-break',
    'breach-mtime-drift',
    'page-checksum-mismatch',
    'archon-bus-overflow',
})


def _canonical_signal_name(name: str) -> str:
    """Fold a signal name to the canonical kebab-case routing key.

    Production checks emit kebab-case (``page-checksum-mismatch``,
    ``fs-virtualization``); a small number of legacy registry entries
    and design-doc references use snake_case (``bi_temporal_skew_detected``).
    Routing must be insensitive to that drift — a single signal cannot
    land in the wrong bucket because a future emission swapped one
    delimiter for the other.
    """
    return name.replace('_', '-')


@dataclass(frozen=True, slots=True)
class ThreeStateView:
    """Partitioned + rendered view of the current findings set."""

    # ACTIVATION findings (a feature applicable-but-INACTIVE/DEGRADED) are
    # routed here by STATUS, not by name — the same check (e.g. 'classifier')
    # emits OK when active and ACTIVATION when applicable-but-off, so the name
    # cannot be pinned to a bucket. Rendered loud, at the TOP, ahead of every
    # other band.
    activation: tuple[DoctorFinding, ...] = field(default_factory=tuple)
    internal_handling: tuple[DoctorFinding, ...] = field(default_factory=tuple)
    upstream_patch_required: tuple[DoctorFinding, ...] = field(default_factory=tuple)
    operator_hardware_action: tuple[DoctorFinding, ...] = field(default_factory=tuple)
    breach_signals: tuple[DoctorFinding, ...] = field(default_factory=tuple)
    healthy_count: int = 0

    @property
    def is_silent(self) -> bool:
        return (
            not self.activation
            and not self.internal_handling
            and not self.upstream_patch_required
            and not self.operator_hardware_action
            and not self.breach_signals
        )

    @property
    def total_problems(self) -> int:
        return (
            len(self.activation)
            + len(self.internal_handling)
            + len(self.upstream_patch_required)
            + len(self.operator_hardware_action)
            + len(self.breach_signals)
        )


def partition_findings(
    findings: Iterable[DoctorFinding],
) -> ThreeStateView:
    """Partition findings into the three-state view.

    Routing rules:
    - status == 'OK' → counted in healthy_count
    - name in breach signals → breach_signals
    - name in operator hardware signals → operator_hardware_action
    - name in internal handling signals OR status in ('INFO', 'WARN') → internal_handling
    - everything else (unclassified FAIL) → upstream_patch_required

    The FAIL catch-all goes to "upstream patch required" because the
    autonomy-boundary handoff says: catalog-mapped failures
    are autonomously handled (so by the time they reach this surface
    they've already either succeeded internally or escalated). Failures
    that surface here without a catalog mapping default to upstream-
    patch escalation. WARN is advisory BY CONTRACT everywhere doctor
    emits it (drift, restamp advisories) and the flat and --json render
    paths already exit 0 on it — an unclassified WARN routing into the
    exit-1 upstream bucket made the three render paths disagree about
    the same finding, and put a `refresh --all` advisory under a
    "pull the next update" action that could never clear it.
    """
    activation: list[DoctorFinding] = []
    internal: list[DoctorFinding] = []
    upstream: list[DoctorFinding] = []
    operator: list[DoctorFinding] = []
    breach: list[DoctorFinding] = []
    healthy = 0
    for f in findings:
        if f.status == 'OK':
            healthy += 1
            continue
        if f.status == 'SKIP':
            continue
        # Status-routed band: an applicable-but-inactive feature lands here
        # regardless of its check name, so the loud top band catches every
        # silently-disabled surface. Routed before the name-keyed sets so an
        # ACTIVATION emission never falls through to the upstream catch-all.
        if f.status == 'ACTIVATION':
            activation.append(f)
            continue
        key = _canonical_signal_name(f.name)
        if key in _BREACH_SIGNALS:
            breach.append(f)
            continue
        if key in _OPERATOR_HARDWARE_SIGNALS:
            operator.append(f)
            continue
        if key in _INTERNAL_HANDLING_SIGNALS:
            internal.append(f)
            continue
        if f.status in ('INFO', 'WARN'):
            internal.append(f)
            continue
        upstream.append(f)
    return ThreeStateView(
        activation=tuple(activation),
        internal_handling=tuple(internal),
        upstream_patch_required=tuple(upstream),
        operator_hardware_action=tuple(operator),
        breach_signals=tuple(breach),
        healthy_count=healthy,
    )


def render_three_state(
    view: ThreeStateView,
    *,
    templates: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Render the view in the operator-facing markdown format.

    Honors the healthy-silent invariant: when ``view.is_silent`` is True,
    returns just the ``HEALTHY: N checks passed silently`` line.
    """
    if view.is_silent:
        return f'HEALTHY: {view.healthy_count} checks passed silently.'
    lines: list[str] = []
    # ACTIVATION renders FIRST and loud: a feature applicable to this
    # workspace is inactive or degraded. The message already carries the
    # one-line next-action (each ACTIVATION emitter ends with the remedial
    # command), so no separate Action footer is synthesized here.
    if view.activation:
        lines.append('')
        lines.append(
            f'ACTIVATION ({len(view.activation)}) — applicable feature inactive/degraded:'
        )
        for f in view.activation:
            lines.append(f' ! {f.name:30s} {f.message}')
    if view.breach_signals:
        lines.append('')
        lines.append(f'BREACH SIGNAL ({len(view.breach_signals)}) — immediate operator action:')
        for f in view.breach_signals:
            lines.append(f' ✗ {f.name:30s} {f.message}')
        lines.append(' Action: run `daecore archon acknowledge --acknowledge-breach --reason "."`')
    if view.internal_handling:
        lines.append('')
        lines.append(f'INTERNAL — Archon handling ({len(view.internal_handling)}):')
        for f in view.internal_handling:
            lines.append(f' ⟳ {f.name:30s} {f.message}')
    if view.upstream_patch_required:
        lines.append('')
        lines.append(f'ESCALATION — upstream patch required ({len(view.upstream_patch_required)}):')
        for f in view.upstream_patch_required:
            lines.append(f' ⌛ {f.name:30s} {f.message}')
        lines.append(' Action: pull the next Daecore update when available')
    if view.operator_hardware_action:
        lines.append('')
        lines.append(f'ESCALATION — operator hardware action ({len(view.operator_hardware_action)}):')
        for f in view.operator_hardware_action:
            lines.append(f' ✗ {f.name:30s} {f.message}')
            handoff = _render_handoff(f, templates=templates)
            if handoff:
                lines.append(' Hand-off prompt for AI agent:')
                for hl in handoff.splitlines():
                    lines.append(f' {hl}')
    lines.append('')
    lines.append(f'HEALTHY: {view.healthy_count} checks passed silently.')
    return '\n'.join(lines).strip('\n')


def _render_handoff(
    finding: DoctorFinding,
    *,
    templates: dict[str, dict[str, Any]] | None,
) -> str:
    if templates is None:
        return ''
    # YAML keys may use either kebab- or snake-case; tolerate both forms
    # so an operator-customized template file matches regardless of the
    # exact emission style of the signal name.
    canonical = _canonical_signal_name(finding.name)
    entry = (
        templates.get(finding.name)
        or templates.get(canonical)
        or templates.get(canonical.replace('-', '_'))
    )
    if not entry:
        return (
            f'{finding.name} detected; check Daecore documentation '
            f'(template missing under handoff_templates.yaml).'
        )
    template = entry.get('template') or ''
    fields_required = entry.get('fields_required') or []
    # Best-effort: pull required fields from finding.payload when present.
    fields: dict[str, Any] = {}
    payload = getattr(finding, 'payload', None) or {}
    if isinstance(payload, dict):
        fields.update({k: v for k, v in payload.items() if k in fields_required})
    # Fill missing fields with a placeholder so the template stays renderable.
    for f in fields_required:
        fields.setdefault(f, f'<{f}>')
    try:
        return template.format(**fields)
    except (KeyError, IndexError):
        return template


def load_templates(path: Path | str) -> dict[str, dict[str, Any]]:
    """Load operator-editable templates from a YAML file."""
    raw = Path(path).read_text(encoding='utf-8')
    parsed = yaml.safe_load(raw) or {}
    if not isinstance(parsed, dict):
        return {}
    return parsed


__all__ = [
    'HANDOFF_TEMPLATES_FILENAME',
    'ThreeStateView',
    'load_templates',
    'partition_findings',
    'render_three_state',
]
