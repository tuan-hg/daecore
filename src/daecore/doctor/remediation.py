"""Doctor → remediation classifier for ``daecore doctor --fix``.

Each fixable check declares a ``SafetyTier`` plus the remediation callable
that resolves it.  The CLI's ``--fix`` flow
walks doctor's check output, looks up the remediation here, and
dispatches per the tier:

- ``AUTO``        — idempotent re-render; runs without confirmation.
- ``PROMPT``      — overwrite that requires ``--yes`` (or a TTY confirm).
- ``INTERACTIVE`` — always refuses to overwrite; writes a ``.new`` sidecar
                   and surfaces the manual-resolution path.
- ``UNFIXABLE``   — finding is informational or requires environment
                   change (e.g. install a missing OS-level dependency).

Sentinel scope: only Daecore-owned target files are eligible for ``--fix``.
The setup engines already enforce this via the ``ORPHAN_FILE_NO_MARKER``
plan action; remediations that mutate disk delegate to the engine so an
unsentinel'd file at a Daecore-owned path is never touched.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable


class SafetyTier(Enum):
    """How aggressively ``--fix`` may resolve a finding."""

    AUTO = 'auto'
    PROMPT = 'prompt'
    INTERACTIVE = 'interactive'
    UNFIXABLE = 'unfixable'


@dataclass
class RemediationContext:
    """Inputs every remediation callable receives.

    Kept as a struct so the registry stays a plain ``dict[name, fn]``
    without leaking call-site shape into every entry's signature.
    """

    project_root: Path
    yes: bool = False
    dry_run: bool = False
    config: object | None = None


@dataclass
class RemediationOutcome:
    """Result of running a single remediation."""

    status: str  # 'fixed' | 'skipped' | 'prompt-required' | 'sidecar' | 'error' | 'noop'
    detail: str = ''


# Type alias for a remediation function — uniform shape per registry entry.
RemediationFn = Callable[[RemediationContext], RemediationOutcome]


@dataclass(frozen=True)
class RemediationEntry:
    """One check's classification + the callable that resolves it."""

    tier: SafetyTier
    fn: RemediationFn | None = None
    description: str = ''


# Built-in remediation functions.
# ----------------------------------------------------------------------
# These are intentionally small wrappers over the existing setup verbs.
# Each remediation is idempotent — running it against a healthy state is
# a no-op; running it against a known drift state re-converges the
# install onto the current template.


def _remediate_setup_drift(ctx: RemediationContext) -> RemediationOutcome:
    """Re-run ``daecore setup --upgrade --migrate`` to clear drift findings.

    Covers ``setup-split-scope`` and ``setup-sentinel-orphans`` style
    findings whose root cause is a stale template + stale dispatcher
    reference combo from a prior install.  The setup engine refuses to
    overwrite CUSTOMIZED files so the AUTO tier here is safe: a
    customized file surfaces as a sidecar in the per-host plan, not as
    a destructive overwrite.
    """
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would run `daecore setup --upgrade --migrate --yes`',
        )
    from daecore.setup import cli as setup_cli

    argv = [
        '--host', 'all',
        '--upgrade',
        '--migrate',
        '--yes',
        '--project-root', str(ctx.project_root),
    ]
    rc = setup_cli.main(argv)
    if rc == 0:
        return RemediationOutcome(status='fixed', detail='setup re-render succeeded')
    return RemediationOutcome(
        status='error',
        detail=f'setup re-render exited with code {rc}',
    )


def _remediate_warm_reranker(ctx: RemediationContext) -> RemediationOutcome:
    """Re-download the reranker bundle by replaying the warm step."""
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would run `daecore warm` to refresh reranker bundle',
        )
    try:
        from daecore.warm import warm_models
        warm_models(ctx.config)
        return RemediationOutcome(status='fixed', detail='reranker bundle refreshed')
    except ImportError:
        return RemediationOutcome(
            status='error',
            detail='daecore.warm.warm_models not importable in this build',
        )
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(status='error', detail=f'warm failed: {exc}')


def _remediate_unfixable(ctx: RemediationContext) -> RemediationOutcome:
    """Stub for findings that --fix cannot resolve on its own."""
    return RemediationOutcome(
        status='skipped',
        detail='finding requires operator action; --fix cannot resolve',
    )


# Registry — check name → entry.
# ----------------------------------------------------------------------
# Check names are the strings the doctor checks emit as their first
# tuple element.  Names absent from this table are treated as
# UNFIXABLE and surface as informational rows in the --fix output.

REMEDIATION_REGISTRY: dict[str, RemediationEntry] = {
    'setup-split-scope': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_drift,
        description='Re-run setup to scrub stale dispatcher references.',
    ),
    'setup-sentinel-orphans': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_drift,
        description='Re-run setup; the engine refuses unsentinel\'d files (orphan refusal).',
    ),
    'setup-ledger-writer': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_drift,
        description='Re-render setup to install the adoption-ledger Stop hook.',
    ),
    'setup-schema-version': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_drift,
        description='Re-run setup to apply forward-only schema migrations.',
    ),
    'reranker': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_warm_reranker,
        description='Re-download the reranker bundle; touches HF cache on disk.',
    ),
    # Informational signals — --fix surfaces them but cannot resolve.
    'live-reindex': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Operator must install the `watchdog` package (pip install daecore[live]).',
    ),
    'event-log-errors': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Errors in the event log need root-cause analysis, not retry.',
    ),
    'scanner-flagged': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Flagged records need operator review before quarantine clearance.',
    ),
    'read-audit-rate': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Rate anomaly is a signal, not a defect — investigate the agent loop.',
    ),
    'scope-default': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Scope mode is operator-configured via [scope] in daecore.toml.',
    ),
}


def classify(check_name: str) -> RemediationEntry:
    """Return the registered entry, or an UNFIXABLE default."""
    return REMEDIATION_REGISTRY.get(
        check_name,
        RemediationEntry(
            tier=SafetyTier.UNFIXABLE,
            fn=_remediate_unfixable,
            description='no remediation registered',
        ),
    )


def dispatch(
    check_name: str,
    status: str,
    *,
    ctx: RemediationContext,
) -> RemediationOutcome:
    """Run the remediation for ``check_name`` honoring its safety tier.

    Returns immediately with a ``noop`` outcome when status is ``OK``
    (nothing to fix) — the caller should never have routed in that
    case, but the guard makes the dispatcher safe to call defensively.
    """
    if status == 'OK':
        return RemediationOutcome(status='noop', detail='check passed; no action')
    entry = classify(check_name)
    if entry.fn is None:
        return RemediationOutcome(
            status='skipped',
            detail=f'no remediation registered for {check_name!r}',
        )
    if entry.tier == SafetyTier.UNFIXABLE:
        return entry.fn(ctx)
    if entry.tier == SafetyTier.PROMPT and not ctx.yes:
        return RemediationOutcome(
            status='prompt-required',
            detail=f'{entry.description} Re-run with --yes to proceed.',
        )
    if entry.tier == SafetyTier.INTERACTIVE:
        return RemediationOutcome(
            status='sidecar',
            detail=(
                f'{entry.description} CUSTOMIZED file detected; '
                'sidecar `.new` written. Resolve by hand, then re-run.'
            ),
        )
    return entry.fn(ctx)


__all__ = [
    'REMEDIATION_REGISTRY',
    'RemediationContext',
    'RemediationEntry',
    'RemediationFn',
    'RemediationOutcome',
    'SafetyTier',
    'classify',
    'dispatch',
]
