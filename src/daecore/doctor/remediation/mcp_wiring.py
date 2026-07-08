"""MCP .mcp.json path and template-hash remediations."""

from __future__ import annotations

from daecore.doctor.remediation._common import (
    RemediationContext,
    RemediationOutcome,
)


def _remediate_mcp_json_paths(ctx: RemediationContext) -> RemediationOutcome:
    """Stale .mcp.json paths — surface setup refresh pointer to operator.

    Running ``daecore setup --refresh-templates`` writes outside doctor's domain
    (project root, host configs, hooks). Doctor surfaces the instruction;
    the operator invokes it.
    """
    return RemediationOutcome(
        status='prompt-required',
        detail=(
            '.mcp.json references missing files. Run `daecore setup --refresh-templates` '
            'to refresh the template against the current daecore install. '
            'If the issue persists after refresh, run `daecore setup --check` '
            'to see what daecore expects vs. what is on disk.'
        ),
    )


def _remediate_mcp_json_template_hash(ctx: RemediationContext) -> RemediationOutcome:
    """Template hash drift — suggest ``daecore setup --refresh-templates``."""
    return RemediationOutcome(
        status='prompt-required',
        detail=(
            '.mcp.json template hash drift detected. Run `daecore setup '
            '--refresh-templates` to refresh against the current template, or '
            '`daecore setup --refresh-templates --force` to overwrite hand-edits.'
        ),
    )
