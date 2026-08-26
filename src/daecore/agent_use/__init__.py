"""Agent-facing capability guidance, policy, and Continuity Constitution.

Two semantic owners live here: the Continuity Constitution
(`constitution.py`) that host instruction surfaces install, and the agent-use
policy (`policy.py`) that the MCP server instructions render. They are
deliberately distinct — the constitution explains the durable relationship;
the policy explains cross-tool workflow; the capability catalog is compiled
from feature-owned declarations.
"""

from daecore.agent_use.capabilities import (
    AdoptionSnapshot,
    build_adoption_snapshot,
    render_compact_capability_summary,
)
from daecore.agent_use.constitution import (
    CONSTITUTION,
    CONSTITUTION_VERSION,
    ContinuityConstitution,
    constitution_digest,
    constitution_identity,
    render_constitution,
)
from daecore.agent_use.policy import (
    AGENT_USE_POLICY,
    POLICY_ID,
    POLICY_SCHEMA_VERSION,
    policy_digest,
    policy_identity,
    render_agent_use_policy,
)

__all__ = [
    "AGENT_USE_POLICY",
    "AdoptionSnapshot",
    "CONSTITUTION",
    "CONSTITUTION_VERSION",
    "ContinuityConstitution",
    "POLICY_ID",
    "POLICY_SCHEMA_VERSION",
    "build_adoption_snapshot",
    "constitution_digest",
    "constitution_identity",
    "policy_digest",
    "policy_identity",
    "render_agent_use_policy",
    "render_compact_capability_summary",
    "render_constitution",
]
