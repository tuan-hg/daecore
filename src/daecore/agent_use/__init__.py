"""Versioned agent-facing policy and the Continuity Constitution.

Two semantic owners live here: the Continuity Constitution
(`constitution.py`) that host instruction surfaces install, and the agent-use
policy (`policy.py`) that the MCP server instructions render. They are
deliberately distinct — the constitution explains the durable relationship;
the policy explains cross-tool workflow.
"""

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
    POLICY_VERSION,
    render_agent_use_policy,
)

__all__ = [
    "AGENT_USE_POLICY",
    "CONSTITUTION",
    "CONSTITUTION_VERSION",
    "ContinuityConstitution",
    "POLICY_VERSION",
    "constitution_digest",
    "constitution_identity",
    "render_agent_use_policy",
    "render_constitution",
]
