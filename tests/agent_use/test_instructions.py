"""The size-bounded MCP instruction block a connected host shows the model."""
from __future__ import annotations

import json


def test_server_instructions_carry_identity_procedure_and_capability_map() -> None:
    """The instruction block is what a size-cutting host actually shows the
    model, so it carries the procedure verbatim and leaves the full
    constitution to the on-demand resource instead of trailing it past the cut."""
    from daecore.agent_use.capabilities import (
        build_adoption_snapshot,
        render_compact_capability_summary,
    )
    from daecore.agent_use.constitution import (
        PROCEDURE_SENTENCES,
        constitution_identity,
        render_procedure_summary,
    )
    from daecore.server.application import (
        MCP_INSTRUCTIONS_MAX_BYTES,
        AgentFeatures,
        create_application,
    )
    mcp = create_application(AgentFeatures(classifier_installed=True))

    snapshot = build_adoption_snapshot()
    instructions = mcp.instructions
    assert constitution_identity() in instructions
    assert render_procedure_summary() in instructions
    for sentence in PROCEDURE_SENTENCES:
        assert sentence in instructions
    assert render_compact_capability_summary(snapshot) in instructions
    assert "Daecore keeps memory and continuity" in instructions
    assert "hosts and models are temporary" in instructions
    # Priority order inside the window a cutting host leaves: identity, then
    # the procedure, then the capability map.
    assert instructions.index(constitution_identity()) < instructions.index(
        render_procedure_summary()
    ) < instructions.index("DAECORE CAPABILITY MAP")
    assert len(instructions.encode("utf-8")) <= MCP_INSTRUCTIONS_MAX_BYTES


def test_instruction_budget_leaves_room_for_the_full_summary_budget() -> None:
    """The two budgets are one contract: the fixed prefix plus the largest
    summary the renderer accepts must still fit the block."""
    from daecore.agent_use.capabilities import MAX_COMPACT_SUMMARY_BYTES
    from daecore.server.application import (
        MCP_INSTRUCTIONS_MAX_BYTES,
        AgentFeatures,
        create_application,
    )
    mcp = create_application(AgentFeatures(classifier_installed=True))

    prefix = mcp.instructions.split("DAECORE CAPABILITY MAP")[0]
    assert (
        len(prefix.encode("utf-8")) + MAX_COMPACT_SUMMARY_BYTES
        <= MCP_INSTRUCTIONS_MAX_BYTES
    )


def test_oversized_summary_degrades_to_the_resource_pointer() -> None:
    """A map that outgrows the window is replaced by a pointer, never shipped
    for the host to cut silently."""
    import subprocess
    import sys

    from daecore.agent_use.constitution import (
        constitution_identity,
        render_procedure_summary,
    )
    from daecore.server.application import MCP_INSTRUCTIONS_MAX_BYTES

    child = subprocess.run([sys.executable, '-c', '''
import json
from daecore.agent_use import capabilities
capabilities.render_compact_capability_summary = lambda snapshot: 'x' * 1500
from daecore.server.application import AgentFeatures, create_application
mcp = create_application(AgentFeatures(classifier_installed=True))
print(json.dumps(mcp.instructions))
'''], capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr
    instructions = json.loads(child.stdout)
    assert len(instructions.encode("utf-8")) <= MCP_INSTRUCTIONS_MAX_BYTES
    assert "exceeds the instruction budget" in instructions
    assert "daecore://capabilities" in instructions
    assert constitution_identity() in instructions
    assert render_procedure_summary() in instructions
