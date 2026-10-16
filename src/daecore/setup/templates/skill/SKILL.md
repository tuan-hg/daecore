---
name: daecore-management
description: Install, connect, maintain or diagnose Daecore when the user asks for help with their agent's memory system.
metadata:
  _daecore_owned: shared.skill.daecore-management@1
---

# Manage Daecore

Check whether Daecore's MCP tools are already connected. If they are, use
`health` to inspect readiness before changing configuration. This skill
covers installation, connections and maintenance; the Daecore continuity
instructions and tool descriptions cover ordinary memory use.

If the CLI is absent, install it in an isolated environment with Python 3.12
to 3.14: `pipx install daecore`. Then run `daecore setup`. Review the exact
agent connections and native-memory sources with the user before approval.
Installation is user-wide and does not add the current directory.

The wizard needs an interactive terminal. When yours cannot accept input,
hand it to the user's terminal. An unattended run requires explicit host
selection (`--host NAME`, `--host detected` or `--plan FILE`) and `--yes` for
already-approved changes. Native-memory selection is separate:
`--confirm-detected` means every newly detected source and requires that
scope to be explicitly authorized; `--yes` alone grants no new source consent.

Read only the reference needed for the user's task:

- [Connect an agent](references/connect-any-host.md): automatic setup helpers
  or a user-level MCP connection for another host.
- [Maintain Daecore](references/maintain.md): repeat installation, updates,
  workspace files and source freshness.
- [Diagnose a problem](references/diagnose.md): incomplete installation,
  connection failures and Doctor findings.

Keep changes within the user's request. Review exact connections and memory
sources before approval; `--yes` does not select either on the user's behalf.

After configuration, start a new host session if requested. Confirm MCP
initialization and `health`, then make a relevant read when the user's task
calls for prior evidence. A written configuration alone does not prove the
host has loaded it. Report unavailable or partial results honestly.

Do not claim readiness from a command's exit code without its verification
result. A partial result remains partial until the missing proof succeeds.
