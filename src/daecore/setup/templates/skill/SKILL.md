---
name: daecore-management
description: Install, connect, update or diagnose Daecore when the user needs help managing their agent's memory system, including missing results. Ordinary memory use follows the continuity instructions and tools.
metadata:
  _daecore_owned: shared.skill.daecore-management@1
---

# Manage Daecore

Check whether Daecore's MCP tools are already connected. If they are, use
`health` to inspect readiness before changing configuration. This skill
covers installation, connections and maintenance; the Daecore continuity
instructions and tool descriptions cover ordinary memory use.

Read only the reference needed for the user's task:

- [Connect an agent](references/connect-any-host.md): built-in setup helpers
  or a manual connection for another client, including custom-client-only setup.
- [Maintain Daecore](references/maintain.md): updates, personal customizations,
  workspace files and source freshness.
- [Diagnose a problem](references/diagnose.md): installation, connections,
  Doctor findings or missing evidence despite a healthy service.

If the CLI is absent, check that pipx is available and choose an interpreter
supported by the intended release's `Requires-Python` metadata. Install with
`pipx install daecore --python "PYTHON"`, replacing `PYTHON` with that
interpreter's resolved path; pipx's default may be incompatible. Then run
`daecore setup` with the intended scope. Installation is user-wide and does
not register the current directory.

The wizard needs an interactive terminal. When yours cannot accept input,
hand it to the user's terminal. An unattended run requires explicit host
selection (`--host NAME`, `--host detected` or `--plan FILE`) and `--yes` for
already-approved changes. `detected` selects every detected built-in host.
Native-memory selection is separate:
`--confirm-detected` means every newly detected source and requires that
scope to be explicitly authorized; `--yes` alone grants no new source consent.

Keep changes within the user's request. Resolve unspecified connections and
memory sources before applying them; preserve authorization already given.

After configuration, start a new host session if requested. Confirm MCP
initialization and `health`, then make a relevant read when the user's task
calls for prior evidence. A written configuration alone does not prove the
host has loaded it. Report unavailable or partial results honestly.

Read the command's verification result, not just its exit code. Report
partial readiness and missing host verification separately.
