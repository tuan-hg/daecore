---
metadata:
  _daecore_owned: shared.skill.daecore-management@1
---

# Diagnose Daecore

Establish which boundary failed before changing anything:

- **Agent cannot see Daecore:** inspect its user-level MCP entry against
  [the connection reference](connect-any-host.md). Confirm the host reloaded
  that configuration. A configured file does not prove a live connection.
- **Daecore is reachable:** read MCP `health` and `daecore status` for the
  current service and readiness state. If an operation is still progressing,
  `daecore status --watch` provides a read-only view.
- **Health, installation or updates report a problem:** run `daecore doctor`.
  It always runs the full checks, waits for conflicting work, and leaves
  memory reads available. Ctrl-C cancels Doctor, not the work it is waiting
  for. `--verbose` expands the evidence without changing the checks.
- **Workspace or imported content is missing:** inspect `daecore sources`.
  For one workspace file, use `daecore sources -w WORKSPACE --path PATH`.
  Ordinary file exclusions are not failures; unavailable evidence is not an
  empty or healthy source.

Follow the specific finding's action within the user's authorized scope.
Do not loop on a failing repair or restart services without a reason. If
the same failure remains, preserve its details and report what prevents
verification. Avoid exposing memory bodies, queries or credentials in a
diagnostic report.

After repair, rerun the failed check and verify the affected user path.
For a connection problem, that means the actual host initializes MCP and
calls `health`; a local CLI success alone is insufficient. Report the
observed result and any unavailable checks separately.
