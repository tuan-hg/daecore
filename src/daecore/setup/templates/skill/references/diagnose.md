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
  current service and readiness state. Health's default report includes readiness,
  content counts, pending search updates, model routes and notices; add
  `include: ["telemetry"]` when operator figures such as latency, faults or
  capacity matter. Unknown counts are null.
  A recall `relevance` of `unconfirmed_no_reranker` means the operator turned
  reranking off; it is not a fault.
  If an operation is still progressing,
  `daecore status --watch` provides a read-only view. Healthy service does
  not prove that particular evidence exists or is searchable.
- **Health, installation or updates report a problem:** run `daecore doctor`.
  It always runs the full checks, waits for conflicting work, and leaves
  memory reads available. Ctrl-C cancels Doctor, not the work it is waiting
  for. `--verbose` expands the evidence without changing the checks.
- **Workspace or imported content is missing:** inspect `daecore sources`.
  For one workspace file, use `daecore sources -w WORKSPACE --path PATH`.
  Check file decisions, freshness and import consent. Ordinary exclusions
  are not failures; unavailable evidence is not an empty or healthy source.
- **A read misses expected evidence:** read its notices and suggested next
  action. Documents follow the request's workspace; saved and imported
  memories are installation-global. An unresolved or wrong workspace can
  hide documents, so select the intended registered workspace rather than
  broadening to all. A home with no registered workspace is a normal memory-only
  setup. A saved memory can be committed while search publication is pending.
  Use `inspect` for a known id, `browse` first for exact text or chronology,
  and `fetch_stats` for counts. Recall's suggested browse listing cannot apply
  the question's meaning; an empty result means no such record exists, not that
  the question has no answer. Continue any returned cursor before treating a
  listing as exhausted. Check pending publication and source state before
  repair; an empty result alone does not justify saving again, reinstalling or
  rebuilding.

For a failed Daecore tool result, read its `outcome` and `error` object:
`refused` means the request must change; `error` means Daecore failed. Follow
`retryable`, `action` and `action_by` (agent or operator). An error that ends a call
before a tool answers it, such as during an update, has the same fields in its
`data`. An overlong recall question must be shortened or split. An error with
`unconfirmed` means that the change may already be saved. If `retryable` is true,
an identical retry within an hour can replay the earlier commit without writing
again; keep its arguments, workspace and host runtime unchanged. A changed replay
reports the current state. Do not change the wording merely to force a new save.

Follow the specific finding's action within the user's authorized scope.
Do not loop on a failing repair or restart services without a reason. If
the same failure remains, preserve its details and report what prevents
verification. Avoid exposing memory bodies, queries or credentials in a
diagnostic report.

After repair, rerun the failed check and verify the affected user path.
For a connection problem, that means the actual host initializes MCP and
calls `health`; a local CLI success alone is insufficient. Report the
observed result and any unavailable checks separately.
