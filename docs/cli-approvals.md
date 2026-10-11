# CLI approvals and unattended operation

Daecore resolves and validates a command's action plan before asking for
approval. Approval does not change that plan:

```text
resolve action plan -> validate and preflight -> obtain approval -> apply the unchanged plan
```

`--yes` is only the unattended spelling of an affirmative answer to a binary
prompt. It does not skip applicability checks, safety gates, preflight,
dry-run behavior, or error handling. It also does not choose among materially
different hosts, files, or import sources.

## Command contracts

| Surface | Interactive choices | Plan resolved before approval | Unattended contract |
|---|---|---|---|
| `daecore install` | Native-memory sources use a multi-select; host defaults are resolved interactively; the complete install intent then uses yes/no. | Filesystem safety, exact step/skip set, explicit setup hosts, native-memory selection, workspace intake (`absorb`) intent, automatic drift-repair targets, template policy, and live readiness postconditions. | Supply exact repeated `--host` values, `--plan`, or explicit `--host detected`. `--yes` approves only the binary install intent and never selects hosts or newly detected native-memory sources. Add `--confirm-detected` only when every newly detected source should be selected. Previously consented sources remain selected. |
| `daecore setup` | With no selector, a host checklist is shown. After host selection, the rendered plan uses yes/no. | Explicit or selected hosts, exact merge actions, and stable-relay publication. | Supply exact repeated `--host` values, `--plan`, or `--host detected`; `--yes` by itself refuses instead of guessing hosts. The `all` sentinel is rejected. `--yes` approves the resulting plan. `--check` and `--refresh-templates` resolve their own targets and need no selector. |
| `daecore setup --refresh-templates` | Each customized replacement offers yes/no/all/quit. | Exact stale/customized targets and their merge actions. Per-file declines become no-ops before apply. | `--yes` is equivalent to interactive **all**: every displayed replacement in the resolved plan is applied. It does not switch to sidecar behavior. `daecore setup --check` is the sole write-free setup path and needs no approval. |
| `daecore absorb` | Yes/no after the workspace summary. | Workspace identity, convention discovery, resolved source files, leftover-file refusal, the exact registry entry and authority stanza, and the shared-index target. | `--yes` approves that same registration-and-index plan. It does not approve a changed or widened plan. Leftover `daecore.toml` / `.daecoreignore` files refuse first intake. An empty workspace still registers. |
| `daecore uninstall` | Yes/no after the full removal or scoped-unwiring plan and safety preflight. | Scope, sentinel-owned host artifacts, system/store homes, daemon stop, keychain applicability, home-reduction blast radius, and final verification. | `--yes` approves the ordinary resolved uninstall plan. It does not weaken preflight or expand scope. |
| `daecore uninstall --purge` | Type the exact token `PURGE`. | The same uninstall plan plus permanent store, home, and namespaced-keychain removal. | Unattended purge requires both `--yes` and `--confirm-purge PURGE`. Either flag alone, a wrong token, or a non-interactive call with neither is refused before mutation. `--purge --dry-run` is write-free and needs no destructive confirmation. |
| Managed setup after `daecore update` | No separate prompt inside the managed update transaction. | Setup derives exact hosts from existing Daecore ownership evidence and applies the owned-block convergence policy. | The internal refresh call uses `--yes --force`, then resolves only ownership-backed host rows. Detection alone cannot onboard a host; `--yes` approves the ownership-derived plan and `--force` supplies the separately documented owned-block update policy. |

`daecore sync connect SOURCE` and `daecore sync disconnect SOURCE` require
`--yes` for JSON or any other non-interactive mutation. `--yes` never
implies `--json`, and `--json` never implies approval.

`daecore install --confirm-detected` has no generic `--yes` substitution.
Its explicit flag is a source-selection instruction, not a binary approval
shortcut.

## Change previews

`absorb`, `unregister`, `forget` and the emergency `store restore` accept `--dry-run`.
Preview needs no approval, including with `--json`; combining `--dry-run` and `--yes`
refuses. A preview writes no approval receipt, performs no recovery and starts no daemon.
Read-only SQLite can create empty WAL/SHM coordination files. Restore verification
also uses owned temporary scratch; neither changes installation content.

Intake shows candidate files and any admission decisions it cannot settle without
an embedding model. The small packaged classifier still runs; no persistent
admission cache is written. Apply resolves the
full plan, obtains approval and rechecks source bytes, root identity and configuration.
Removal reports indexed file chunks, document inventory and pending/cancel state;
changed contents or cancellation invalidate the approved plan. Saved memories remain,
and original files are untouched. Imported agent memory is unrelated to workspace removal.
Restore verifies the actual backup before presenting its replacement plan and rechecks
both backup and destination before applying it.

[Deliberate erasure](erasure.md) has a stronger typed confirmation, a fixed 24-hour delay
and exact sealed targets. Filters select current memories by default and include their
older revisions. Neither a preview nor a filter file is saved approval. Update and simple
enable/disable controls have no preview flag.

## Install completion states

A successful process exit is not, by itself, presented as full readiness.
Install verifies a guarded daemon startup, a real MCP initialize handshake,
the advertised tool list, and a live `health` tool call before reporting one
of these states:

- `ready`: daemon, MCP, and a non-empty ready corpus index were verified.
- `memory-ready`: daemon, MCP, and generated-memory access were verified, but
  no indexed corpus is available yet.
- `partial`: one or more explicit operator-selected skips were requested; the
  install remains usable only to the extent verified and exits `4`.
- `failed`: a required step, daemon/MCP proof, doctor check, or recovery
  finalization failed; the command exits `1`.

An orphaned encrypted-memory recovery marker is retained until live readiness
has been verified. If marker cleanup fails, install reports `failed` and
leaves the recoverable marker in place.

Repeat installs resolve and verify the same complete plan. When the serving
generation, configuration fingerprint, registry signature, exact workspace
source set, and build-persisted discovery candidate inventory are current,
install skips the refresh and leaves unchanged native-
import and filesystem acknowledgement receipts byte-for-byte intact. If those
inputs change after approval, apply fails closed and asks for a new plan instead
of silently expanding the approved work. A package refresh may require install
to replace an ownership-proven stale daemon before the live proof; the same
installed artifact keeps an already-current daemon and durable state unchanged.

Authoritative discovery builds use a one-shot, disk-backed candidate snapshot.
Admission, parsers, and source-derived frontmatter planning read the same bytes,
including a declared source that discovery rejected. The snapshot is deleted
after planning, is not retained by daemon or watcher resolution, and cannot be
reused for a later build; a retry resolves a new plan. Source membership is
frozen per source as well, so parsing does not re-expand live globs after the
approval boundary.

## Uninstall maintenance mode

Full uninstall and purge acquire a process-external maintenance lease before
stopping the daemon. Launchers, relays, and client-triggered spawn
paths return a structured maintenance refusal while the destructive window is
open, so they cannot recreate runtime state that uninstall is removing. The
lease survives removal of the Daecore home, identifies its owner by process and
start identity, and safely recovers a stale owner after a crashed uninstaller.

Uninstall also stores a non-secret transaction journal outside the Daecore
home. Work is staged before a durable commit; an interrupted pre-commit plan is
rolled back, while an interrupted committed plan is resumed idempotently to its
approved terminal state. `daecore doctor` reports unresolved recovery state.
There is no public `--resume` shortcut and dry-run or check-only commands inspect
the journal without recovering or mutating it. A completed purge remains a
durable spawn barrier: automatic and explicitly in-process MCP launcher modes
return the structured uninstall result without recreating the Daecore home.
Only install may restore its already-approved host-wiring subplan behind the
barrier, then clear it after the rebuilt system passes live readiness.
