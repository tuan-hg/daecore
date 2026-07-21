# `daecore setup` — wire Daecore into your agent hosts

`daecore setup` is the host-wiring step inside the normal
`daecore install` bootstrap. It is still callable directly when you only
need to refresh host adapters. It writes host-specific adapter files so
every MCP-aware agent receives the same versioned Daecore policy for context
orientation, evidence retrieval, and generated-memory lifecycle actions.

Without `daecore setup`, the MCP `instructions=` block delivers framing at
session handshake; that framing fades from the agent's working context
after ~10-20 turns. `daecore setup` installs per-turn reinforcement
(SessionStart banner, SessionStart daemon auto-spawn, daemon-backed
UserPromptSubmit reflex injection with local telemetry and dedup, Stop-time
adoption evidence, and PreToolUse subagent boundary reminder) plus a cross-host
`AGENTS.md` primer.

## Quick start

```bash
# Pick hosts interactively (Claude/AGENTS can be created on fresh projects)
daecore setup

# Non-interactive: explicitly select detected hosts and approve their plan
daecore setup --host detected --yes

# Just check whether installed artefacts are current
daecore setup --check         # exit 0 if current, 1 if stale

# Refresh stale templates after `daecore update`
daecore setup --refresh-templates
```

For a repeatable package-and-workspace bootstrap, use:

```bash
pipx upgrade --install daecore
daecore update
daecore install --host detected --yes
```

The pipx command installs or updates the seed environment. `daecore update`
then converges the managed side-by-side runtime and exits without mutation when
that runtime is already current. `daecore install` independently resolves and
verifies the workspace plan, skipping current artifacts instead of rewriting
them. If the package files changed in place, install replaces an
ownership-proven stale daemon before its readiness proof; an identical rerun
keeps the current daemon and unchanged durable state. The `daecore update` step is required after an external
`pipx upgrade --install` run;
changing the seed alone does not switch the runtime used by configured hosts.
Bare managed updates remain same-major; a new major stays inactive until its
printed `daecore update --source daecore==<version>` command is run explicitly.

When install needs to refresh the corpus, its approval covers the exact
registered workspace set, resolved source membership, workspace configuration,
and private content snapshots. A file or config added or changed while approval
is open causes apply to refuse and request a new install run; it cannot enter the
shared index through a later glob expansion. The same frozen inputs are checked
again immediately before the new generation is published.

## Native memory import during `daecore install`

`daecore install` also performs external-memory discovery before
the normal init/warm/setup/absorb/refresh/doctor step loop. This is separate from
`daecore setup`: setup only wires host adapters, while install can import
prior native memories.

The importer only reads dedicated host memory directories:

- Claude Code: `~/.claude/projects/<encoded-project>/memory/`
- Codex: `~/.codex/memories/` or `$CODEX_HOME/memories/`

It imports known memory files (`feedback_*.md`, `user_*.md`,
`reference_*.md`, `project_*.md`, `memory_summary.md`, and
`raw_memories.md`) and always skips `MEMORY.md`, rollout summaries,
skills, extensions, `.git`, binary files, unknown filenames, and files
larger than 200 KB. Imported files are normalized through the universal
parser, so one large native file can become multiple generated-memory
records with parser source path, section path, title/date, chunk index, raw
file hash, and chunk hash metadata. Records also carry
`_daecore_provenance` values such as `imported:claude-code` or
`imported:codex` and the native-import type mapping. Stored chunk content is
constrained to the target generated-memory tier budget before scanner review
and persistence; the raw file hash remains metadata for idempotency and
tombstone checks. Claude Code imports discovered from `daecore install` resolve the
`workspace_id` from the current project root, while Codex imports are
unattributed (no workspace_id, visible everywhere). Claude Code consent is stored per project; Codex consent is
user-wide in `~/.daecore/external_imports.json`.

Native imports are generated-memory records, not corpus sources. They reuse
the universal parser for normalization, but they are not written to the
SQLite `chunks` / `vec_chunks` corpus index and are not embedded as corpus
documents during import. The normal install-time `refresh` still parses and
embeds configured corpus sources separately; imported Claude/Codex memories
are consumed through generated-memory recall and agent-context tools.

After consent is recorded, `daecore memory sync-native` resynchronizes the
same native sources without prompting. It updates changed chunks and archives
generated-memory records whose native file or parser chunk disappeared. Those
archives are hard-pruned after three days unless the native file/chunk
reappears first, in which case the generated-memory record is restored to
active state. Pass `--confirm-detected` only when you explicitly want the
command to consent and import newly detected native sources. When
`[live_reindex].enabled = true`, the daemon also watches already-consented
native-memory directories and runs the same sync on startup and on
created/modified/deleted file events. The daemon also runs a daily native
sync so expired native-delete archives are pruned even when no later file
event arrives.

Interactive installs show a multi-select before importing newly detected
sources. Generic `--yes` never answers that materially different selection,
whether the command is local, scripted, or running in CI. Add
`--confirm-detected` only when every newly detected source should be selected;
otherwise new sources are shown and skipped while install continues.
Previously consented sources remain selected. Import tombstones live at
`~/.daecore/import_tombstones.jsonl` so content intentionally dropped by decay
or future drop-import commands is not re-imported unchanged.

For Codex, Claude Code, and Cursor MCP wiring, run setup from a
non-editable Daecore install. Setup refuses to write those global MCP
configs from an editable/source checkout because that would make normal
daemon behavior change whenever the checkout is edited. Use
`--allow-editable-runtime` only for deliberate Daecore development.
The same flag is available on `daecore install` and is passed through
to its setup step.

## What gets written

The default install splits files between **user-scope** (universal
agent discipline — install once per machine) and **project-scope**
(per-project content — committed to the repo).

| Host | Target | Default scope | Engine |
|---|---|---|---|
| Cross-host primer | `AGENTS.md` (project root) | project | section-marker merge |
| Claude Code | `~/.claude/hooks/session/session-daecore-first-banner.js` | **user** | wholly owned |
| Claude Code | `~/.claude/hooks/session/session-start-daecore-daemon.js` | **user** | wholly owned |
| Claude Code | `~/.claude/hooks/prompt/prompt-salience-relay.js` | **user** | wholly owned |
| Claude Code | `~/.claude/hooks/stop/stop-daecore-write-nudge.js` | **user** | wholly owned |
| Claude Code | `~/.claude/hooks/pre/pre-daecore-subagent-reminder.js` | **user** | wholly owned |
| Claude Code | `~/.claude/hooks/lib/daecore-*.js` | **user** | wholly owned shared helpers |
| Claude Code | `~/.claude/settings.json` | **user** | sentinel-aware JSON patch |
| Claude Code | `~/.claude/CLAUDE.md` | **user** | section-marker merge |
| Codex CLI | `~/.codex/config.toml` | user | sentinel-aware TOML block |
| Cursor | `~/.cursor/rules/00-daecore-memory-layer.mdc` | **user** | whole-file (frontmatter-owned) |
| Cursor | `~/.cursor/mcp.json` | **user** | sentinel-aware JSON patch |
| Copilot | `.github/copilot-instructions.md` | project | section-marker merge |

### Scope rationale

- **User-scope** for hooks, settings patches, and the Cursor rule:
  the agent-use policy, adoption recorder bridge, and subagent boundary are
  identical across every workspace. Installing once per
  machine means a fresh `git clone` immediately has Daecore framing
  without re-running setup.
- **User-scope** for `~/.claude/CLAUDE.md`: Claude Code instruction
  primers are also universal Daecore framing, so `daecore install`
  creates/merges the Daecore section even when the project has no
  `.claude/` directory yet.
- **Project-scope** for AGENTS.md and copilot-instructions.md: these
  files are committed by convention so teammates inherit them via the
  repo.

### Overriding scope

```bash
daecore setup --scope project    # legacy: everything in-repo
daecore setup --scope user       # force user-scope for all hosts
```

### Disabling Daecore in a specific workspace

Set `DAECORE_DISABLE=1` in a workspace env to silence the user-scope
Claude hooks for that workspace. The hooks check this env first and
exit silently before any other work. Note: Cursor MDC rules and
Codex/Cursor MCP wiring are config-only with no runtime kill-switch; to
silence those, delete the Cursor rule file or disable the MCP server
entry — useful for OSS clones, sensitive repos, or per-project opt-out
without removing the user-scope install.

Adjacent user-authored content is never reordered or deleted. Each
engine upserts by an ownership sentinel (`_daecore_owned: ...`) so a
template rename across versions doesn't duplicate entries.

## Adopter configuration — `daecore.toml`

The recommended user-global location is `~/.daecore/daecore.toml`. Settings
there survive `daecore update` regardless of the directory from which it runs.
An optional workspace `./daecore.toml` overlays the global file per leaf key;
for example, a workspace daemon-port override does not mask a global Codex
approval mode.

```toml
[setup.daemon]
port = 7424                   # changes propagate to Codex config.toml
bind_host = "127.0.0.1"       # do not expose remotely without auth

[setup.codex]
approval_mode = "approve"     # or "auto"; rendered into every Codex tool block
```

Prompt-time Claude behavior has two independent environment opt-outs:

- `DAECORE_SALIENCE_ENABLED=0` disables daemon-backed salience relay injection.
- `DAECORE_OUTBOX=0` disables failed-write outbox recovery. Leave this on
  unless diagnosing the outbox path; it is separate from prompt verbosity.

## Non-interactive (CI) workflow

```bash
$ daecore setup --emit-plan > setup.yaml
$ $EDITOR setup.yaml         # adjust enabled hosts
$ daecore setup --plan setup.yaml --yes
```

The plan file rejects unknown keys with an explicit error — typos can't
silently disable a host.

`--yes` approves the exact plan loaded from `setup.yaml`; it does not alter
host selection or merge behavior. Without `--host` or `--plan`, a
non-interactive setup refuses instead of guessing which hosts to install.
Use `--host detected` to explicitly select the detection-backed defaults, which
are also the preselected rows in the interactive host checklist. The retired
`all` sentinel is rejected rather than treated as another spelling of this
choice.

## Update flow

1. `daecore update`
2. `daecore setup --check`
   - Exit 0 → setup is current; nothing to do.
   - Exit 1 → one or more files are stale or customised.
3. `daecore setup --refresh-templates`
   - Walks every stale file.
   - For each, shows a diff and prompts `[y]es / [n]o / [a]ll / [q]uit`.
   - `[a]ll` accepts the rest without prompting; `[q]uit` stops cleanly.

For unattended refresh, `--yes` has exactly the same replacement semantics as
interactive `[a]ll`: every displayed customized replacement in the resolved
plan is applied. It does not switch customized files to sidecars. A dry-run
computes the same plan without writing and does not require approval.

Customisation detection compares an on-disk content hash against the
hash recorded at install. If you edited a Daecore-owned section, the
refresh prompt surfaces the conflict so changes aren't clobbered.

MCP host configs prefer the installed `daecore-mcp` console script from
the active runtime, not a checked-out `scripts/mcp_launcher.py` path and
not an arbitrary Python executable. Updating the installed Daecore
package is therefore the boundary between development work in the OSS
checkout and the runtime used by Codex, Claude Code, or Cursor. A source
checkout should not affect those hosts until you install or update that
runtime.

## Section markers — anatomy

Every Daecore-owned section in Markdown / MDC carries a paired marker
plus a template-version line:

```markdown
<!-- daecore-setup-template: v1.0.0 sha:aabbccdd content_hash:dead1234 -->
<!-- daecore-setup:begin section=daecore-memory-layer -->
... Daecore content ...
<!-- daecore-setup:end section=daecore-memory-layer -->
```

To remove Daecore from a host: delete content between `begin` / `end`
markers (or whole files for hooks that Daecore owns wholesale). The
marker comments themselves are inert.

## Adoption instrumentation

Per-session adoption is recorded automatically at
`~/.daecore/adoption-ledger.jsonl`. The Stop hook sends bounded counters over
stdin to an internal Daecore recorder; it never writes or trims the ledger
itself. One materialized row represents each retained logical session. An
abridged row looks like this:

```json
{"schema_version":2,"fingerprint_version":"hmac-sha256.v1",
 "policy_version":"agent-use.v1","host_adapter":"claude-code",
 "session_id_hash":"<keyed digest>","ended_at":"2026-07-20T18:00:00Z",
 "substantive":true,"brief_calls":1,"history_calls":1,
 "lifecycle_action_with_prior_daecore_context_call_count":2,
 "lifecycle_action_without_prior_daecore_context_call_count":0,
 "finding_codes":[]}
```

The session-start banner asks the same Daecore schema owner for a summary and
shows context-before-action and lifecycle-preflight coverage. Repeated Stop
events update the same session row and do not create extra samples. The ledger
retains the 200 most recently advanced sessions under an OS lock and atomic
replacement. It stores no raw session identifier, prompt, query, retrieved
content, memory content, transcript body, or source path. A Stop finding names
a missing evidence preflight; it never rewards memory-write volume.

The salience relay writes a separate local-only trace at
`~/.claude/hooks/data/daecore-reflex-trace.jsonl` (or the project-scope
equivalent when installed with `--scope project`). It records prompt
hashes, fire/suppression outcomes, chunk ids, byte counts, and elapsed
time so operators can diagnose hook behavior without sending data to a
hosted service.

**Known limitation — deferred MCP tools.** Claude Code currently defers
MCP tools beyond a certain count, so `mcp__daecore__remember` and
the `recall_*` tools may need a `ToolSearch` prep call before invocation.
The hooks always reference tools by their full `mcp__daecore__<name>` FQN
so the agent can locate them via `ToolSearch(query="select:mcp__daecore__remember")`,
but the extra round-trip is real friction. No host-side workaround
exists today; Claude Code does not expose a `eagerLoad` / `toolPriority`
knob in `settings.json`. Adopters using Codex CLI can set
`[setup.codex] approval_mode = "auto"` in `~/.daecore/daecore.toml` (then re-run
`daecore setup`) to remove the approval-prompt friction across every
Daecore tool block — see [`integration/codex.md`](integration/codex.md#tool-approval).

## Removing Daecore

`daecore uninstall` removes the whole Daecore system by default, keeping ONLY
the encrypted memory bundle — the store, its sealed key material, and an
`orphaned.json` manifest — so a later `daecore install` can adopt it:

```bash
daecore uninstall          # remove the system; preserve the memory bundle
```

This stops the daemon, unwires host integration, and removes the side-by-side
runtime, index, model caches, config/registry, and backups. The OS keychain is
left intact so the bundle stays decryptable.

To unwire host integration for one scope ONLY — leaving the Daecore system and
memory data installed — pass `--scope`:

```bash
daecore uninstall --scope user      # or: --scope project
```

To remove everything, including the memory bundle and its OS-keychain entries
(nothing survives; not reversible):

```bash
daecore uninstall --purge                 # interactive: type PURGE
daecore uninstall --purge --dry-run       # no destructive confirmation
daecore uninstall --purge --yes --confirm-purge PURGE  # unattended
```

For unattended purge, both flags and the exact token are required.
`--yes` alone, `--confirm-purge PURGE` alone, a wrong token, or an unattended
purge with neither flag refuses before mutation. Ordinary non-purge uninstall
retains its yes/no approval contract and accepts `--yes` as that affirmative
answer.

Full uninstall and purge enter maintenance mode before stopping the daemon.
Host hooks, relays, launchers, and clients defer daemon spawning until host
unwiring, keychain work, home reduction, and final verification are complete.
The process-external lease remains effective if the Daecore home is removed
and safely recovers a stale owner after a crashed uninstaller. After a
completed purge, automatic and explicitly in-process MCP launcher modes return
the same structured uninstall result without recreating the home. Only a new
approved install clears that durable barrier after rebuilding and verifying
the system.

The recovery journal also retains each resolved physical store target. If a
store path was a link, removing the link does not hide the external target from
recovery: purge stays incomplete until that frozen physical target is absent.
Daemon shutdown is checkpointed only after the singleton is stopped or its
absence is proven, so an unverifiable live daemon stops the operation before
host files, keys, or homes are changed.

See [CLI approvals and unattended operation](cli-approvals.md) for the full
command-by-command contract.

Manual removal of host wiring is also safe when you preserve sibling user entries:

| Artefact | Removal |
|---|---|
| AGENTS.md / copilot-instructions.md section | Delete content between begin/end markers (or remove the markers + content together). |
| `.claude/hooks/**/*.js` | Delete Daecore-owned hook files under `session/`, `prompt/`, `stop/`, `pre/`, and `lib/`. |
| `.claude/settings.json` Daecore entries | Delete every object with a `_daecore_owned: claude.*` key. |
| `~/.claude/CLAUDE.md` section | Delete the Daecore section between begin/end markers; keep surrounding user instructions. |
| `~/.codex/config.toml` `[mcp_servers.daecore*]` | Delete every block preceded by `# _daecore_owned: codex.*`. |
| `.cursor/rules/00-daecore-memory-layer.mdc` | Delete the whole file. |
| `~/.cursor/mcp.json` / `.cursor/mcp.json` Daecore entry | Delete only the `mcpServers.daecore` object carrying `_daecore_owned: cursor.mcp.daecore@1`. |

## Troubleshooting

### `daecore: command not recognized` after install (Windows)

If pipx installed Daecore successfully but `daecore setup` (or any
`daecore <verb>` invocation) reports
`The term 'daecore' is not recognized as the name of a cmdlet`,
the pipx apps-bin directory is missing from the user PATH.

This commonly affects Windows users whose username contains a space
(for example `C:\Users\First Last`). pipx prints a warning at install
time about the space in the home path and the `ensurepath` step
degrades — the shim is created at `%USERPROFILE%\.local\bin\daecore.exe`
but never appended to the user PATH environment variable.

**Bootstrap note.** The `daecore-on-path` doctor check only fires after
`daecore` is invocable, which is the failure mode this section describes.
Until the manual fix below lands, drive the CLI through Python directly.
This works without the shim on PATH because pipx still installed the
package into its venv:

```powershell
# Windows — use the pipx venv interpreter by absolute path
& "$env:USERPROFILE\pipx\venvs\daecore\Scripts\python.exe" -m daecore doctor
```

```bash
# macOS / Linux
~/.local/share/pipx/venvs/daecore/bin/python -m daecore doctor
```

The doctor run reports this case as a `WARN` under the
`daecore-on-path` check with the exact remediation command inlined, so
a follow-up run after the manual fix below should show `OK`.

Manual remediation — run once in any current PowerShell, then reopen
PowerShell:

```powershell
$add = "$env:USERPROFILE\.local\bin"
$entries = ([Environment]::GetEnvironmentVariable('Path','User') -split ';') | Where-Object { $_ }
if ($add -notin $entries) {
    [Environment]::SetEnvironmentVariable('Path', (($entries + $add) -join ';'), 'User')
}
```

Idempotent (skip-if-present). Writes to USER scope only — no admin
required. Uses `SetEnvironmentVariable` instead of `setx` to avoid the
1024-character truncation `setx` imposes on legacy Windows.

After running, **close and reopen PowerShell** — environment variable
changes are inherited at process start, not by already-running shells.
Then verify:

```powershell
where.exe daecore
daecore doctor
```

Both should succeed.

### `daecore install` refuses OneDrive / Dropbox / Google Drive home

Daecore's generated-memory store and daemon runtime state need local file
semantics. If `DAECORE_HOME` or the default `~/.daecore` path is on a
network filesystem, has a cloud-backed reparse tag, or cannot be verified,
`daecore install` exits before mutating install state. Folder names associated
with OneDrive, Dropbox, or Google Drive provide a secondary advisory.

Move `DAECORE_HOME` to a local-only path and rerun install. On Windows,
use a path outside OneDrive, such as `%LOCALAPPDATA%\daecore`. Existing
state can be moved with `daecore store relocate --to %LOCALAPPDATA%\daecore`.
`daecore install --force-virtualized-fs` acknowledges only the folder-name
advisory and writes a persistent `fs_virtualization_acknowledged` doctor
warning. It cannot override network, cloud-tagged, unknown, or indeterminate
filesystem findings.

### Other platforms

macOS and Linux installs rarely hit this — pipx `ensurepath` appends
`~/.local/bin` to the shell rc file (zsh / bash) at install time. If
`daecore` is still not found after install, run `pipx ensurepath` and
reopen the shell.

## See also

- `docs/quickstart.md` — installing Daecore and running `daecore install` / `daecore serve`.
- `docs/configuring.md` — full `daecore.toml` reference.
