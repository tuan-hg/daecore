# `daecore setup` — wire Daecore into your agent hosts

`daecore setup` is the host-wiring step inside the normal
`daecore install` bootstrap. It is still callable directly when you only
need to refresh host adapters. It writes host-specific adapter files so
every MCP-aware agent treats Daecore as the workspace's augmented memory
layer — not a passive search server.

Without `daecore setup`, the MCP `instructions=` block delivers framing at
session handshake; that framing fades from the agent's working context
after ~10-20 turns. `daecore setup` installs per-turn reinforcement
(SessionStart banner, SessionStart daemon auto-spawn, daemon-backed
UserPromptSubmit reflex injection with local telemetry and dedup, Stop-time
write nudge, PreToolUse subagent reminder) plus a cross-host `AGENTS.md`
primer.

## Quick start

```bash
# Pick hosts interactively (Claude/AGENTS can be created on fresh projects)
daecore setup

# Non-interactive: install all detected hosts, no confirmation prompt
daecore setup --host all --yes

# Just check whether installed artefacts are current
daecore setup --check         # exit 0 if current, 1 if stale

# Refresh stale templates after `pip install --upgrade daecore`
daecore setup --upgrade

# Re-derive the Claude risk-domain JSON after editing daecore.toml
daecore setup --refresh-config
```

## Native memory import during `daecore install`

`daecore install` also performs external-memory discovery before
the normal init/warm/setup/refresh/doctor step loop. This is separate from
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
tombstone checks. Claude Code imports discovered from `daecore install` use
the current project root as the exact Daecore scope, while Codex imports are
user-wide. Claude Code consent is stored per project; Codex consent is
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

Interactive installs prompt before importing newly detected sources.
Local `daecore install --yes` accepts them. In CI, `--yes` does not accept
newly detected external memory unless `--confirm-detected` is also passed.
Non-interactive runs without `--yes` or `--confirm-detected` skip import
and continue. Import tombstones live at `~/.daecore/import_tombstones.jsonl`
so content intentionally dropped by decay or future drop-import commands is
not re-imported unchanged.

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
| Claude Code | `~/.claude/hooks/prompt/prompt-lessons-injector.js` | **user** | wholly owned |
| Claude Code | `~/.claude/hooks/prompt/prompt-daecore-intent-hint.js` | **user** | wholly owned legacy compatibility |
| Claude Code | `~/.claude/hooks/stop/stop-daecore-write-nudge.js` | **user** | wholly owned |
| Claude Code | `~/.claude/hooks/pre/pre-daecore-subagent-reminder.js` | **user** | wholly owned |
| Claude Code | `~/.claude/hooks/lib/daecore-*.js` | **user** | wholly owned shared helpers |
| Claude Code | `~/.claude/settings.json` | **user** | sentinel-aware JSON patch |
| Claude Code | `~/.claude/CLAUDE.md` | **user** | section-marker merge |
| Claude Code | `.claude/hooks/lib/daecore-risk-domains.json` | project | derived from `daecore.toml` |
| Codex CLI | `~/.codex/config.toml` | user | sentinel-aware TOML block |
| Cursor | `~/.cursor/rules/00-daecore-memory-layer.mdc` | **user** | whole-file (frontmatter-owned) |
| Cursor | `~/.cursor/mcp.json` | **user** | sentinel-aware JSON patch |
| Copilot | `.github/copilot-instructions.md` | project | section-marker merge |

### Scope rationale

- **User-scope** for hooks, settings patches, and the Cursor rule:
  the agent discipline (intent->tool table, write nudge, subagent
  reminder) is identical across every workspace. Installing once per
  machine means a fresh `git clone` immediately has Daecore framing
  without re-running setup.
- **User-scope** for `~/.claude/CLAUDE.md`: Claude Code instruction
  primers are also universal Daecore framing, so `daecore install`
  creates/merges the Daecore section even when the project has no
  `.claude/` directory yet.
- **Project-scope** for AGENTS.md and copilot-instructions.md: these
  files are committed by convention so teammates inherit them via the
  repo.
- **Project-scope** for `daecore-risk-domains.json`: derived from each
  project's `daecore.toml` `[setup.risk_domains]` block, so it can't be
  shared globally. The user-scope hook reads this file via
  `${CLAUDE_PROJECT_DIR}` at hook-fire time.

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

```toml
[setup.risk_domains]
# Keyword lists that trigger Claude UserPromptSubmit Reflex injection or,
# when Reflex is disabled/unavailable, the compact hint fallback. Add domains
# your repo cares about so per-prompt reinforcement fires on relevant work,
# not random words.
money_movement = ["webhook", "ledger", "payout", "refund", "settlement"]
auth_session   = ["auth", "session", "jwt", "cookie", "csrf"]
data_schema    = ["migration", "schema", "rls", "trigger", "partition"]

[setup.injector]
fire_on_planning = true       # fire on questions / debug prompts too
fire_on_actionable = true

[setup.daemon]
port = 7424                   # changes propagate to Codex config.toml
bind_host = "127.0.0.1"       # do not expose remotely without auth
```

Prompt-time Claude behavior has two independent environment opt-outs:

- `DAECORE_REFLEX=0` disables daemon-backed context injection and keeps the
  compact hint fallback.
- `DAECORE_OUTBOX=0` disables failed-write outbox recovery. Leave this on
  unless diagnosing the outbox path; it is separate from prompt verbosity.

`daecore setup --refresh-config` re-derives the Claude hook's JSON cache
from this file. The single source of truth is `daecore.toml`; the JSON is
cache-only.

## Non-interactive (CI) workflow

```bash
$ daecore setup --emit-plan > setup.yaml
$ $EDITOR setup.yaml         # adjust enabled hosts
$ daecore setup --plan setup.yaml --yes
```

The plan file rejects unknown keys with an explicit error — typos can't
silently disable a host.

## Update flow

1. `pip install --upgrade daecore`
2. `daecore setup --check`
   - Exit 0 → setup is current; nothing to do.
   - Exit 1 → one or more files are stale or customised.
3. `daecore setup --upgrade`
   - Walks every stale file.
   - For each, shows a diff and prompts `[y]es / [n]o / [a]ll / [q]uit`.
   - `[a]ll` accepts the rest without prompting; `[q]uit` stops cleanly.

Customisation detection compares an on-disk content hash against the
hash recorded at install. If you edited a Daecore-owned section, the
upgrade prompt surfaces the conflict so changes aren't clobbered.

MCP host configs use `python -m daecore.scripts.mcp_launcher` rather
than a checked-out `scripts/mcp_launcher.py` path. On Windows, setup
renders `pythonw.exe` when available so the long-lived stdio MCP bridge
does not open a visible console window. Upgrading the installed Daecore
package is therefore the boundary between development work in the OSS
checkout and the runtime used by Codex, Claude Code, or Cursor. A source
checkout should not affect those hosts until you install or upgrade that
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
`~/.daecore/adoption-ledger.jsonl` by the Stop hook. One line per session:

```json
{"session_id": "...", "ts": "2026-05-12T...", "total_tool_calls": 47,
 "edits": 12, "recall_calls": 8, "remember_calls": 3,
 "prepare_context_calls": 1}
```

The session-start banner reads the last 5 entries and shows a rolling
adoption rate at the top of every session — empirical pressure beats
abstract exhortation. The Stop hook emits a `[DAECORE FINDING]` line at
session end when a substantive session (>=12 tool calls or >=3 edits)
called `remember` zero times.

Prompt Reflex writes a separate local-only trace at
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
knob in `settings.json`. Adopters using Codex CLI can flip per-tool
`approval_mode = "auto"` to remove the approval-prompt friction (the
Daecore Codex template comments document this).

## Removing Daecore from a project

Use `daecore uninstall` to remove sentinel-owned Daecore setup
artifacts while preserving the memory store by default:

```bash
daecore uninstall --scope all
```

Manual removal is also safe when you preserve sibling user entries:

| Artefact | Removal |
|---|---|
| AGENTS.md / copilot-instructions.md section | Delete content between begin/end markers (or remove the markers + content together). |
| `.claude/hooks/**/*.js` | Delete Daecore-owned hook files under `session/`, `prompt/`, `stop/`, `pre/`, and `lib/`. |
| `.claude/hooks/lib/daecore-risk-domains.json` | Delete the file. |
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

**Chicken-and-egg note.** The `daecore-on-path` doctor check only fires
after `daecore` is invocable, which is the very problem this section
describes. Until the manual fix below lands, drive the CLI through
Python directly — works without the shim on PATH because pipx still
installed the package into its venv:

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
semantics. If `DAECORE_HOME` or the default `~/.daecore` path is under a
virtualized filesystem, `daecore install` exits before mutating install
state.

Move `DAECORE_HOME` to a local-only path and rerun install. On Windows,
use a path outside OneDrive, such as `%LOCALAPPDATA%\daecore`. Existing
state can be moved with `daecore relocate-home --to %LOCALAPPDATA%\daecore`.
The escape hatch is `daecore install --force-virtualized-fs`, which writes
a persistent `fs_virtualization_acknowledged` doctor warning for that home.

### Other platforms

macOS and Linux installs rarely hit this — pipx `ensurepath` appends
`~/.local/bin` to the shell rc file (zsh / bash) at install time. If
`daecore` is still not found after install, run `pipx ensurepath` and
reopen the shell.

## See also

- `docs/quickstart.md` — installing Daecore and running `daecore install` / `daecore serve`.
- `docs/configuring.md` — full `daecore.toml` reference.
