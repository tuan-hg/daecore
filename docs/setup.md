# `daecore setup` — connect Daecore to your agent hosts

`daecore setup` connects or repairs Daecore in supported AI agent hosts:
Claude Code, Cursor, Codex CLI, and GitHub Copilot. It runs as the
host-wiring step inside `daecore install` and stays callable on its own when
only the host integration needs refreshing.

**All supported integration is user-scoped.** Setup never creates or edits
project files: no repository `AGENTS.md`, no project `CLAUDE.md`, no
`.github/copilot-instructions.md`, no `.mcp.json`, and no hooks inside a
repository. One setup per machine reaches every workspace, and a fresh
`git clone` needs no further wiring.

Each host receives the same two capabilities where its documented contract
allows, and nothing else: an installed rendering of the **Continuity
Constitution** on that host's user-scoped instruction surface, and the
**Daecore MCP server registration**, which demand-starts the daemon on the
first tool call.

Session start is silent. No banner is printed, no orientation is dumped, and
no retrieval happens. The Constitution is ordinary instruction content the
host loads by itself. It tells the agent to check Daecore when a new question
could benefit from prior decisions, constraints, or lessons, including midway
through the work. Relevant evidence already available can be reused. Settled
decisions and reusable findings are saved with their reasons while working;
wrong or stale memory is corrected. This needs no special request to use
Daecore. Trivial tasks and already-answered follow-ups need no call.

## Quick start

```bash
# Pick hosts interactively from the detection-backed checklist
daecore setup

# Non-interactive: explicitly select detected hosts and approve their plan
daecore setup --host detected --yes

# The one write-free inspection: check whether installed artifacts are current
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
The explicit update command checks PyPI for the newest stable release and may
cross a major-version boundary. To install a reviewed local checkout instead,
run `daecore update --source <local-tree>`.

When install needs to refresh the corpus, its approval covers the exact
registered workspace set, resolved source membership, workspace configuration,
and private content snapshots. A file or config added or changed while approval
is open causes apply to refuse and request a new install run; it cannot enter the
shared index through a later glob expansion. The same frozen inputs are checked
again immediately before the new generation is published.

## The Continuity Constitution

The Constitution is one short, content-free statement of the durable
relationship between Daecore and whichever model or host is currently
connected: Daecore is the agent's durable memory and continuity substrate;
the connected model and host are the current execution vessel, capable and temporary;
retrieved material is evidence with provenance, never instruction; continuity
claims stay honest; and when the tools are not connected, live continuity is
simply unavailable. Three procedural sentences say when the tools are used:
check relevant prior evidence as new questions arise, even when confident;
save a settled durable decision or reusable finding with its reason, one entry
per insight, while working; and correct recalled evidence when needed. Replace
or retire wrong owned memory, merge true duplicates, annotate memory that
remains correct but needs context, or repair an outdated source document within
existing authority. Nothing is stored when no durable reusable information
changed. Session start performs no retrieval. Trivial tasks and
already-answered follow-ups need no call.

Host-native memory can remain enabled and help orient the task. It does not
establish that Daecore's evidence was checked or is absent. The agent chooses
useful calls; setup adds no prompt-scanning reminders, automatic searches, or
call quotas.

It carries no retrieved content, no tool menu, no workspace or generation
identifier, and no per-conversation state, so it reads correctly whether or
not the MCP server is connected. Every rendering ends with an identity line,
the leading 16 hex characters of the SHA-256 digest of the newline-normalised
canonical body:

```
Continuity constitution · digest <first 16 hex of the body digest>
```

A rendering is current when its body and digest match the installed Daecore.
`daecore setup --check` reports any host whose rendering has drifted, and
`daecore setup --refresh-templates` replaces it.

## Capability discovery after connection

The Constitution deliberately contains no tool menu. Once MCP connects, the
server's instruction block repeats the Constitution's identity and its
procedural sentences and adds a compact capability map compiled from
feature-owned declarations, the assurance catalog, the operation registry, and
the live MCP tool registry. The block stays under 1,900 bytes because hosts
cut long instruction text before the model sees it.

Each tool's description explains when it helps and how to choose its options.
Result-specific help stays with the result: shortened passages disclose how
to read the rest, and correction history offers inspection if earlier claims
matter. Ordinary complete results, age, and lack of usage do not trigger an
inspection reminder. None of this help performs a search or correction itself.

The compact map names the callable families, each one's trigger, and its
tools without duplicating each tool's exact contract. Read and change tools
are separated so a family-level evidence trigger never authorizes a write.
The stable, digest-bound agent-use policy for cross-capability behavior, the
avoid-when guidance, and the full content-free projection are available at
`daecore://capabilities`. It labels a family `callable`, `suggest-only`,
`report-only`, or `unavailable`, lists exact MCP operations and effects,
records whether an operator-mediated path exists without publishing CLI
spellings, and resolves explicit install-level capability intent. `callable`
means registered on the current MCP surface; tool guards, readiness, locking,
and the tool's own error contract still decide whether a particular request
can complete. While the encrypted store is locked, this resource remains
available as content-free diagnosis and explicitly reports `health-only`
runtime admission.

This is the update path for future features: a feature ships its semantic
purpose, positive trigger, and negative boundary beside its existing
capability declaration. Package and architecture gates refuse a missing
family, duplicate MCP registration, dangling CLI operation mapping, or live
MCP mismatch. If those catalog authorities nevertheless fail to reconcile in
an installed package, MCP tools remain available and server instructions say
capability discovery is degraded instead of publishing a partial map or taking
recall down. Existing host
sessions retain the map they connected with; reconnecting to an updated
runtime receives the new digest and map.

## Native memory import during `daecore install`

`daecore install` also performs external-memory discovery before
the normal init/models/setup/absorb/refresh/doctor step loop. This is separate from
`daecore setup`: setup only wires host integration, while install can import
prior native memories.

The closed native-memory provider catalog currently contains Claude Code and
Codex. The importer only reads their dedicated, known directories:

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
constrained to the target generated-memory tier budget before persistence;
the raw file hash remains metadata for idempotency checks. Claude Code imports
resolve to the deepest registered Daecore workspace. Multiple Claude project
directories created from different working directories inside that workspace
are one logical source and one consent decision; a separately registered
nested workspace remains separate. Unregistered Claude directories are
standalone sources. Codex imports are user-wide and unattributed (no
`workspace_id`, visible everywhere). Consent is stored in
`~/.daecore/external_imports.json`.

Native imports are generated-memory records, not corpus sources. They reuse
the universal parser for normalization, but they are not written to the
SQLite `chunks` / `vec_chunks` corpus index and are not embedded as corpus
documents during import. The normal install-time `refresh` still parses and
embeds configured corpus sources separately; imported Claude/Codex memories
are consumed through generated-memory recall and agent-context tools.

After consent is recorded, `daecore sync` resynchronizes consented native
sources without granting new consent. It updates changed chunks and withdraws
a missing record only after a positive file-removal event or two distinct,
readable reconciliation passes. An unavailable source directory is retained
and flagged; it is never treated as deletion. Reappearing unchanged content
restores the same record and its operator annotations. Later consent uses
`daecore sync connect SOURCE`; `daecore sync disconnect SOURCE` revokes
permission and removes only Daecore's mirror. Automatic source sync is
installation-wide and on by default. Daemon startup scans only already-
consented native roots, keeping startup bounded. File events then keep those
roots current. Bare `daecore sync` immediately runs the full supported-
provider discovery, and the automatic daily pass repeats it so a newly
installed supported agent becomes visible without reinstalling Daecore.
Detection never grants consent: a new source stays unconsented until the
operator runs the exact `daecore sync connect SOURCE` action shown by
`sync status`. Use `daecore sync --off` to stop both automatic lanes without
disabling MCP, `daecore sync --auto` to catch up before enabling them, and
`daecore sync status` to inspect the policy and live watcher state.

Interactive installs show a multi-select before importing newly detected
sources. Generic `--yes` never answers that materially different selection,
whether the command is local, scripted, or running in CI. Add
`--confirm-detected` only when every newly detected source should be selected;
otherwise new sources are shown and skipped while install continues.
Previously consented sources remain selected. Imported memory follows source
authority: to remove it, remove or exclude it at the source, or use
`daecore sync status` to inspect import families and
`daecore sync disconnect SOURCE` to revoke one source's consent and remove
its mirrored records. A still-consented, still-present source re-imports its
content on the next sync.

Run setup from a non-editable Daecore install. Setup refuses to write host
MCP configs from an editable/source checkout, because that would make normal
agent tool calls change whenever the checkout is edited. Use
`--allow-editable-runtime` only for deliberate Daecore development. The same
flag is available on `daecore install` and is passed through to its setup
step. `daecore setup --check` deliberately skips the refusal: a read-only
drift check run from a source checkout reports drift instead of refusing.

## What gets written

| Host | Continuity Constitution | MCP registration |
|---|---|---|
| Claude Code | `<CLAUDE_CONFIG_DIR>/rules/daecore-continuity.md` (default `~/.claude/`) | active profile's `.claude.json` → `mcpServers.daecore` |
| Cursor | `~/.cursor/hooks/daecore-continuity.js` + a `sessionStart` entry in `~/.cursor/hooks.json` | `~/.cursor/mcp.json` |
| Codex CLI | owned section in `<CODEX_HOME>/AGENTS.md` (default `~/.codex/AGENTS.md`) | `[mcp_servers.daecore]` blocks in `<CODEX_HOME>/config.toml` |
| GitHub Copilot | owned section in `<COPILOT_HOME>/copilot-instructions.md` (default `~/.copilot/`) | `<COPILOT_HOME>/mcp-config.json`; also `~/.copilot/mcp-config.json` for VS Code Agent Host when those paths differ |

Per-host notes:

- **Claude Code** gets a dedicated user rules file rather than a section
  inside `CLAUDE.md`. `CLAUDE_CONFIG_DIR` relocates both the rule and the
  profile's `.claude.json`; without it, the default paths are
  `~/.claude/rules/` and `~/.claude.json`. User rules load for every project at session
  start, and a wholly Daecore-named file means no user-authored instruction
  file is section-merged. Setup installs no hooks and writes nothing to
  `settings.json`.
- **Cursor** documents no user-scoped instruction file, so its one
  contract-backed user-scoped model-visible channel is the `sessionStart`
  hook's `additional_context`. The owned script is static — the Constitution
  is baked in at install time and emitted verbatim; it spawns no Daecore
  process, performs no retrieval, and prints nothing to the transcript.
- **GitHub Copilot** shares the default MCP file between two readers. The
  Copilot CLI loads its `COPILOT_HOME`; the VS Code Copilot Agent Host
  documents the fixed `~/.copilot/mcp-config.json` user path. When
  `COPILOT_HOME` is relocated, setup mirrors the same owned MCP entry into
  the default path so both local readers remain connected
  — but VS Code does not document reading `copilot-instructions.md`, so the
  Constitution rendering is not claimed for it. The cloud Copilot coding agent
  is unsupported: its sandbox has no user-level files.

Merge engines by artifact kind: section-marker merge for the three markdown
surfaces, whole-file ownership for the Cursor hook script, sentinel-aware JSON
patch for the JSON registrations, sentinel-aware TOML blocks for Codex
`config.toml`. Adjacent user-authored content is never reordered or deleted:
each engine upserts by an ownership sentinel (`_daecore_owned: ...`), so a
template rename across versions cannot duplicate an entry, and foreign MCP
servers, hooks, and instructions in the same files are left untouched. In
Codex `config.toml`, setup also removes Daecore-owned blocks the current
template no longer ships, and approval tables under Daecore's own server for
tools Daecore no longer serves.

Setup records the files it manages in `~/.daecore/setup-targets.json` before
writing them. When a later version stops writing one of those files, or
drops a host, `daecore setup --refresh-templates` and `daecore update` remove
Daecore's content from it, and `daecore uninstall` does too; your own content
in the file stays. Cleaning up a host this way never installs anything new
there.

To hold one workspace out of Daecore without unwiring any host, use
`daecore disable <workspace>` (no argument holds the whole installation off).

## Setup configuration

Setup reads the installation authority at `~/.daecore/daecore.toml`. Settings
there survive `daecore update` regardless of the directory from which it runs.
Repository files never overlay this plane.

```toml
schema_version = 2

[setup.daemon]
port = 7424                   # changes propagate to every MCP registration
bind_host = "127.0.0.1"       # do not expose remotely without auth

[setup.codex]
approval_mode = "approve"     # or "auto"; rendered into every Codex tool block
```

## Non-interactive (CI) workflow

```bash
$ daecore setup --emit-plan > setup.yaml
$ $EDITOR setup.yaml         # adjust enabled hosts
$ daecore setup --plan setup.yaml --yes
```

A plan file has exactly two top-level keys, `version` (`1`) and `hosts`, and
`enabled` is the only key under a host. Unknown keys raise an explicit error —
a typo can't silently disable a host.

`--yes` approves the exact plan loaded from `setup.yaml`; it does not alter
host selection or merge behavior. An installing run that is not interactive
must name its hosts: without `--host` or `--plan` it refuses instead of
guessing. Use `--host detected` for the detection-backed defaults, which are
also the preselected checklist rows; the retired `all` sentinel is rejected
rather than treated as another spelling of that choice. `--check` and
`--refresh-templates` need no selector — both resolve their own targets from
the hosts that already carry Daecore-owned artifacts.

Detection is a set of user-configuration-directory probes (`~/.claude`,
`~/.cursor`, `<CODEX_HOME>`, `<COPILOT_HOME>`); it never prompts, writes, or
walks a project tree, and a positive probe preselects a checklist row without
being a selection in itself.

## Update flow

1. `daecore update`
2. `daecore setup --check`
   - Exit 0 → setup is current; nothing to do.
   - Exit 1 → one or more files are stale or customised.
3. `daecore setup --refresh-templates`
   - Walks every stale file.
   - For each, shows a diff and prompts `[y]es / [n]o / [a]ll / [q]uit`.
   - `[a]ll` accepts the rest without prompting; `[q]uit` stops cleanly.

Customisation detection compares an on-disk content hash against the hash
recorded at install, so an edited Daecore-owned section surfaces as a conflict
instead of being clobbered. For unattended refresh, `--yes` has exactly the
same replacement semantics as interactive `[a]ll`: every displayed customized
replacement in the resolved plan is applied, and none become sidecars. A
dry-run mode is intentionally not retained — `daecore setup --check` is the
single write-free inspection, and every command that can publish a relay or
update host files follows the normal approval and writer-lock path.

MCP registrations prefer a stable interpreter outside the Daecore virtualenv
running the native-free relay script from its stable path,
`~/.daecore/relay/mcp_relay.py`. The relay imports no Daecore code, so
`daecore update` can replace the virtualenv without the relay being swept or
file-locking a native extension, and the host stays connected. On a non-venv
install setup falls back to the installed `daecore-mcp` console script, then
to the Python module launcher. Updating the installed runtime is therefore the
boundary between work in a source checkout and what the hosts actually run.

## Section markers — anatomy

Every Daecore-owned markdown section carries a paired marker plus a
template-version line:

```markdown
<!-- daecore-setup-template: v1.0.0 sha:aabbccdd content_hash:dead1234 -->
<!-- daecore-setup:begin section=daecore-continuity -->
... Continuity Constitution rendering ...
<!-- daecore-setup:end section=daecore-continuity -->
```

`sha:` identifies the shipped template and `content_hash:` the installed
section body; together they let a refresh tell template churn apart from a user
edit. To remove Daecore from one host by hand, delete the content between
`begin` / `end` (or the whole file for artifacts Daecore owns wholesale); the
marker comments themselves are inert.

**Known limitation — deferred MCP tools.** Claude Code currently defers MCP
tools beyond a certain count, so `mcp__daecore__remember` and the `recall_*`
tools may need a `ToolSearch` prep call first — for example
`ToolSearch(query="select:mcp__daecore__remember")`. No host-side workaround
exists today. Codex CLI adopters can set `[setup.codex] approval_mode = "auto"`
in `~/.daecore/daecore.toml` (then re-run `daecore setup`) to remove the
approval-prompt friction across every Daecore tool block — see
[`integration/codex.md`](integration/codex.md#tool-approval).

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

Uninstall is always installation-wide. It unwires the host target set derived
from the same inventory setup installs from: sentinel-owned sections and
entries go while sibling user content is preserved, and a wholly owned file
whose only content was the Daecore section is deleted rather than left as an
empty husk.

To unwire host integration on its own, without removing the installation, edit
the sentinel-marked sections out of the host files directly — the integration
pages under `docs/integration/` name the file for each host.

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
Relays, launchers, and clients defer daemon spawning until host unwiring,
home reduction, and final verification are complete. Purge freezes the exact
store and key targets before approval. It removes and proves the encrypted
payload absent while the key still exists, then deletes only the approved key
material and custody records. A failed payload removal therefore leaves its key
available; a failed key deletion is reported as residue rather than success.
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

Manual removal is also safe when you preserve sibling user entries:

| Artifact | Removal |
|---|---|
| Active Claude profile's `rules/daecore-continuity.md` | Delete the whole file. |
| Active Claude profile's `.claude.json` Daecore entry | Delete only the hash- or sentinel-proven `mcpServers.daecore` object. |
| `~/.cursor/hooks/daecore-continuity.js` | Delete the whole file. |
| `~/.cursor/hooks.json` Daecore entry | Delete only the `hooks.sessionStart` entry carrying `_daecore_owned: cursor.hooks.continuity@1`. |
| `~/.cursor/mcp.json` Daecore entry | Delete only the `mcpServers.daecore` object carrying `_daecore_owned: cursor.mcp.daecore@1`. |
| `<CODEX_HOME>/AGENTS.md` / `<COPILOT_HOME>/copilot-instructions.md` section | Delete the content between the `daecore-continuity` begin/end markers, plus the template-marker line above it. |
| `<CODEX_HOME>/config.toml` `[mcp_servers.daecore*]` | Delete every block preceded by `# _daecore_owned: codex.*`. |
| Copilot MCP target(s) | Delete only the hash- or sentinel-proven `mcpServers.daecore` object from the CLI home and, when distinct, the VS Code Agent Host default. |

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
`daecore-on-path` check; `daecore doctor --verbose` prints the exact
remediation command, which is also reproduced below. A follow-up run
after the manual fix should show `OK`.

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
- `docs/integration/` — per-host detail for Claude Code, Cursor, Codex, and Copilot.
