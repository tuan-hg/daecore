# Using Daecore

For installation and your first query, start with [quickstart](quickstart.md).
The [CLI reference](reference/cli.md) lists command options, and the
[MCP reference](reference/mcp-tools.md) describes the tools your agent can use.

**On this page:** [Search and save](#search-and-save) · [Documents](#workspace-documents) · [Sync](#synchronization) · [Updates](#updating-and-customized-host-files)

## Search and save

Save a fact or decision you want available in later sessions, including its reason:

```bash
daecore remember "The Cedar site builds previews in a temporary directory so a failed build cannot replace published pages."
daecore search "why do Cedar previews use a temporary directory?"
```

`remember` also accepts text from standard input. Read its result before assuming
the write succeeded. Your agent can use the `remember` tool for the same purpose.
For corrections, ask it to inspect the existing memory and use the appropriate
[correction tool](reference/mcp-tools.md), retaining the reason for the change.

Search includes saved and imported memory alongside files from the workspace
resolved from your current directory. Outside a registered workspace, no workspace
files are included unless you choose a scope:

```bash
daecore search "preview build" -w Cedar
daecore search "preview build" --all
daecore search --inspect REF
```

Replace `Cedar` with a name shown by `daecore sources`, and `REF` with a result's
`mem_`, `imp_` or `corp_` reference. If names collide, use the `NAME@SUFFIX` form
shown by the command. Repeat `-w` to search more than one workspace; `--all`
includes files from every enabled workspace. Inspection reads one exact result
rather than running another ranked search.

Saved and imported memories are shared across your installation; workspaces scope documents, not memory.
See [privacy and security](privacy-and-security.md) before connecting
sensitive sources. Query logs are encrypted per entry and kept until deleted;
`forget` does not remove them. The [settings page](configuring.md#installation-wide-tables)
explains how to stop future query-log writes.

## Workspace documents

Workspace files are optional. To include a directory, preview and approve its
file-intake plan:

```bash
daecore add /path/to/cedar --dry-run
daecore add /path/to/cedar
daecore sources
```

You can also run `daecore add` inside that directory. Source selection, ignore
rules and archive rules belong in [the installation settings file](configuring.md).
Repository-local `daecore.toml` and `.daecoreignore` files have no effect.

Use `daecore sources --path docs/previews.md` inside the workspace to explain
one file's stored indexing decision. From elsewhere, use
`daecore sources -w Cedar --path docs/previews.md`; the path is then relative
to that workspace's root. `daecore sources -w Cedar --all` lists its stored
file decisions.

`daecore remove Cedar --dry-run` previews removing the workspace from Daecore.
`daecore remove Cedar` asks you to approve the removal. Original files and saved
memories remain. Removing a workspace does not disconnect an agent-memory source.

## Native-memory consent

Daecore can mirror supported native-memory files from Claude Code and Codex.
This is separate from connecting a host to MCP: a host connection does not grant
permission to import that host's memory.

Full setup discovers these sources and asks which to import. Newly detected
sources are preselected in the interactive picker; review their paths and sharing
scope before continuing. Previous disconnections are respected. In unattended
setup, `--yes` alone does not select new sources. See
[setup approvals](reference/approvals.md#setup-and-unattended-runs).

Later, inspect the source list and copy the exact source reference it shows:

```bash
daecore sources
daecore sync connect SOURCE --dry-run
daecore sync connect SOURCE
daecore sync disconnect SOURCE --dry-run
daecore sync disconnect SOURCE
```

Connecting grants permission for that source and imports its supported memory
files. Discovery alone grants no permission. Disconnection revokes access and
removes Daecore's mirror; the original files are unchanged. To change imported
wording while keeping the connection, edit the original memory file and sync.
The [approval reference](reference/approvals.md#source-connections) covers scripts
and JSON output.

Claude Code discovery scans `~/.claude/projects/<encoded-project>/memory/`,
even when `CLAUDE_CONFIG_DIR` relocates its host configuration. Codex sources come from
`<CODEX_HOME>/memories/`, defaulting to `~/.codex/memories/`.
Claude Code imports `feedback_*.md`, `user_*.md`, `reference_*.md` and
`project_*.md`; Codex imports `memory_summary.md` and `raw_memories.md`.
Index files such as `MEMORY.md`,
rollout summaries, skills and extensions are excluded; Daecore does not import
arbitrary directories as native memory. `daecore sources` shows the actual
paths and any unavailable sources.

After consent, changed supported files update the mirror. An unavailable source
is reported and retained, not treated as deleted. Missing records are withdrawn
only when removal is confirmed. Native memory is searchable as memory; it is
not a workspace document.

## Synchronization

Automatic synchronization is on by default for workspace documents and consented
native memory. These commands control it for the whole installation:

```bash
daecore sync
daecore sync --off
daecore sync --auto
```

Bare `sync` catches up approved sources and refreshes native-source discovery.
New discoveries still need consent. `--off` stops automatic synchronization;
the service and existing search remain available. `--auto` catches up sources
before enabling automatic synchronization. These choices persist across restarts.

Use `daecore status --watch` to observe ongoing work. Ctrl-C stops the view.
If catch-up cannot finish, follow the reported action; use
[indexing troubleshooting](troubleshooting.md#when-to-use-daecore-sync-refresh-and---cold)
when the command calls for a repair.

## Updating and customized host files

```bash
daecore update
daecore setup --check
```

`update` prepares and verifies a newer managed runtime before selecting it.
Read the reported result: a failed or interrupted update may require recovery.
Upgrading the original uv or pipx package alone does not establish which managed
runtime your agents are using.

Update also refreshes Daecore-owned host content, including customized content,
without a separate per-file prompt. Keep personal instructions outside Daecore's
marked sections, and keep persistent Daecore settings in
[the settings file](configuring.md). Other hosts' MCP entries and surrounding
user content are preserved.

To review host-file changes separately, run:

```bash
daecore setup --check
daecore setup --refresh-templates
```

`--check` reports drift without applying changes. Interactive refresh shows
diffs and lets you accept, decline, accept the rest, or quit. With `--yes`, refresh
replaces every applicable item in the resolved plan, including customizations.
It does not save them as sidecar files. See [approval rules](reference/approvals.md#customized-host-files)
and [host integrations](integrations/README.md#managed-files) for the boundaries.

## Uninstalling

Preview the removal before approving it:

```bash
daecore uninstall --dry-run
daecore uninstall
```

Uninstall stops Daecore and removes its managed host connections. It removes the
managed runtime, indexes, model caches, settings and backups in the Daecore home,
retaining an encrypted memory bundle with its key material for a later
`daecore setup`. It leaves the OS keychain entries
needed to read that bundle. It does not uninstall your agent applications or
delete their native-memory files.

Follow the final removal notice: `uv tool uninstall daecore` or
`pipx uninstall daecore`, matching the installer, removes the package and its
command. To change installers while keeping the active memory and settings,
follow [switching installers](quickstart.md#switching-installers) instead.
A reported removal failure or
remaining file needs attention before you treat cleanup as complete.

If Windows reports runtime files still in use, let the command exit, close
remaining Daecore processes, and repeat `daecore uninstall` before removing
the package.

Uninstall affects the whole installation. To disconnect just one agent, follow
the manual removal instructions on [that host's page](integrations/README.md#hosts).
The required removal depends on the host's file format.

`daecore uninstall --purge` also removes the retained bundle and this
installation's key material. It is irreversible. Review
[purge approvals](reference/approvals.md#uninstall-and-purge) before using it.
For removing selected memories while keeping Daecore, use
[intentional erasure](erasure.md). If removal is interrupted, preserve the
reported recovery state and follow [maintenance troubleshooting](troubleshooting.md#commands-refuse-because-maintenance-is-active).

## Writing retrievable documents

Use focused headings and enough context for a passage to make sense on its own.
Keep the decision and its reason together. For an incident, record what failed,
why it failed, what changed and how the fix was checked. Add a date when timing
matters, and explicit links when another document supplies necessary context.

For example, a page about a static-site preview can say:

```markdown
## Isolate preview output

Preview builds write to a temporary directory. A missing image can stop a
build midway, so publishing directly into the served directory could leave
an incomplete site. Copy the finished output only after link checks pass.

The preview check builds a page with a deliberately missing image and
confirms that the previously published site stays unchanged.
```

Use the structure that fits your material; there is no required folder layout
or document size threshold. If older material should remain available only
when requested, configure [archived documents](configuring.md#archived-documents).
These are writing practices, not a guarantee of retrieval quality.
