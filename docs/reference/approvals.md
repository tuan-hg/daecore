# Approvals and unattended commands

This reference covers what each command asks you to approve, and how to run it
from a script. Daecore resolves the changes and checks that they can be applied
before asking. Approval covers the changes shown. In a shared agent settings
file, setup and uninstall preserve edits the agent saves to other entries
after the review. A conflicting edit to Daecore's entry requires a fresh review.

**On this page:** [Setup](#setup-and-unattended-runs) · [Edited agent app files](#edited-agent-app-files) · [Workspaces](#workspace-changes-and-previews) · [Sources](#source-connections) · [Corrections and moves](#corrections-and-moves) · [Uninstall and purge](#uninstall-and-purge) · [Scripts](#scripts-and-results)

`--yes` answers a yes/no approval prompt. It does not:

- choose agent apps or memory sources;
- skip validation;
- enlarge a removal;
- replace the typed confirmation that purge asks for.

Preview commands need no approval.

## Setup and unattended runs

Full `daecore setup` prepares Daecore, selects agent apps and agent memory sources,
and shows the resulting changes for approval. Interactive selection lets you
review the paths before continuing. When setup plans to rebuild registered
workspaces, its approval shows document suggestions for those files. First
setup has no workspace files to review. Use `daecore add PATH` to choose a
workspace and review its first build.

In unattended runs, name the agent apps:

```bash
daecore setup --host claude --host codex --yes
```

Or deliberately choose detection-based defaults:

```bash
daecore setup --host detected --yes
```

Without `--host` or `--plan`, a non-interactive full setup refuses rather than
choosing agent apps. Detection checks user configuration directories; it does not
install the apps. You can name a supported app that was not detected.

Connecting a new agent memory source needs separate approval:

- `--yes` never selects newly detected sources. Add `--confirm-detected` only after
  approving a connection to **every** newly detected source; otherwise unattended
  setup shows and skips new sources while keeping earlier consent.
- To connect selected sources later, use
  [the exact actions shown by sources](#source-connections).
- Sources you disconnected stay out unless you explicitly reconnect them.
- The one exception is Claude Code memory for a registered workspace, which
  [connects by itself](../agent-memory.md#agent-memory-sync) at the next sync unless you
  disconnected it or left it unticked in setup.

### Plan files

A plan file selects the agent apps for an unattended setup. Save one as UTF-8, naming
each app to connect under `hosts`:

```yaml
version: 1
hosts:
  codex:
    enabled: true
  claude:
    enabled: true
```

Then apply it:

```bash
daecore setup --plan setup.yaml --yes
```

- The top-level keys are `version` and `hosts`, and each named app accepts only
  `enabled`.
- Use an unquoted YAML boolean such as `false`; a quoted `"false"` makes setup
  reject the plan before connecting any app.
- A named app with an empty mapping (`{}`) is enabled, and an omitted one is not
  selected. The names are the ones `--host` accepts, which `daecore setup --help`
  lists.
- Names and keys are checked, and unsupported plan versions are refused.
- `--plan -` reads the plan from standard input. `--plan` and `--host` are
  alternative selectors.

A plan file selects agent apps. Agent memory sync needs separate consent, and the
usual rules for customized files still apply. `--yes` approves the changes
Daecore resolved from that selection.

### Inspection and completion

`--check` and `--guide` apply no installation changes.
`--check` reports current managed files with exit `0`, or drift with exit `1`.
It and `--refresh-templates` can derive their targets from files Daecore already
manages, without `--host` or `--plan`. `--guide` prints connection instructions for
apps that can run a local MCP server. Use `--guide` or `--accelerator MODE`
without `--yes`.
If the Windows installation cannot supply its connection command, the guide
prints the cause and troubleshooting instructions and exits with code `1`.

Full setup verifies the service, MCP initialization, the tool inventory and
`health`, along with its required setup checks. Its final states distinguish:

| Result | Meaning |
|---|---|
| `ready` | Service, MCP and a populated ready index were verified. |
| `memory-ready` | Service, MCP and memory were verified; no workspace index was applicable. |
| `partial` | Some requested work was skipped, customized content was preserved, or acceleration remains unfinished. Read the stated remaining action; exit `4`. |
| `failed` | A required step or readiness check failed; exit `1`. |

- A completed setup exits `0`.
- Interrupted selection exits `130`.
- Declining approval of the resolved plan exits `1` without applying it.

A file being written does not prove an agent app loaded it: open a new session in the
agent app and check its Daecore connection. Setup keeps an adopted memory
bundle's recovery marker until readiness is verified, and a failed finalization
stays visible as a failure.

## Edited agent app files

Daecore maintains everything inside its markers: setup and update put its
content back wherever it was edited there, so keep your own instructions and
settings outside the markers. When unmarked content collides with one of
Daecore's entries, ordinary setup keeps the customization and reports that
app as unfinished.

Interactive `daecore setup --refresh-templates` shows each difference and offers
accept, decline, accept the rest, or quit. Unattended refresh with `--yes` has
the same meaning as accepting the rest: colliding unmarked content is replaced,
not saved to a sidecar. Review or save your changes first.

`daecore update` refreshes already-managed agent app content with that replacement
policy, without another per-file prompt. Newly detected apps are not connected
by that refresh. Keep personal instructions outside Daecore's marked sections
and use [the settings file](../configuring.md) for persistent settings. Unrelated
instructions, MCP servers and hooks are preserved.

See [managed files](../integrations/README.md#managed-files) and the agent apps' pages
for exact paths and ownership markers.

## Workspace changes and previews

`daecore add` previews suggestions before indexing a new workspace. The review
shows how many files each proposed ignore line covers. It offers a folder line
only when every eligible file the line would exclude was flagged. Other flagged
files get individual lines when their names can be represented. Choose `s` to save the
shown lines under their dated comment in the new workspace stanza, `y` to index
the full listing, or `n` to cancel. For PDF, Word, PowerPoint and HTML, the
preview checks exact copies. After indexing, `daecore sources --review` shows
the remaining signals. With `--yes`, add indexes the full listing.

`daecore remove` shows the affected workspace and asks for approval. An empty workspace
can still be registered. Removing one leaves original files and saved memory
intact and does not disconnect agent-memory sources.

`add`, `remove`, `forget` and `memory restore` support `--dry-run`, and refuse
it combined with `--yes`.

- A preview saves no approval and does not authorize a later, changed plan.
- A preview leaves the installation's content unchanged, although read-only
  database checks can create empty coordination files, and restore verification
  uses temporary scratch.
- Applying rechecks the relevant source and destination state.

[Erasing memory](../erasure.md) asks before it schedules erasure and keeps a
24-hour undo window. Neither a saved filter nor a successful preview is approval
to erase.

## Source connections

Use the exact source reference printed by `daecore sources -v`. `sync connect` and
`sync disconnect` support `--dry-run`, then ask you to approve their resolved
scope. For a non-interactive change, including JSON output, provide `--yes`.
To connect a source:

```bash
daecore sync connect SOURCE --yes --json
```

To disconnect one:

```bash
daecore sync disconnect SOURCE --yes --json
```

`--json` selects output format, not approval. Disconnection removes Daecore's
mirror without changing original files. See [agent memory consent](../agent-memory.md#agent-memory-sync).

## Corrections and moves

- **`daecore memory correct`** shows the current text and asks before it applies
  the correction. Unattended use needs `--yes`, also with `--json`.
- **`daecore relocate PATH`** asks before it [moves Daecore's folder](../moving.md#moving-daecores-folder-on-the-same-device).
  It supports `--dry-run`, and unattended use needs `--yes`.
- **`daecore memory export`** and **`daecore memory import`** always ask in an
  interactive terminal, so they have no `--yes`. See [moving memories](../moving.md).

## Uninstall and purge

Ordinary `daecore uninstall` uses yes/no approval and accepts `--yes` for a
script. It removes the installation while retaining its encrypted memory bundle.
Purge also removes that bundle and its key material, so it requires the exact
confirmation token `PURGE`. Read [what uninstall removes](../install.md#uninstalling)
first, then preview the purge:

```bash
daecore uninstall --purge --dry-run
```

The preview changes nothing. To purge interactively, run the command without
`--dry-run`; it asks you to type the confirmation:

```bash
daecore uninstall --purge
```

In an interactive run, `--confirm-purge` alone does not replace the typed
confirmation.

> [!CAUTION]
> The unattended form below erases the retained memory bundle and its keys
> without asking. Run it only from a script you have reviewed.

```bash
daecore uninstall --purge --yes --confirm-purge PURGE
```

Both flags and the exact token are required. An unattended purge with only one
flag or a wrong token is refused before removal.

Removal stops the service under a maintenance lock before changing agent app files or
installation data.

- Automatic starts cannot recreate the installation while removal is in
  progress.
- After an interrupted removal, follow the recovery action `daecore status` or
  `daecore doctor` reports. Do not delete the journal or force-clear the block.
- Both ordinary uninstall and purge block automatic starts. Run `daecore setup`
  to install again. Ordinary uninstall keeps memory for that setup.

## Scripts and results

Check the process exit code as well as the output.

- Invalid arguments still give a usage error: `--json` does not make an invalid
  command valid.
- A command that needs approval and has no terminal to ask on, such as one a
  script runs without `--yes`, changes nothing and fails with a message that
  names `--yes`, such as
  `no terminal to ask on; pass --yes to approve without asking`.
- An operation interrupted after it starts can report `outcome_unknown: true`
  with an error, instead of claiming nothing changed. Inspect the operation
  before retrying.
- A command never appends a second JSON document once its result output has
  begun.
