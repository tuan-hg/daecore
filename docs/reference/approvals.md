# Approvals and unattended commands

This reference covers what each command asks you to approve, and how to run it
from a script. Before it asks, Daecore works out the changes and checks that it can make
them. Your approval covers the changes it shows, and no others. An agent app can save to
its own settings file while you read. Setup and uninstall then keep what it saved, and ask
again only if Daecore's own entry changed.

**On this page:** [Setup](#setup-and-unattended-runs) · [Edited agent app files](#edited-agent-app-files) · [Workspaces](#workspace-changes-and-previews) · [Sources](#source-connections) · [Corrections and moves](#corrections-and-moves) · [Uninstall and purge](#uninstall-and-purge) · [Scripts](#scripts-and-results)

`--yes` answers a yes/no approval prompt. It does not:

- choose agent apps, or agent memory to sync;
- skip a check;
- remove more than the command showed;
- replace the typed confirmation that purge asks for.

Preview commands need no approval.

## Setup and unattended runs

In a terminal, `daecore setup` lets you select the agent apps and the agent memory to
sync, with their paths, and then shows all changes for your approval. When it must rebuild
the index of your workspaces, it also shows which files you may want to leave out. To add
a workspace, use `daecore add PATH`.

In a script, name the agent apps:

```bash
daecore setup --host claude --host codex --yes
```

Or connect every app that setup finds:

```bash
daecore setup --host detected --yes
```

Without `--host` or `--plan`, setup in a script refuses, because it doesn't choose agent
apps for you. To find an app, it looks for the app's settings folder, and it installs no
app. You can also name a supported app that it doesn't find.

Syncing agent memory needs your consent as well:

- `--yes` never connects a new source. Setup then shows the new ones and skips them, and
  keeps those you connected before. Add `--confirm-detected` only if you want to connect
  **every** source it finds.
- To connect single sources later, see [source connections](#source-connections).
- A source you disconnected stays out until you connect it again.
- There is one exception. Claude Code's memory of a workspace
  [connects by itself](../agent-memory.md#agent-memory-sync) at the next sync, unless you
  disconnected it or left it unticked in setup.

### Plan files

A plan file names the agent apps for a setup in a script. Save it as UTF-8, with each app
to connect under `hosts`:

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

A plan file selects agent apps and nothing else. Syncing agent memory still needs your
consent, and the rules for [edited files](#edited-agent-app-files) still apply. `--yes`
approves the changes that follow from the plan.

### Inspection and completion

`--check` and `--guide` change nothing.

- `--check` exits `0` when the files that Daecore manages are up to date, and `1` when
  one differs. Like `--refresh-templates`, it finds these files without `--host` or
  `--plan`.
- `--guide` prints how to connect an app that can run a local MCP server. If Daecore on
  Windows can't give its connection command, the guide prints the cause and what to do,
  and exits `1`.
- Use `--guide` or `--accelerator MODE` without `--yes`.

At its end, setup checks the service, the MCP connection, the list of tools and `health`.
It reports one of these results:

| Result | Meaning | Exit code |
|---|---|---|
| `ready` | The service, the connection and an index with documents work | `0` |
| `memory-ready` | The service, the connection and memory work. There are no documents to search yet | `0` |
| `partial` | Something was skipped, text of your own was kept, or the GPU isn't set up. Follow the step it names | `4` |
| `failed` | A required step or check failed | `1` |

If you stop the selection, setup exits `130`. If you decline the changes, it exits `1` and
changes nothing.

A written file does not prove that an agent app loaded it. Open a new session in the app
and check its Daecore connection.

## Edited agent app files

Daecore looks after everything inside its markers. Setup and update put its text back
there, so keep your own instructions and settings outside the markers. If text of your own
stands where Daecore's entry belongs, `daecore setup` keeps yours and reports that app as
unfinished.

| Command | What happens to text of your own in that place |
|---|---|
| `daecore setup` | Stays. The app is reported as unfinished |
| `daecore setup --refresh-templates` | You see each difference, and can accept it, decline it, accept the rest or quit |
| `daecore setup --refresh-templates --yes` | Replaced, as if you accepted all. No copy is kept, so save your changes first |
| `daecore update` | Replaced without asking, in the apps that are already connected |

Other instructions, MCP servers and hooks stay as they are. Settings for Daecore belong in
[the settings file](../configuring.md).

See [managed files](../integrations/README.md#managed-files) and the page of each agent
app for the exact paths and markers.

## Workspace changes and previews

Before `daecore add` indexes a new workspace, it lists files you may want to leave out,
with the ignore lines that would do it and how many files each line covers. It suggests a
line for a whole folder only when every file in it is on the list. Choose:

- `s` to save these lines in the settings of the workspace and index the rest;
- `y` to index everything;
- `n` to change nothing.

With `--yes`, it indexes everything. PDF, Word, PowerPoint and HTML files are compared only
for exact copies at this point. Once they are indexed, `daecore sources --review` shows the
[other suggestions](../architecture/discovery.md#files-the-review-suggests) too.

`daecore remove` names the workspace and asks for approval. Your files, saved memory and
connected agent memory stay.

`add`, `remove`, `forget` and `memory restore` support `--dry-run`, and refuse
it combined with `--yes`.

- A preview approves nothing.
- A preview changes no content. It can create empty helper files beside a database, and
  the preview of a restore uses temporary files.
- When you run the command, it checks everything again.

[Erasing memory](../erasure.md) asks first and then waits 24 hours, in which you can undo
the request. Neither a saved filter nor a successful preview approves it.

## Source connections

To sync agent memory, connect its source. Use the exact reference that
`daecore sources -v` prints. `daecore sync connect` and `daecore sync disconnect` support
`--dry-run`, and otherwise show what they would do and ask for approval. In a script, add
`--yes`, also with `--json`. To connect a source:

```bash
daecore sync connect SOURCE --yes --json
```

To disconnect one:

```bash
daecore sync disconnect SOURCE --yes --json
```

`--json` chooses the output format and approves nothing. Disconnecting removes that agent
memory from Daecore and leaves the original files as they are. See
[agent memory sync](../agent-memory.md#agent-memory-sync).

## Corrections and moves

- **`daecore memory correct`** shows the current text and asks before it applies
  the correction. Unattended use needs `--yes`, also with `--json`.
- **`daecore relocate PATH`** asks before it [moves Daecore's folder](../moving.md#moving-daecores-folder-on-the-same-device).
  It supports `--dry-run`, and unattended use needs `--yes`.
- **`daecore memory export`** and **`daecore memory import`** always ask in an
  interactive terminal, so they have no `--yes`. See [moving memories](../moving.md).

## Uninstall and purge

`daecore uninstall` asks for a yes or no, and takes `--yes` in a script. It removes
Daecore and keeps an encrypted copy of your memory. With `--purge`, that copy and its key
go too, so you must type the word `PURGE`. Read
[what uninstall removes](../install.md#uninstalling) first, then preview the purge:

```bash
daecore uninstall --purge --dry-run
```

The preview changes nothing. To purge interactively, run the command without
`--dry-run`; it asks you to type the confirmation:

```bash
daecore uninstall --purge
```

In a terminal, `--confirm-purge` alone does not replace the typed word.

> [!CAUTION]
> The command below erases the encrypted copy of your memory and its key without
> asking. Run it only from a script you have read.

```bash
daecore uninstall --purge --yes --confirm-purge PURGE
```

A script needs both options and the exact word. If one is missing or wrong, Daecore
refuses and removes nothing.

Uninstall stops the service before it changes any file.

- While it runs and afterwards, an agent app can't start Daecore again. Run
  `daecore setup` to install it again.
- After an interruption, follow the step that `daecore status` or `daecore doctor` names.
  Don't delete its journal or the lock by hand.

## Scripts and results

Check the process exit code as well as the output.

- A wrong argument gives a usage error, also with `--json`.
- A command that needs approval and has no terminal to ask on changes nothing and fails.
  Its message names `--yes`, such as
  `no terminal to ask on; pass --yes to approve without asking`.
- If a command is interrupted after it started, it can report `outcome_unknown: true` with
  an error, because it can't say whether something changed. Check the result before you
  run it again.
- A command prints one JSON document, never two.
