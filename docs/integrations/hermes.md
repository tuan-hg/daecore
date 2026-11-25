# Hermes Agent

```bash
daecore setup --host hermes
```

Start Hermes once before you run setup. Hermes creates `config.yaml` and
`SOUL.md` itself, and setup only edits them. It never creates either file,
because Hermes writes its default persona only while `SOUL.md` is missing. Until
both files exist, setup reports them as waiting, changes nothing for Hermes and
finishes as incomplete.

## Files and loading

Setup adds a continuity section to the file Hermes loads into every session, a
local MCP connection and a copy of the setup skill.

| File | What setup adds |
|---|---|
| `SOUL.md` | A marked continuity section after your own text |
| `config.yaml` | The `mcp_servers.daecore` entry and a `_daecore_setup` record of what setup wrote |
| `skills/daecore-management/` | The setup and diagnosis skill; Hermes does not read the shared `~/.agents/skills/` copy |

These sit in the Hermes home: `%LOCALAPPDATA%\hermes` on Windows and `~/.hermes`
elsewhere, or the folder `HERMES_HOME` names. Setup does not install Hermes or
choose a model provider.

In `config.yaml`, setup changes only its own lines. Comments, key order, spacing
and every other entry keep their exact bytes, and removal takes those lines out
again. If the file is laid out so that an entry cannot be added without
reformatting it, such as a document written on one line inside braces, setup
stops for Hermes, changes nothing and points to `daecore setup --guide`; see
[connecting by hand](#connecting-by-hand).

In `SOUL.md`, your text is kept and the section is added after a blank line. Two
things change around it: the file's line endings become LF, and Hermes treats a
`SOUL.md` that holds the section as your own, so a Hermes update no longer
replaces an untouched older default persona. Removal takes the section out and
leaves the file in place, even when nothing else is in it.

Hermes starts MCP servers with a reduced environment, so the entry carries what
the connection needs: the `daecore` command, the service port and how long to
wait for the service to start. It never names Daecore's folder: the connection
reads where that folder is recorded, so it keeps working after a
[move](../moving.md). Other `DAECORE_*` variables set in your shell do not reach
a Daecore service that Hermes starts.

Start a new Hermes session, or run `/reload-mcp` in an open one, and ask the
agent to call Daecore's `health` tool. The tools appear as
`mcp__daecore__<tool>`. Use the
[first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
to confirm continuity across sessions or agents.

Host references: [context files](https://hermes-agent.nousresearch.com/docs/user-guide/features/context-files),
[MCP configuration](https://hermes-agent.nousresearch.com/docs/reference/mcp-config-reference)
and [profiles](https://hermes-agent.nousresearch.com/docs/user-guide/profiles).

## Profiles

Each Hermes profile is a separate home with its own `config.yaml` and `SOUL.md`.
Setup manages one home at a time: the default one, or the one `HERMES_HOME`
names when you run setup. A profile you create afterwards with `--clone` copies
both files and the skill, so it starts connected, but `daecore setup --check`
and `daecore update` cover only the home setup manages. Connect any other
profile [by hand](#connecting-by-hand).

## Connecting by hand

`daecore setup --guide` prints the server entry as JSON and the continuity text.
In a Hermes home, write the same command, arguments and `env` values into
`config.yaml` in Hermes's layout:

```yaml
mcp_servers:
  daecore:
    command: "COMMAND"
    args:
      - "ARGUMENT"
    env:
      DAECORE_CLI: "DAECORE-COMMAND"
      DAECORE_DAEMON_PORT: "PORT"
```

Do not add `DAECORE_HOME`: a folder named there overrides the recorded location,
so the entry would stop working after Daecore's folder moves. Then add the
continuity text to that home's `SOUL.md` as its own section, below your own
text. Setup does not check, refresh or remove entries written this way.

## Hermes's own memory

Hermes keeps its own notes in `memories/MEMORY.md` and `memories/USER.md` and
loads them alongside Daecore. Daecore does not import them, and it does not take
Hermes's memory-provider slot, so a provider you already use keeps working.

## How Hermes appears in attribution

Hermes names itself `hermes-agent` when it connects. That is the name
`daecore status` and `daecore memory health` show, and the value
`created_by.client` records. The model is recorded as the agent declares it.

## Troubleshooting and removal

Use `hermes mcp list` to confirm `daecore` is listed, and open `SOUL.md` to see
the section between its `daecore-setup` markers. `hermes mcp test daecore` shows
whether Hermes can start the connection; a Hermes installed without its `mcp`
extra cannot connect any MCP server and says so there. If either is missing, check the
Hermes home above and the user profile used to launch Hermes. Run
`daecore setup --check`, then review
`daecore setup --host hermes --refresh-templates` if needed.

To disconnect only this integration, delete the marked section from `SOUL.md`,
remove `mcp_servers.daecore` and `_daecore_setup` from `config.yaml`, and delete
`skills/daecore-management/`. See [full removal](../usage.md#uninstalling) to
remove Daecore itself.
