# Hermes

This guide covers what `daecore setup` changes in Hermes, how to check the
connection, how to connect other profiles and how to remove it.
[Connecting agents](README.md) covers what every agent shares: the instructions,
tool discovery and managed files.

## Connect

> [!IMPORTANT]
> Start Hermes once before you run setup. Hermes creates `config.yaml` and
> `SOUL.md` itself, and setup only edits them. Setup skips a file that does not
> exist yet, reports it as waiting and finishes as incomplete. Start Hermes, then
> run setup again.

```bash
daecore setup --host hermes
```

1. Start a new Hermes session, or run `/reload mcp` in an open one.
2. Ask the agent to call Daecore's `health` tool. It should report `healthy`,
   or name the checks that are unavailable. The tools appear as
   `mcp__daecore__<tool>`.
3. Run the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
   to confirm that a fresh session recalls a saved memory.

Setup never creates either file itself, because Hermes writes its default
persona only while `SOUL.md` is missing.

## What setup writes

| File | What setup adds |
|---|---|
| `%LOCALAPPDATA%\hermes\SOUL.md` | A marked section with the shared instructions, after your own text |
| `%LOCALAPPDATA%\hermes\config.yaml` | The `mcp_servers.daecore` connection and a `_daecore_setup` record of what setup wrote |
| `%LOCALAPPDATA%\hermes\skills\daecore-management\` | The setup and diagnosis skill, because Hermes does not read the shared `~/.agents/skills/` copy |

These are in the Hermes home, which is `~/.hermes` outside Windows, or the
folder `HERMES_HOME` names. Hermes loads `SOUL.md` into every session. Setup
does not install Hermes or choose a model provider.

In `config.yaml`, setup changes only its own lines:

- Comments, key order, spacing and every other entry keep their exact bytes, and
  removal takes Daecore's lines out again.
- If the file is laid out so that an entry cannot be added without reformatting
  it, such as a document written on one line inside braces, setup stops for
  Hermes, changes nothing and points to `daecore setup --guide`; see
  [connecting by hand](#connecting-by-hand).

In `SOUL.md`, your text is kept and the section goes after a blank line. Two
things change around it:

- The file's line endings become LF.
- Hermes treats a `SOUL.md` that holds the section as your own, so a Hermes
  update no longer replaces an untouched older default persona.

Removal takes the section out and leaves the file in place, even when nothing
else is in it.

## The connection's environment

Hermes starts MCP servers with a reduced environment, so the entry carries what
the connection needs: the `daecore` command, the service port and how long to
wait for the service to start. It never names Daecore's folder: the connection
reads where that folder is recorded, so it keeps working after a
[move](../moving.md). Other `DAECORE_*` variables set in your shell do not reach
a Daecore service that Hermes starts.

## Profiles

Hermes calls each separate home an agent. Its `hermes profile` commands manage
these homes, each with its own `config.yaml` and `SOUL.md`.
Setup manages one home at a time: the default one, or the one `HERMES_HOME`
names when you run setup. A profile you create afterwards with `--clone` copies
both files and the skill, so it starts connected, but `daecore setup --check`
and `daecore update` cover only the home setup manages. Connect any other
profile [by hand](#connecting-by-hand).

## Connecting by hand

`daecore setup --guide` prints the server entry as JSON and the shared instructions.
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

> [!IMPORTANT]
> Do not add `DAECORE_HOME`. A folder named there overrides the recorded
> location, so the entry would stop working after Daecore's folder moves.

Then add the shared instructions to that home's `SOUL.md` as their own section, below
your own text. Setup does not check, refresh or remove entries written this way.

## How Hermes appears in attribution

Hermes names itself `hermes-agent` when it connects. That is the name
`daecore status` and `daecore memory health` show, and the value
`created_by.client` records. The model is recorded as the agent declares it.

## Hermes's own memory

Hermes keeps its own notes in `memories/MEMORY.md` and `memories/USER.md` and
loads them alongside Daecore. Daecore does not sync them. It also does not take
Hermes's memory-provider slot, so a provider you already use keeps working. A connected
Hermes agent can save to Daecore directly.

## Troubleshooting

- **`daecore` is not listed.** Run `hermes mcp list`. If it is missing, check
  the Hermes home above and the user profile used to launch Hermes.
- **The instructions are missing.** Open `SOUL.md` and look for the section
  between its `daecore-setup` markers.
- **Hermes cannot start the connection.** Run `hermes mcp test daecore`.
  Hermes's standard install includes MCP support, but one installed by hand
  without its `mcp` extra cannot connect any MCP server, and says so there.
- **Something else is wrong.** Run `daecore setup --check` in the environment
  that starts Hermes, then review
  `daecore setup --host hermes --refresh-templates`. For a connection that still
  fails, follow [connection troubleshooting](../troubleshooting.md#agent-connection).

## Remove Daecore from Hermes

1. Delete the marked section from `SOUL.md`.
2. Remove `mcp_servers.daecore` and `_daecore_setup` from `config.yaml`.
3. Delete `skills/daecore-management/`.

To remove Daecore itself, see [uninstalling](../install.md#uninstalling).

## Related pages

- [Connecting agents](README.md): what every agent shares, and how setup manages
  its files.
- [Everyday use](../usage.md): how agents recall, remember and correct.
- Hermes documentation covers [context files](https://hermesagent.com/docs/user-guide/features/context-files),
  [MCP configuration](https://hermesagent.com/docs/reference/mcp-config-reference)
  and [running multiple agents](https://hermesagent.com/docs/user-guide/profiles).
