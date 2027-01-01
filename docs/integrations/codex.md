# Codex

This guide covers what `daecore setup` changes in Codex, how it sets tool
approvals, how to check the connection and how to remove it.
[Connecting agents](README.md) covers what every agent shares: the instructions,
tool discovery and managed files.

## Connect

```bash
daecore setup --host codex
```

1. Start a new Codex session, so it loads the instructions and the connection.
2. Ask the agent to call Daecore's `health` tool. It should report `healthy`,
   or name the checks that are unavailable.
3. Run the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
   to confirm that a fresh session recalls a saved memory.

## What setup writes

| File | What setup adds |
|---|---|
| `~/.codex/AGENTS.md` | A marked section with the shared instructions, which Codex uses as global instructions |
| `~/.codex/config.toml` | The `[mcp_servers.daecore]` server, its environment and tool-approval tables |

With `CODEX_HOME` set, both files are in that folder instead. Project-local
`.codex/` directories are separate, and setup does not change them.

The Codex CLI, its IDE extension and the ChatGPT desktop app share this connection
file. Daecore's automatic tests cover the CLI. Codex cloud tasks run on a remote
server, so they cannot reach this local connection.

> [!NOTE]
> Codex reads a nonempty `AGENTS.override.md` in the same folder instead of
> `AGENTS.md`, so Daecore's instructions do not load while one exists. Setup
> does not change the override.

## Tool approvals

Setup writes approval tables for the local read tools and `remember`.
Correction tools stay under Codex's own approval policy.

- **To change the policy,** set `[setup.codex] approval_mode` in Daecore's
  [settings file](../configuring.md#installation-wide-tables), then run
  `daecore setup --host codex --refresh-templates`.
- **Keep persistent choices in Daecore's settings,** not in its managed Codex
  tables: setup and update put those tables back to the configured policy
  whenever they differ, without a separate per-file prompt.
- **For tools Daecore serves without a managed table,** Codex's own tables are
  kept. Tables for removed tools are removed.

If `config.toml` already has a table for Daecore without its markers, setup takes it
over when it matches, and reports it when it differs. Daecore's own marked tables are
put back, and other MCP server entries are kept. See [edited agent app files](../reference/approvals.md#edited-agent-app-files).

## Codex's own memory

Once its memories are turned on, Codex keeps notes for itself in local files. Daecore
can sync them as [agent memory](../agent-memory.md#agent-memory-sync), so that your other
agents can search them. That is separate from this connection, and setup asks for it.

## Troubleshooting

- **Daecore's instructions are absent.** Check for a nonempty
  `AGENTS.override.md` beside `AGENTS.md`. Decide which global instructions you
  want Codex to load, then start a new session.
- **The server is missing.** Inspect `config.toml`, and run
  `daecore setup --check` with the same `CODEX_HOME` used to start Codex. A GUI
  launcher and a terminal can have different environments.
- **The connection exists, but this session has no tools.** Restart Codex after
  refreshing its registration.
- **Hand-edited Windows paths cause TOML errors.** Review a template refresh.
  Setup writes path values as TOML literal strings and escapes argument arrays
  for the file format.
- **Setup refuses an editable runtime.** Use a normal uv or pipx installation
  for everyday use. The
  [editable-runtime explanation](../troubleshooting.md#setup-refuses-an-editable-runtime)
  covers the development-only exception.
- **Something else is wrong.** Run `daecore setup --check` in the environment
  that starts Codex, then review
  `daecore setup --host codex --refresh-templates`. For a connection that still
  fails, follow [connection troubleshooting](../troubleshooting.md#agent-connection).

## Remove Daecore from Codex

1. Delete Daecore's marked section and its template line from `AGENTS.md`.
2. In `config.toml`, remove the whole `mcp_servers.daecore` subtree, including
   unmarked subtables such as `[mcp_servers.daecore.tools.*]`.

> [!WARNING]
> Tables left behind without the server's transport can make Codex reject
> `config.toml`.

Keep your other instructions and MCP servers. To remove Daecore itself, see
[uninstalling](../install.md#uninstalling).

## Related pages

- [Connecting agents](README.md): what every agent shares, and how setup manages
  its files.
- [Everyday use](../usage.md): how agents recall, remember and correct.
- [Settings](../configuring.md#installation-wide-tables): the Codex approval
  policy.
- Codex documentation: [MCP](https://learn.chatgpt.com/docs/extend/mcp?surface=cli),
  [AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md) and
  [memories](https://learn.chatgpt.com/docs/customization/memories).
