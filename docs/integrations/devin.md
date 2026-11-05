# Devin CLI

```bash
daecore setup --host devin
```

## Files and loading

Setup installs an always-on continuity rule and a local MCP connection. It needs
Devin CLI v3000.3 or later, which reads MCP servers from `mcp_config.json`.

| File | Purpose |
|---|---|
| `~/.devin/rules/daecore-continuity.md` | Global rule with `trigger: always_on` |
| `%APPDATA%\devin\mcp_config.json` on Windows, `$XDG_CONFIG_HOME/devin/mcp_config.json` elsewhere (default `~/.config/devin/`) | User-level `mcpServers.daecore` entry |

Setup leaves your global `AGENTS.md` alone. Devin finds the
`daecore-management` skill in the shared `~/.agents/skills/` copy, so this host
adds no skill files. Existing servers, comments and unrelated settings are
preserved. Setup does not install Devin or sign in to your account.

Devin Desktop's local agent reads the same files; setup targets the CLI and that
agent has not been qualified. Devin Cloud runs in a remote VM, so it cannot reach
this local connection.

Start a fresh CLI session and ask the agent to call Daecore's `health` tool.
Use the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
to confirm continuity across sessions or agents. Devin asks before each MCP tool
call by default. To stop asking, add `mcp__daecore__*` to `permissions.allow` in
your user `config.json`.

Host references: [rules](https://docs.devin.ai/cli/extensibility/rules),
[MCP configuration](https://docs.devin.ai/cli/extensibility/mcp/configuration)
and [configuration import](https://docs.devin.ai/cli/reference/configuration/read-config-from).

## Connections imported from other hosts

Devin imports MCP servers from other tools by default, including
`~/.claude.json`, `~/.cursor/mcp.json` and OpenCode's user configuration. If Daecore
is connected to one of those hosts, `devin mcp list` already shows `daecore` before
you run this setup.
After setup, Devin uses its own `mcp_config.json` entry and the imported one no
longer appears.

The shared instructions do not carry over: Devin imports `~/.claude/CLAUDE.md`,
not the continuity rule in `~/.claude/rules/`. Run this setup to give Devin the
instructions even when it already shows the connection.

## How Devin appears in attribution

Devin CLI's client calls itself `rmcp`, the name of the library it is built on, so
setup labels this connection `devin`. That is the name `daecore status` and
`daecore memory health` show, and the value `created_by.client` records. The model
is recorded as the agent declares it.

You can see both `devin` and `rmcp`. They are the same app reached through different
connections: `devin` is the one this setup wrote, and `rmcp` is a connection Devin
imported from another host, used before you ran this setup. Both screens say so when
the two names appear together. To find everything Devin saved, filter on both names.

Memories keep the name they were saved under, so this setup does not rename earlier
`rmcp` records. Another tool built on the same library also sends `rmcp`, so that name
alone does not prove the record came from Devin.

## Troubleshooting and removal

Use `devin rules list` to confirm `daecore-continuity` is listed as always-on, and
`devin mcp list` to see each server and the file it came from. If Daecore is
absent, check the paths above and the user profile used to launch the CLI.
Run `daecore setup --check`, then review
`daecore setup --host devin --refresh-templates` if needed.

The rule's YAML frontmatter controls loading. Removing `trigger: always_on`
can leave a readable file that the host does not activate.

To disconnect only this integration, delete the rule file and remove the
`mcpServers.daecore` entry from `mcp_config.json`. Devin keeps showing `daecore`
while another connected host's configuration remains imported; set that tool to
`false` under `read_config_from` in `config.json` to stop importing it.
See [full removal](../usage.md#uninstalling) to remove Daecore itself.
