# Antigravity CLI

```bash
daecore setup --host antigravity
```

## Files and loading

Setup installs an always-on continuity rule for the CLI, its management skill,
and a local MCP connection.

| File | Purpose |
|---|---|
| `~/.gemini/config/rules/daecore-continuity.md` | Global rule with `trigger: always_on` |
| `~/.gemini/config/skills/daecore-management/` | Connection and maintenance guidance |
| `~/.gemini/config/mcp_config.json` | Shared user-level `mcpServers.daecore` entry |

These files use Antigravity's shared user configuration. Setup targets the CLI;
loading in the editor or desktop app has not been qualified. The shared path
also avoids the CLI's automatic migration of its older customization directory.
Existing servers, comments and unrelated settings
are preserved. Setup does not install Antigravity or sign in to a model provider.

Start a fresh CLI session and ask the agent to call Daecore's `health` tool.
Use the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
to confirm continuity across sessions or agents. Tool approvals remain subject
to Antigravity's settings.

Host references: [global rules](https://www.antigravity.google/docs/rules/) and
[CLI MCP configuration](https://www.antigravity.google/docs/cli/mcp/).

## Troubleshooting and removal

Use `agy mcp list` to inspect configured servers. In CLI 1.3.5, that command
rejects comments even though agent sessions load the same JSONC file correctly.
For a commented configuration, verify the connection with an agent `health`
call instead. If Daecore is absent, check the shared MCP path above and the
user profile used to launch the CLI.
Run `daecore setup --check`, then review
`daecore setup --host antigravity --refresh-templates` if needed.

The rule's YAML frontmatter controls loading. Removing `trigger: always_on`
can leave a readable file that the host does not activate.

To disconnect only this integration, remove the owned rule and skill files
and the `mcpServers.daecore` entry from the shared MCP configuration. Removing
these shared files also affects other Antigravity surfaces that read them.
See [full removal](../usage.md#uninstalling) to remove Daecore itself.
