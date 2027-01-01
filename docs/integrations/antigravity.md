# Antigravity

This guide covers what `daecore setup` changes in Antigravity, how to check
the connection and how to remove it. [Connecting agents](README.md) covers
what every agent shares: the instructions, tool discovery and managed files.

> [!NOTE]
> Daecore does not connect to Gemini CLI, which reads its tools from another file,
> `~/.gemini/settings.json`. Antigravity is Google's successor to it.

## Connect

```bash
daecore setup --host antigravity
```

1. Start a new CLI session, so it loads the rule and the connection.
2. Ask the agent to call Daecore's `health` tool. It should report `healthy`,
   or name the checks that are unavailable.
3. Run the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
   to confirm that a fresh session recalls a saved memory.

Tool approvals remain subject to Antigravity's settings. Setup does not install
Antigravity or sign in to a model provider.

## What setup writes

| File | What setup adds |
|---|---|
| `~/.gemini/config/rules/daecore-continuity.md` | The shared instructions, as a global rule with `trigger: always_on` |
| `~/.gemini/config/skills/daecore-management/` | The setup and diagnosis skill |
| `~/.gemini/config/mcp_config.json` | The `mcpServers.daecore` connection |

These files are Antigravity's shared user configuration. Using it also avoids
the CLI's automatic migration of its older customization directory. Existing
servers, comments and unrelated settings are kept.

> [!NOTE]
> Daecore is tested with the Antigravity CLI only. The app and the IDE use the same
> connection file, so removing Daecore's entry affects them too.

## Antigravity's own memory

Antigravity's `/context` command lists the Knowledge files loaded for the
session. Daecore does not sync them. A connected Antigravity agent can save to
Daecore directly. See [Antigravity's context command](https://www.antigravity.google/docs/cli/commands/context).

## Troubleshooting

- **`agy mcp list` rejects the configuration.** That command rejects comments,
  while agent sessions can load the same JSONC file. For a commented
  configuration, check the connection with an agent `health` call instead.
- **Daecore is absent.** Run `agy mcp list` to see the configured servers, then
  check the shared MCP path above and the user profile used to launch the CLI.
- **The rule is not active.** Its YAML frontmatter controls loading: without
  `trigger: always_on`, the file stays readable but Antigravity does not activate
  it.
- **Something else is wrong.** Run `daecore setup --check` in the environment
  that starts the CLI, then review
  `daecore setup --host antigravity --refresh-templates`. For a connection that
  still fails, follow [connection troubleshooting](../troubleshooting.md#agent-connection).

## Remove Daecore from Antigravity

1. Delete the rule file and the `skills/daecore-management/` folder.
2. Remove the `mcpServers.daecore` entry from `mcp_config.json`.

Keep your other servers and settings. To remove Daecore itself, see
[uninstalling](../install.md#uninstalling).

## Related pages

- [Connecting agents](README.md): what every agent shares, and how setup manages
  its files.
- [Everyday use](../usage.md): how agents recall, remember and correct.
- Antigravity documentation: [rules](https://antigravity.google/docs/rules/)
  and [MCP](https://antigravity.google/docs/mcp?tab=cli).
