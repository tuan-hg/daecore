# Devin

This guide covers what `daecore setup` changes in Devin, how it interacts
with connections Devin imports from other agent apps, how to check the connection and
how to remove it. [Connecting agents](README.md) covers what every agent shares:
the instructions, tool discovery and managed files.

## Connect

> [!IMPORTANT]
> Setup needs Devin CLI v3000.3 or later, which reads MCP servers from
> `mcp_config.json`.

```bash
daecore setup --host devin
```

1. Start a new CLI session, so it loads the rule and the connection.
2. Ask the agent to call Daecore's `health` tool. It should report `healthy`,
   or name the checks that are unavailable.
3. Run the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
   to confirm that a fresh session recalls a saved memory.

Devin asks before each MCP tool call by default. To stop asking, add
`mcp__daecore__*` to `permissions.allow` in your user `config.json`. Setup does
not install Devin or sign in to your account.

## What setup writes

| File | What setup adds |
|---|---|
| `~/.devin/rules/daecore-continuity.md` | The shared instructions, as a global rule with `trigger: always_on` |
| `%APPDATA%\devin\mcp_config.json` | The `mcpServers.daecore` connection |

Outside Windows, the connection is in `$XDG_CONFIG_HOME/devin/mcp_config.json`,
by default in `~/.config/devin/`. Setup leaves your global `AGENTS.md` alone, and
Devin finds the `daecore-management` skill in the shared `~/.agents/skills/`
copy, so setup adds no skill files here. Existing servers, comments and unrelated
settings are kept.

Devin Desktop's local agent reads the same files, but setup targets the CLI and
that agent has not been tested. Devin Cloud runs in a remote VM, so it cannot
reach this local connection.

## Connections imported from other agent apps

Devin imports MCP servers from other tools by default, including
`~/.claude.json`, OpenCode's user configuration and a project's
`.cursor/mcp.json`. If Daecore is connected through one of those, `devin mcp list`
already shows `daecore` before you run this setup. After setup, Devin uses its own
`mcp_config.json` entry, and the imported one no longer appears.

> [!NOTE]
> An imported connection carries no instructions: Devin imports
> `~/.claude/CLAUDE.md`, not the shared instructions in `~/.claude/rules/`. Run
> this setup to give Devin the instructions, even when it already shows the
> connection.

## How Devin appears in attribution

Devin CLI's client calls itself `rmcp`, the name of the library it is built on,
so setup labels this connection `devin`. That is the name `daecore status` and
`daecore memory health` show, and the value `created_by.client` records. The
model is recorded as the agent declares it.

You can see both `devin` and `rmcp`. They are the same app reached through
different connections: setup labels Devin's own connection `devin`. When Devin
uses a connection set up for another agent app, it can appear as `rmcp`. Both
screens say so when the two names appear together. To find everything Devin
saved, filter on both names.

Memories keep the name they were saved under, so this setup does not rename
earlier `rmcp` records. Another tool built on the same library also sends
`rmcp`, so that name alone does not prove the record came from Devin.

## Devin's own memory

Devin keeps Markdown notes in a memory drive. You can browse them under
**Customize → Memory** in Devin. Daecore does not sync this drive. A connected
Devin CLI agent can save to Daecore directly. See [Devin Memory and Dreaming](https://docs.devin.ai/product-guides/memory).

## Troubleshooting

- **Daecore is absent.** Run `devin rules list` to confirm `daecore-continuity`
  is listed as always-on, and `devin mcp list` to see each server and the file
  it came from. Then check the paths above and the user profile used to launch
  the CLI.
- **The rule is not active.** Its YAML frontmatter controls loading: without
  `trigger: always_on`, the file stays readable but Devin does not activate
  it.
- **Something else is wrong.** Run `daecore setup --check` in the environment
  that starts the CLI, then review
  `daecore setup --host devin --refresh-templates`. For a connection that still
  fails, follow [connection troubleshooting](../troubleshooting.md#agent-connection).

## Remove Daecore from Devin

1. Delete the rule file.
2. Remove the `mcpServers.daecore` entry from `mcp_config.json`.
3. If Devin still shows `daecore`, it is importing another agent app's connection.
   To stop importing it, set that tool to `false` under `read_config_from` in
   `config.json`.

To remove Daecore itself, see [uninstalling](../install.md#uninstalling).

## Related pages

- [Connecting agents](README.md): what every agent shares, and how setup manages
  its files.
- [Everyday use](../usage.md): how agents recall, remember and correct.
- Devin documentation: [rules](https://docs.devin.ai/cli/extensibility/rules),
  [MCP configuration](https://docs.devin.ai/cli/extensibility/mcp/configuration)
  and [configuration import](https://docs.devin.ai/cli/reference/configuration/read-config-from).
