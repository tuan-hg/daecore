# Claude Code

This guide covers what `daecore setup` changes in Claude Code, how to check the
connection and how to remove it. [Connecting agents](README.md) covers what
every agent shares: the instructions, tool discovery and managed files.

## Connect

```bash
daecore setup --host claude
```

1. Start a new Claude Code session, so it loads the rules and the connection.
2. Ask the agent to call Daecore's `health` tool. It should report `healthy`,
   or name the checks that are unavailable.
3. Run the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
   to confirm that a fresh session recalls a saved memory.

Claude Code's own tool permissions still apply to Daecore's tools.

## What setup writes

| File | What setup adds |
|---|---|
| `~/.claude/rules/daecore-continuity.md` | The shared instructions, which Claude Code loads in every new session across your projects |
| `~/.claude.json` | The `mcpServers.daecore` connection |
| `~/.claude/skills/daecore-management/` | The setup and diagnosis skill, which setup installs whichever agents you connect |

Claude Code saves `~/.claude.json` often while it runs. Setup holds only the
`mcpServers.daecore` entry to what you approved, so it can run while Claude Code
is open and keeps what Claude Code saved.

With `CLAUDE_CONFIG_DIR` set, setup writes all three inside that folder
instead. Setup adds no section to your `CLAUDE.md`, does not change
`settings.json` and installs no Claude hooks.

## Claude Code's own memory

Claude Code keeps notes for itself in local files. Daecore can sync them as
[agent memory](../agent-memory.md#agent-memory-sync), so that your other agents can
search them. That is separate from this connection, and setup asks for it.

## Troubleshooting

- **The rules or the server are missing.** Setup writes to the folder that
  `CLAUDE_CONFIG_DIR` names in its own environment. Check that the process
  launching Claude Code uses the same value.
- **A Daecore tool is not in the session's tool list.** Claude Code can defer a
  tool until it is discovered through `ToolSearch`, for example with
  `select:mcp__daecore__remember`. This is how Claude Code loads tools, not a
  missing setup.
- **Nothing happens at session start.** That is expected: the rules are
  instructions, and they run no search.
- **Something else is wrong.** Run `daecore setup --check` in the environment
  that starts Claude Code, then review
  `daecore setup --host claude --refresh-templates`. For a connection that still
  fails, follow [connection troubleshooting](../troubleshooting.md#agent-connection).

## Remove Daecore from Claude Code

1. Delete Daecore's marked section from the rules file, or the whole file if
   nothing else is in it.
2. Remove the `mcpServers.daecore` entry from `.claude.json`, keeping your other
   servers.
3. Delete the `skills/daecore-management/` folder. The next `daecore setup`
   writes it again.

To remove Daecore itself, see [uninstalling](../install.md#uninstalling).

## Related pages

- [Connecting agents](README.md): what every agent shares, and how setup manages
  its files.
- [Everyday use](../usage.md): how agents recall, remember and correct.
- Claude Code documentation: [MCP](https://code.claude.com/docs/en/mcp) and
  [memory and rules](https://code.claude.com/docs/en/memory).
