# Claude Code

```bash
daecore setup --host claude
```

## Files and loading

| Purpose | Default path | With `CLAUDE_CONFIG_DIR` |
|---|---|---|
| Shared Daecore instructions | `~/.claude/rules/daecore-continuity.md` | `<CLAUDE_CONFIG_DIR>/rules/daecore-continuity.md` |
| MCP registration | `~/.claude.json`, at `mcpServers.daecore` | `<CLAUDE_CONFIG_DIR>/.claude.json`, at the same key |

Claude Code loads the user rules for new sessions across your projects.
Daecore uses its dedicated rules file; it does not add a section to your
`CLAUDE.md`, change `settings.json`, or install Claude hooks.

Start a new Claude Code session after setup so it loads the connection and
instructions. See [shared instructions and capability discovery](README.md)
for what they contain. Claude Code's own tool permissions still apply.

## Troubleshooting

- If the rules or MCP server are missing, check which `CLAUDE_CONFIG_DIR` the
  process launching Claude Code uses. Run `daecore setup --check` in the same
  environment, then review `daecore setup --host claude --refresh-templates`.
- If a connected tool is deferred from the active tool list, Claude Code may
  need to discover it first through `ToolSearch`, for example
  `select:mcp__daecore__remember`. This is host tool loading, not a second setup.
- No output or recall at session start is expected. The rules provide
  instructions; they do not run searches.

For stale connections, follow [MCP troubleshooting](../troubleshooting.md#mcp-wiring).
To unwire just Claude Code, remove Daecore's marked rules section and its owned
`mcpServers.daecore` entry from the paths above, keeping other content. A rules
file containing only Daecore's section can be removed entirely.
