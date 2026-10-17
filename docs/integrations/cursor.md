# Cursor

```bash
daecore setup --host cursor
```

## Files and loading

| Purpose | Path |
|---|---|
| Shared instruction script | `~/.cursor/hooks/daecore-continuity.js` |
| `sessionStart` hook entry | `~/.cursor/hooks.json` |
| `mcpServers.daecore` entry | `~/.cursor/mcp.json` |

Cursor receives the [shared instructions](README.md#shared-host-instructions)
through the hook's `additional_context`. The script contains static text written
by setup. It drains its input without using session content, starts no Daecore
process and performs no retrieval or network request. Its output supplies model
context rather than a transcript message.

The hook command uses `node`. Start a new Cursor session to load the installed
hook and MCP registration. Tool execution remains subject to Cursor's policy.

## Troubleshooting and removal

If instructions are absent, inspect the Daecore `sessionStart` entry and whether
`node` is available to the process launching Cursor. If tools are missing, check
`mcp.json`; the instruction hook and MCP connection are separate.

`daecore setup --check` reports changed or stale managed files.
`daecore setup --host cursor --refresh-templates` lets you review replacements.
The [shared guide](README.md#managed-files) explains customization handling;
[MCP troubleshooting](../troubleshooting.md#mcp-wiring) covers connection failures.

To unwire only Cursor, remove Daecore's marked `sessionStart` entry, its wholly
owned hook script, and its owned MCP entry. Keep other hooks and MCP servers.
For full removal, see [uninstalling](../usage.md#uninstalling).
