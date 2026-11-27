# Cursor

This guide covers what `daecore setup` changes in Cursor, how the instructions
reach it, how to check the connection and how to remove it.
[Connecting agents](README.md) covers what every agent shares: the instructions,
tool discovery and managed files.

## Connect

> [!IMPORTANT]
> The instruction hook runs with `node`, so Node.js must be available to the
> process that launches Cursor.

```bash
daecore setup --host cursor
```

1. Start a new Cursor session, so it loads the hook and the connection.
2. Ask the agent to call Daecore's `health` tool. It should report `healthy`,
   or name the checks that are unavailable.
3. Run the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
   to confirm that a fresh session recalls a saved note.

Tool calls remain subject to Cursor's own policy.

## What setup writes

| File | What setup adds |
|---|---|
| `~/.cursor/hooks/daecore-continuity.js` | A script that gives Cursor the shared instructions |
| `~/.cursor/hooks.json` | A `sessionStart` entry that runs the script |
| `~/.cursor/mcp.json` | The `mcpServers.daecore` connection |

## How the instructions reach Cursor

At the start of each session, the hook passes the
[shared instructions](README.md#shared-host-instructions) to Cursor through its
`additional_context` output. Cursor adds them to the model's context rather
than showing them as a message.

The script holds static text written by setup. It reads its input without using
the session's content, starts no Daecore process and makes no search or network
request.

## Cursor's own memory

Cursor keeps its memory on Cursor's servers, with no local copy, so Daecore
cannot sync it. Agents in Cursor can still save to Daecore directly.

## Troubleshooting

- **The instructions are absent.** Check Daecore's `sessionStart` entry in
  `hooks.json`, and whether `node` is available to the process launching Cursor.
- **The tools are missing.** Check `mcp.json`. The instruction hook and the MCP
  connection are separate, so one can work without the other.
- **Something else is wrong.** Run `daecore setup --check` in the environment
  that starts Cursor, then review
  `daecore setup --host cursor --refresh-templates`. For a connection that still
  fails, follow [MCP troubleshooting](../troubleshooting.md#mcp-wiring).

## Remove Daecore from Cursor

1. Remove Daecore's marked `sessionStart` entry from `hooks.json`.
2. Delete the hook script, `daecore-continuity.js`, which only Daecore uses.
3. Remove the `mcpServers.daecore` entry from `mcp.json`.

Keep your other hooks and MCP servers. To remove Daecore itself, see
[uninstalling](../usage.md#uninstalling).

## Related pages

- [Connecting agents](README.md): what every agent shares, and how setup manages
  its files.
- [Everyday use](../usage.md): saving, searching, documents and updates.
- Cursor documentation: [MCP](https://cursor.com/docs/mcp) and
  [hooks](https://cursor.com/docs/hooks).
