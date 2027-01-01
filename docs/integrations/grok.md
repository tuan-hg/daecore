# Grok Build

This guide covers what `daecore setup` changes in Grok Build, how the
instructions reach it, how to check the connection and how to remove it.
[Connecting agents](README.md) covers what every agent shares: the instructions,
tool discovery and managed files. Grok Build is the new name of Cursor.

## Connect

> [!IMPORTANT]
> The desktop app's instruction hook runs with `node`, so Node.js must be
> available to the process that launches Grok Build.

```bash
daecore setup --host grok
```

1. Start a new Grok Build session, so it loads the hook and the connection.
2. Ask the agent to call Daecore's `health` tool. It should report `healthy`,
   or name the checks that are unavailable.
3. Run the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
   to confirm that a fresh session recalls a saved memory.

Tool calls remain subject to Grok Build's own policy.

## What setup writes

| File | What setup adds |
|---|---|
| `~/.cursor/hooks/daecore-continuity.js` | A script that gives the desktop app the shared instructions |
| `~/.cursor/hooks.json` | A `sessionStart` entry that runs the script |
| `~/.cursor/rules/daecore-continuity.md` | A rule that gives the terminal app the shared instructions |
| `~/.cursor/mcp.json` | The `mcpServers.daecore` connection |

Grok Build still reads these files from `~/.cursor`, the folder it kept from
before its rename.

## How the instructions reach Grok Build

At the start of each session in the desktop app, the hook passes the
[shared instructions](README.md#shared-instructions) to Grok Build through
its `additional_context` output. Grok Build adds them to the model's context
rather than showing them as a message.

The script holds static text written by setup. It reads its input without using
the session's content, starts no Daecore process and makes no search or network
request.

The terminal app, `grok`, runs the hook too but discards what a session-start
hook prints, so it reads the instructions from Daecore's rule file instead. It
loads that file in every session, and reads `mcp.json`, through its Cursor
compatibility settings: the `rules` and `mcps` entries under `[compat.cursor]`
in `~/.grok/config.toml`. Both are on by default. The desktop app reads only
`.mdc` rules, so it ignores this file. When Claude Code is connected as well,
the terminal app also loads Claude Code's copy of the instructions.

## Grok Build's own memory

Grok Build's desktop app documents no memory of its own. Its terminal app has an
experimental memory, off by default, kept as Markdown files under `~/.grok/`;
Daecore does not sync it. A connected Grok Build agent can save to Daecore
directly.

## Troubleshooting

- **The instructions are absent.** In the desktop app, check Daecore's
  `sessionStart` entry in `hooks.json`, and whether `node` is available to the
  process launching Grok Build. In the terminal app, run `grok inspect`, which
  lists each rules file it loaded, and look for `rules/daecore-continuity.md`.
- **The tools are missing.** Check `mcp.json`. The instructions and the MCP
  connection are separate, so one can work without the other.
- **Something else is wrong.** Run `daecore setup --check` in the environment
  that starts Grok Build, then review
  `daecore setup --host grok --refresh-templates`. For a connection that still
  fails, follow [connection troubleshooting](../troubleshooting.md#agent-connection).

## Remove Daecore from Grok Build

1. Remove Daecore's marked `sessionStart` entry from `hooks.json`.
2. Delete the hook script, `daecore-continuity.js`, which only Daecore uses.
3. Delete the rule, `rules/daecore-continuity.md`, which only Daecore uses.
4. Remove the `mcpServers.daecore` entry from `mcp.json`.

Keep your other hooks, rules and MCP servers. To remove Daecore itself, see
[uninstalling](../install.md#uninstalling).

## Related pages

- [Connecting agents](README.md): what every agent shares, and how setup manages
  its files.
- [Everyday use](../usage.md): how agents recall, remember and correct.
- Grok Build documentation: [MCP](https://docs.grok.com/build/agents-window/mcp),
  [hooks](https://docs.grok.com/build/agents-window/hooks) and the terminal
  app's [rules](https://docs.grok.com/build/features/project-rules).
