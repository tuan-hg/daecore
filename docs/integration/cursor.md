# Cursor integration

`daecore setup --host cursor` writes the two user-scoped Cursor surfaces
Daecore needs: a `sessionStart` continuity hook and the MCP server
registration. One setup applies to every Cursor workspace on the machine;
setup writes no project files.

## Files written

```
~/.cursor/
├── hooks/
│   └── daecore-continuity.js   # wholly owned; emits the Constitution
├── hooks.json                  # hooks.sessionStart entry (sentinel patch)
└── mcp.json                    # mcpServers.daecore (sentinel patch)
```

Cursor documents no user-scoped instruction file, so the `sessionStart` hook's
`additional_context` is its one contract-backed, user-scoped, model-visible
channel. That is the only reason a hook exists here.

## How the hook works

The owned script is **static**. The Continuity Constitution text is baked into
it at install time and emitted verbatim as `additional_context`:

- It spawns no Daecore process and starts no daemon.
- It performs no retrieval and reads nothing from the session payload (it
  drains stdin without buffering so an unread pipe cannot block Cursor).
- It prints nothing to the transcript — `additional_context` reaches the
  model, not the terminal.
- It needs no CLI, no network, and stays truthful whether or not the Daecore
  MCP server is connected.

The script carries `_daecore_owned: cursor.hooks.continuity@1` on its first
line, and the `hooks.json` entry carries the same sentinel, so the refresh and
uninstall engines identify both without filename matching. Other hooks and
other MCP servers in those files are never touched.

Evidence reaches Cursor only when the agent calls a Daecore MCP recall tool
for a real task.

After MCP connects, Daecore's server instructions repeat the constitution
identity and its procedural sentences and add a compact capability map
compiled from shipped feature declarations, within a bounded block. Cursor
can read `daecore://capabilities` when it needs the full agent-use policy,
the complete content-free map, or current delivery and intent posture; it
should not fetch that resource for every task.

## Refreshing

`daecore setup --refresh-templates` compares the hook script's owned content
and the JSON entries' setup hashes against their current on-disk state. If
they match the recorded install, the files are refreshed from the current
templates. If they differ — you edited them — the refresh prompts with a diff
before replacing anything.

## Removing

```bash
daecore uninstall
```

This removes the whole installation, including the sentinel-owned Daecore hook script and entries, and
preserves sibling Cursor hooks and MCP servers.
