# OpenCode

This guide covers what `daecore setup` changes in OpenCode, which configuration
file it uses, how to check the connection and how to remove it.
[Connecting agents](README.md) covers what every agent shares: the instructions,
tool discovery and managed files.

## Connect

```bash
daecore setup --host opencode
```

1. Start a new OpenCode session, so it loads the instructions and the
   connection.
2. Ask the agent to call Daecore's `health` tool. It should report `healthy`,
   or name the checks that are unavailable.
3. Run the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
   to confirm that a fresh session recalls a saved note.

## What setup writes

| File | What setup adds |
|---|---|
| `~/.config/opencode/opencode.json`, or `opencode.jsonc` | The `mcp.daecore` connection and a reference to the instructions file |
| `~/.config/opencode/daecore-continuity.md` | The shared instructions |

Setup honors `XDG_CONFIG_HOME` and `OPENCODE_CONFIG_DIR`. Your existing
instruction references, comments, model choices and other servers stay in
place. Keeping the instructions in their own file leaves OpenCode's `AGENTS.md`
and Claude Code fallback behavior as they were. OpenCode finds the shared
`daecore-management` skill in `~/.agents/skills/`, so setup adds no skill
files here.

## One user configuration file

OpenCode merges its configuration layers, and a later layer can replace
inherited instructions or hide an existing server. So setup supports one user
configuration file:

- It refuses overlapping files, including a global file alongside a custom
  directory. Consolidate your user settings, or use the
  [manual connection guide](README.md#setup-skill-and-other-mcp-apps).
- It uses a legacy `config.json` only in OpenCode's global configuration
  directory.
- It reports an existing Daecore server under `mcp.servers` as a conflict,
  rather than silently shadowing it.

Setup writes the server directly under `mcp`, OpenCode 1's layout. OpenCode 2
documents `mcp.servers` instead and still reads the earlier layout.

## OpenCode's own memory

OpenCode's optional home memory keeps files across local sessions. Daecore
does not sync those files. A connected OpenCode agent can save memories
directly to Daecore. See [OpenCode's home memory implementation](https://github.com/anomalyco/opencode/blob/v2.5.1/packages/core/src/plugin/home-memory.ts).

## Troubleshooting

- **The connection differs between sessions.** Project settings,
  `OPENCODE_CONFIG`, inline configuration and managed policies can override the
  user configuration. OpenCode 1 shows the configuration it resolved with
  `opencode debug config`.
  Setup manages the user files only; it does not rewrite project settings or
  managed policies.
- **Something else is wrong.** Run `daecore setup --check` in the environment
  that starts OpenCode, then review
  `daecore setup --host opencode --refresh-templates`. For a connection that
  still fails, follow [connection troubleshooting](../troubleshooting.md#agent-connection).

## Remove Daecore from OpenCode

1. Remove the `mcp.daecore` entry and the instruction reference from your
   OpenCode configuration file.
2. Delete `daecore-continuity.md`.

Keep your other entries and rules. To remove Daecore itself, see
[uninstalling](../install.md#uninstalling).

## Related pages

- [Connecting agents](README.md): what every agent shares, and how setup manages
  its files.
- [Everyday use](../usage.md): how agents recall, remember and correct.
- OpenCode documentation: [configuration](https://opencode.ai/docs/config/),
  [instructions](https://opencode.ai/docs/instructions/) and
  [MCP servers](https://opencode.ai/docs/mcp-servers/).
