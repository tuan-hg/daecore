# OpenCode

```bash
daecore setup --host opencode
```

## Files and loading

Setup adds the `mcp.daecore` server and a reference to `daecore-continuity.md`
in OpenCode's user configuration. Existing instruction references, comments,
model choices and other servers stay in place. The separate instruction file
preserves OpenCode's existing `AGENTS.md` and Claude Code fallback behavior.

| File | Purpose |
|---|---|
| `~/.config/opencode/opencode.json` or `opencode.jsonc` | MCP connection and instruction reference |
| `~/.config/opencode/daecore-continuity.md` | Managed continuity instructions |

Setup honors `XDG_CONFIG_HOME` and `OPENCODE_CONFIG_DIR`. It supports one user
configuration file and refuses overlapping files, including a global file
alongside a custom directory. OpenCode merges these layers, which can replace
inherited instructions or hide an existing server. Consolidate the user settings
or use the [manual connection guide](README.md#setup-skill-and-other-mcp-hosts).
Legacy `config.json` is supported only in OpenCode's global configuration directory.
An existing Daecore server in the alternate `mcp.servers` layout is reported
as a conflict rather than silently shadowed.

Open a fresh session and ask the agent to call Daecore's `health` tool.
The [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
then confirms that another session can recall saved information.
OpenCode can discover the shared `daecore-management` skill installed under
`~/.agents/skills/`.

Host references: [configuration](https://docs.opencode.ai/docs/config/) and
[instruction loading](https://docs.opencode.ai/docs/rules/).

## Troubleshooting and removal

Project settings, `OPENCODE_CONFIG`, inline configuration and managed policies
can override the user configuration. If the connection differs between
sessions, inspect OpenCode's resolved configuration with `opencode debug config`.
Setup manages the user files; it does not rewrite project settings or host policies.

Run `daecore setup --check` to inspect managed content, or review
`daecore setup --host opencode --refresh-templates` to refresh it.

To disconnect only OpenCode, remove the `mcp.daecore` entry, its instruction
reference, and the managed instruction file. Preserve other entries and rules.
See [full removal](../usage.md#uninstalling) to remove Daecore itself.
