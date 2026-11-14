# Codex CLI

```bash
daecore setup --host codex
```

## Files and loading

Codex's user configuration directory is `CODEX_HOME` when set, otherwise
`~/.codex`. Setup writes:

- a marked Daecore section in `AGENTS.md`, used as global instructions unless
  a nonempty `AGENTS.override.md` in the same directory takes precedence;
- Daecore's server, environment and selected tool-approval tables under
  `[mcp_servers.daecore]` in `config.toml`.

Project-local `.codex/` directories are separate and are not changed by setup.
Start a new Codex session after changing its user configuration.
[Shared instructions and connection behavior](README.md) apply here too.

## Tool approvals

Setup writes approval tables for the local read tools and `remember`.
Correction tools remain subject to Codex's own approval policy. The
`[setup.codex] approval_mode` setting controls the tables setup writes;
choose its value on [the settings page](../configuring.md#installation-wide-tables),
then run `daecore setup --host codex --refresh-templates` to apply it.

Keep persistent choices in Daecore's settings rather than editing its managed
Codex tables: setup and update put Daecore's tables back to the configured
policy whenever they differ, without a separate per-file prompt. For tools that Daecore serves but does not manage an approval table for,
Codex's own tables are preserved; tables for removed tools are removed.

A matching unmarked Daecore server table can be adopted, and a differing
unmarked one is reported for review; Daecore's own marked tables are restored.
Other MCP server entries are preserved. See
[edited host files](../reference/approvals.md#edited-host-files).

## Troubleshooting

- If Daecore's instructions are absent, check for a nonempty global
  `<CODEX_HOME>/AGENTS.override.md`. Codex uses that file instead of `AGENTS.md`;
  setup does not change the override. Resolve which global instructions you
  want Codex to load, then start a new session.
- If the server is missing, inspect `<CODEX_HOME>/config.toml` and run
  `daecore setup --check` with the same `CODEX_HOME` used to start Codex.
  A GUI launcher and a terminal can have different environments.
- If the connection exists but this session has no tools, restart Codex after
  refreshing its registration. Follow [MCP troubleshooting](../troubleshooting.md#mcp-wiring)
  if the connection still fails.
- If hand-edited Windows paths cause TOML errors, review a template refresh.
  Setup renders path values using TOML literal strings and escapes argument
  arrays for the file format.
- If setup refuses an editable runtime, use a normal uv or pipx installation for
  everyday use. The [editable-runtime explanation](../troubleshooting.md#setup-refuses-an-editable-runtime)
  covers the development-only exception.

To unwire only Codex, remove Daecore's marked section and template line from
`AGENTS.md`. In `config.toml`, remove the entire `mcp_servers.daecore` subtree,
including unmarked subtables such as `[mcp_servers.daecore.tools.*]`. Leaving
those tables without the server's transport can make Codex reject the file.
Preserve other instructions and other MCP servers.
