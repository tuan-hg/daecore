# Codex CLI integration

`daecore setup --host codex` writes one sentinel-anchored block into
`~/.codex/config.toml`. That user-scope file is the normal install
target.

If the current workspace already has a project-local `.codex/config.toml`
that mentions Daecore, setup repairs that existing project-local entry
too. This prevents a stale workspace block from shadowing the healthy
user-scope install. Setup does not create project-local Codex config from
scratch.

## Files written

```
~/.codex/
└── config.toml    # [mcp_servers.daecore] + [mcp_servers.daecore.env] + tool approval blocks
```

Optional shadow repair:

```
<workspace>/.codex/config.toml    # only touched when it already contains a Daecore block
```

Codex uses the installed auto-spawn launcher module
(`python -m daecore.scripts.mcp_launcher`) so a single shared daemon
serves every Codex subagent rather than each subagent spawning its own
MCP server. On Windows, setup renders `pythonw.exe` when available so
the long-lived stdio bridge does not open a visible console window.

## Block shape (after `daecore setup`)

```toml
# daecore-setup-template: v0.1.0 sha:aabbccdd content_hash:dead1234

# _daecore_owned: codex.mcp_servers.daecore@1
[mcp_servers.daecore]
command = 'C:\Users\You\.venvs\daecore\Scripts\pythonw.exe'
args = ['-m', 'daecore.scripts.mcp_launcher']
startup_timeout_sec = 60
tool_timeout_sec = 30

# _daecore_owned: codex.mcp_servers.daecore.env@1
[mcp_servers.daecore.env]
DAECORE_CONFIG = '/absolute/path/to/your/repo/daecore.toml'
DAECORE_DAEMON_PORT = '7424'
```

Paths use TOML **literal strings** (`'...'`) rather than basic strings
(`"..."`) so Windows backslashes pass through verbatim. Do not switch
to basic strings — `\U`, `\b`, `\t` would be interpreted as escapes.

## Tool approval

Setup writes every tool block at `approval_mode = "approve"` (Codex's
default). Flip to `"auto"` per-tool once you trust the surface:

```toml
[mcp_servers.daecore.tools.recall_lessons]
approval_mode = "auto"
```

`recall_*` tools are read-only over the local corpus; `remember`
is local-only with lifecycle gating — both are safe candidates for
`auto`.

## Handling an existing non-sentinel block

If `~/.codex/config.toml` already has a hand-written `[mcp_servers.daecore]`
table without the `# _daecore_owned: codex.mcp_servers.daecore@1` comment,
`daecore setup` upgrades the matching Daecore tables in place. Unrelated
MCP server entries are preserved, and the upgraded Daecore tables receive
the sentinel comments required for future idempotent upgrades.

This repair covers older setup output and hand-written Daecore examples
that used the right table name but did not yet carry ownership markers.
It does not rename or remove unrelated MCP servers.

## Troubleshooting

- **`codex mcp list` says no MCP servers after setup** — check the
  environment that launches Codex. Some Windows shells and GUI launchers
  do not resolve the same Codex home unless `CODEX_HOME` is set. Run:

  ```powershell
  $env:CODEX_HOME="$HOME\.codex"
  codex mcp list
  ```

  If Daecore appears only with `CODEX_HOME` set, persist that environment
  variable in the launcher/shell that starts Codex and restart Codex.
  `daecore doctor` includes a `codex-cli-config-home` check for this
  exact mismatch.
- **Daecore appears in `codex mcp list` but tools are absent in the
  current chat** — MCP tools are loaded when Codex starts. Re-run
  `daecore setup --host codex --upgrade`, confirm `codex mcp list`
  shows the Daecore module launcher, then restart Codex. On
  Windows, current launchers tolerate `OpenProcess` access denial from
  sandboxed clients as long as the daemon pidfile's interpreter and
  config still match. After reinstalling Daecore, reconnect Codex so a
  fresh launcher can compare the daemon runtime fingerprint and replace
  an older running daemon when needed.
- **`daecore setup` refuses an editable runtime** — this is intentional
  for Codex, Claude Code, and Cursor MCP wiring. A global MCP config
  pointed at an editable/source checkout would change behavior whenever
  that checkout is edited. Install or upgrade Daecore as a non-editable
  wheel/pipx runtime for normal use. Use `--allow-editable-runtime` only
  when deliberately developing Daecore itself.
- **`KeyAlreadyPresent` planning error** — run `daecore setup --host codex
  --yes` with the current Daecore release. Current setup upgrades legacy
  Daecore tables in place; a remaining duplicate-key error means the file
  has a malformed or non-standard TOML shape that needs manual cleanup.
- **Daemon never starts** — Codex calls the launcher on first MCP
  invocation. Run `daecore serve --http` once manually to confirm the
  daemon is healthy; then a Codex restart picks it up via TCP probe.
- **`InvalidUnicodeValueError` during validation** — your config has
  a Daecore block with basic-string paths instead of literal-string;
  re-run `daecore setup --host codex --upgrade` to refresh.
