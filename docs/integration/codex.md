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

Codex uses the installed `daecore-mcp` console script from the active
runtime so a single shared daemon serves every subagent rather than each
subagent launching its own MCP server. A source checkout does
not affect Codex until that checkout is installed or updated into the
local Daecore runtime.

## Block shape (after `daecore setup`)

```toml
# daecore-setup-template: v0.1.0 sha:aabbccdd content_hash:dead1234

# _daecore_owned: codex.mcp_servers.daecore@1
[mcp_servers.daecore]
command = 'C:\Users\You\.local\bin\daecore-mcp.exe'
args = []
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

Every Daecore tool block renders the same `approval_mode`, sourced from
Daecore config rather than hand-edited in this file. A direct edit inside
an owned block is overwritten the next time `daecore setup` or
`daecore update` re-renders it (`daecore update` runs setup's
force-converge on every invocation). Set the value in the recommended
user-global `~/.daecore/daecore.toml` so updates launched from any directory
preserve it:

```toml
[setup.codex]
approval_mode = "auto"   # default "approve" (Codex's own interactive default)
```

An optional workspace `./daecore.toml` overlays the global file per leaf key.
A workspace can override this value deliberately; unrelated workspace setup
keys continue to inherit the global approval mode.

Then re-run `daecore setup --host codex --refresh-templates` (or let the
next `daecore update` pick it up) to render it into every tool block:

```toml
[mcp_servers.daecore.tools.recall_risks]
approval_mode = "auto"
```

The setting applies uniformly to all four tool blocks — there is no
per-tool override. `recall_*` tools are read-only over the local corpus;
`remember` is local-only with lifecycle gating — both are safe candidates
for `auto`.

## Handling an existing non-sentinel block

If `~/.codex/config.toml` already has a hand-written `[mcp_servers.daecore]`
table without the `# _daecore_owned: codex.mcp_servers.daecore@1` comment,
`daecore setup` migrates the matching Daecore tables in place. Unrelated
MCP server entries are preserved, and the migrated Daecore tables receive
the sentinel comments required for future idempotent refreshes.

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
  `daecore doctor` includes a `host-runtime` check for this exact
  mismatch.
- **Daecore appears in `codex mcp list` but tools are absent in the
  current chat** — MCP tools are loaded when Codex starts. Re-run
  `daecore setup --host codex --refresh-templates`, confirm `codex mcp list`
  shows the installed Daecore MCP launcher, then restart Codex. On
  Windows, current launchers tolerate `OpenProcess` access denial from
  sandboxed clients as long as the daemon pidfile's interpreter and
  config still match. After reinstalling Daecore, reconnect Codex so a
  a fresh launcher can compare the daemon runtime fingerprint and replace
  an older running daemon when needed.
- **`daecore setup` refuses an editable runtime** — this is intentional
  for Codex, Claude Code, and Cursor MCP wiring. A global MCP config
  pointed at an editable/source checkout would change behavior whenever
  that checkout is edited. Install or update Daecore as a non-editable
  wheel/pipx runtime for normal use. Use `--allow-editable-runtime` only
  when deliberately developing Daecore itself.
- **`KeyAlreadyPresent` planning error** — run `daecore setup --host codex
  --yes` with the current Daecore release. Current setup migrates legacy
  Daecore tables in place; a remaining duplicate-key error means the file
  has a malformed or non-standard TOML shape that needs manual cleanup.
- **Daemon never starts** — Codex calls the launcher on first MCP
  invocation. Run `daecore serve` once manually to confirm the daemon is
  healthy — `serve` is hidden from default help because the launcher
  normally spawns it, but it stays callable by name — then a Codex restart
  picks it up via TCP probe. It binds 127.0.0.1:7424 by default; `--host`
  and `--port` override that.
- **`InvalidUnicodeValueError` during validation** — your config has
  a Daecore block with basic-string paths instead of literal-string;
  re-run `daecore setup --host codex --refresh-templates` to refresh.
