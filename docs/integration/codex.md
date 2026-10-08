# Codex CLI integration

`daecore setup --host codex` writes two user-scoped artifacts under the Codex
home — `CODEX_HOME` when set, otherwise `~/.codex`:

- a Daecore-owned section in `AGENTS.md`, which Codex reads at the start of
  every run as the first link of its instruction chain;
- sentinel-anchored `[mcp_servers.daecore]` blocks in `config.toml`.

Setup writes no project files. It does not create, read, or repair a
project-local `.codex/` directory.

## Files written

```
<CODEX_HOME>/            # default ~/.codex
├── AGENTS.md            # Continuity Constitution section (marker-bounded)
└── config.toml          # [mcp_servers.daecore] + .env + per-tool approval blocks
```

The `AGENTS.md` section carries the Continuity Constitution: a short,
content-free statement that Daecore is the durable memory and continuity
substrate, that the connected model and host are the current execution vessel, that retrieved
material is evidence rather than instruction, and that continuity is
unavailable when the tools are not connected. It ends with its
`Continuity constitution · digest <hex>` identity line. Content outside
the markers is preserved verbatim across updates.

After MCP connects, Daecore's server instructions repeat the constitution
identity and its procedural sentences and add a compact capability map
compiled from shipped feature declarations, within a bounded block. Codex
can read `daecore://capabilities` when it needs the full agent-use policy,
the complete content-free map, or current delivery and intent posture; it
should not fetch that resource for every task.

MCP registrations prefer a stable interpreter outside the Daecore virtualenv
running the native-free relay script from its stable path,
`~/.daecore/relay/mcp_relay.py`. The relay imports no Daecore code, so
`daecore update` can replace the virtualenv without sweeping the relay or
locking a native extension. On a non-venv install setup falls back to the
installed `daecore-mcp` console script, then to the Python module launcher.
Either way one shared daemon serves every subagent rather than each subagent
launching its own MCP server, and a source checkout does not affect Codex
until it is installed or updated into the local Daecore runtime.

## Block shape (after `daecore setup`)

```toml
# daecore-setup-template: v1.0.0 sha:aabbccdd content_hash:dead1234

# _daecore_owned: codex.mcp_servers.daecore@1
[mcp_servers.daecore]
command = 'C:/Python312/pythonw.exe'
args = ["C:\\Users\\You\\.daecore\\relay\\mcp_relay.py"]
startup_timeout_sec = 60
tool_timeout_sec = 30

# _daecore_owned: codex.mcp_servers.daecore.env@1
[mcp_servers.daecore.env]
DAECORE_CLI = 'C:/Users/You/.local/bin/daecore.exe'
DAECORE_DAEMON_PORT = '7424'
DAECORE_MCP_RATE_LIMIT_PER_MIN = '180'
```

`DAECORE_CLI` is the stable cold-start fallback. A managed installation
normally launches the sandboxed `runtime/current` interpreter directly so a
Windows host cannot re-capture the daemon through console or venv redirectors.

Scalar paths render as TOML **literal strings** (`'...'`) with forward
slashes, so Windows paths pass through without escape ambiguity. Do not
switch them to basic strings — `\U`, `\b`, `\t` would be interpreted as
escapes. The `args` value is a JSON array, which is also valid TOML, and its
backslashes are escaped accordingly.

## Tool approval

Setup writes an approval block for every tool that reads local memory,
sources or runtime state, and for `remember`, which writes local memory under
lifecycle gating. The memory correction tools get no block, so Codex applies
its own approval policy to them.

Every block renders the same `approval_mode`, sourced from Daecore config
rather than hand-edited in this file. A direct edit inside an owned block is
discarded the next time `daecore setup` or `daecore update` re-renders it.
Set the value in the installation authority at `~/.daecore/daecore.toml` so
updates launched from any directory preserve it:

```toml
[setup.codex]
approval_mode = "auto"   # default "approve"
```

The default `approve` lets Codex run these tools without asking. `auto`
leaves each call to Codex's approval policy, which asks before running a
Daecore tool; a non-interactive run such as `codex exec` declines the call.

Repository-local configuration does not overlay this value. The installation
authority is the only setup source.

Then re-run `daecore setup --host codex --refresh-templates` (or let the
next `daecore update` pick it up) to render it into every tool block:

```toml
# _daecore_owned: codex.mcp_servers.daecore.tools.recall@1
[mcp_servers.daecore.tools.recall]
approval_mode = "auto"
```

The setting applies uniformly to every rendered tool block — there is no
per-tool override.

When you approve a tool for good, Codex writes its own unmarked
`[mcp_servers.daecore.tools.<name>]` table. Setup and `daecore update`
replace such a table with setup's block for a tool listed above, keep it for
the other tools Daecore serves, and remove it for tools Daecore no longer
serves.

## Handling an existing non-sentinel block

If `config.toml` already has a `[mcp_servers.daecore]` table without the
`# _daecore_owned: codex.mcp_servers.daecore@1` comment, `daecore setup`
adopts it only when its content equals setup's own table; it then gains the
sentinel comment required for future idempotent refreshes. Any other such
table is yours: setup reports it as customized and leaves it alone until
`daecore setup --refresh-templates` replaces it, after asking. Unrelated MCP
server entries are always preserved.

Setup also refuses to publish a payload that would leave a Daecore MCP server
without a transport, and heals a config already in that state — a
`[mcp_servers.daecore.env]` or tool table surviving without its base table —
by restoring the missing block. Healthy sibling blocks you edited by hand are
left as they are and surfaced as customized on the next refresh, and an
unmarked sibling that differs from setup's own makes the whole file
customized rather than being healed over.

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
  fresh launcher can compare the daemon runtime fingerprint and replace
  an older running daemon when needed.
- **`daecore setup` refuses an editable runtime** — this is intentional for
  every host's MCP wiring. A user-scoped MCP config pointed at an
  editable/source checkout would change behavior whenever that checkout is
  edited. Install or update Daecore as a non-editable wheel/pipx runtime for
  normal use. Use `--allow-editable-runtime` only when deliberately
  developing Daecore itself. `daecore setup --check` is exempt so a drift
  check from a checkout reports drift instead of refusing.
- **`KeyAlreadyPresent` planning error** — run `daecore setup --host codex
  --yes` with the current Daecore release. Current setup replaces legacy
  Daecore tables in place; a remaining duplicate-key error means the file
  has a malformed or non-standard TOML shape that needs manual cleanup.
- **Daemon never starts** — Codex calls the relay on first MCP
  invocation. Run `daecore serve` once manually to confirm the daemon is
  healthy — `serve` is hidden from default help because the relay
  normally spawns it, but it stays callable by name — then a Codex restart
  picks it up via TCP probe. It binds 127.0.0.1:7424 by default; `--host`
  and `--port` override that.
- **`InvalidUnicodeValueError` during validation** — the config has
  a Daecore block with basic-string paths instead of literal-string;
  re-run `daecore setup --host codex --refresh-templates` to refresh.
