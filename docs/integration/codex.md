# Codex CLI integration

`daecore setup --host codex` writes one sentinel-anchored block into
`~/.codex/config.toml`. User-scope only (Codex MCP wiring lives in the
user's home, not per-project).

## Files written

```
~/.codex/
└── config.toml    # [mcp_servers.daecore] + [mcp_servers.daecore.env] + tool approval blocks
```

Codex uses the auto-spawn launcher (`scripts/daecore_mcp_launcher.py`)
so a single shared daemon serves every Codex subagent rather than
each subagent spawning its own MCP server.

## Block shape (after `daecore setup`)

```toml
# daecore-setup-template: v0.1.0 sha:aabbccdd content_hash:dead1234

# _daecore_owned: codex.mcp_servers.daecore@1
[mcp_servers.daecore]
command = 'C:\Users\You\.venvs\daecore\Scripts\python.exe'
args = ['C:\Users\You\.venvs\daecore\Lib\site-packages\daecore\scripts\daecore_mcp_launcher.py']
startup_timeout_sec = 60
tool_timeout_sec = 30

# _daecore_owned: codex.mcp_servers.daecore.env@1
[mcp_servers.daecore.env]
DAECORE_EMBED_MODEL = 'daecore/bge-base-lora'
DAECORE_LORA_ONNX_DIR = ''
DAECORE_RERANKER = 'daecore/bge-reranker-lora'
DAECORE_LORA_RERANKER_DIR = ''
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
`daecore setup` reports a planning error rather than producing a TOML
file with duplicate keys. Resolution:

1. Move the existing block to a backup name (`[mcp_servers.daecore_legacy]`).
2. Re-run `daecore setup --host codex --yes`.
3. Delete the backup once the new block validates.

## Troubleshooting

- **`KeyAlreadyPresent` planning error** — see "Handling an existing
  non-sentinel block" above.
- **Daemon never starts** — Codex calls the launcher on first MCP
  invocation. Run `daecore serve --http` once manually to confirm the
  daemon is healthy; then a Codex restart picks it up via TCP probe.
- **`InvalidUnicodeValueError` during validation** — your config has
  a Daecore block with basic-string paths instead of literal-string;
  re-run `daecore setup --host codex --upgrade` to refresh.
