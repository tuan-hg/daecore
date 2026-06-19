# Cursor integration

`daecore setup --host cursor` writes both Cursor surfaces Daecore needs:
the always-apply MDC rule and the MCP server registration.

## Files written

By default, both files land under **`~/.cursor/`** (user-scope) so a
single install applies to every workspace.

```
~/.cursor/
├── mcp.json                            # mcpServers.daecore
└── rules/
    └── 00-daecore-memory-layer.mdc    # always-apply rule with intent table
```

The file carries `_daecore_owned: cursor.rules.memory-layer@1` in its
YAML frontmatter so the refresh engine identifies it without filename
matching. Other rule files in `~/.cursor/rules/` (and any project
`.cursor/rules/`) are never touched.

For the legacy in-repo install (`<project>/.cursor/rules/`), pass
`--scope project`; setup then writes `<project>/.cursor/mcp.json` too.

If a project already has `.cursor/mcp.json` with a Daecore server block,
the default user-scope setup repairs that project-local shadow as well.
That prevents a stale project config from hiding the healthy user-scope
MCP entry.

## Behavior

The rule applies on every Cursor turn (`alwaysApply: true`, `globs: ["**/*"]`):

- Reminds the agent that Daecore is an augmented memory layer, not a
  passive search server.
- Lists the intent-routed `recall_*` tools and `brief`.
- Spells out write policy + conflict handling.
- Restates the trust boundary on `<corpus-excerpt>` fences.

## Refresh Templates

`daecore setup --refresh-templates` compares the rule file's `content_hash:`
marker and the MCP JSON setup hashes to their current on-disk state. If
they match, the files are refreshed from the current templates. If they
differ (you edited them), `--refresh-templates` prompts before clobbering.

To customise: edit between the section markers; `--refresh-templates` will
prompt rather than silently overwrite.

## Removing

```bash
daecore uninstall --scope user
```

The uninstall command removes only sentinel-owned Daecore entries and
preserves sibling Cursor MCP servers.
