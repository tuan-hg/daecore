# Cursor integration

`daecore setup --host cursor` writes one wholly-Daecore-owned MDC rule
file. Project-scope (`.cursor/rules/`); v1 does not write to
`~/.cursor/rules/`.

## Files written

By default, the rule lands in **`~/.cursor/rules/`** (user-scope)
so a single install applies to every workspace.

```
~/.cursor/
└── rules/
    └── 00-daecore-memory-layer.mdc    # always-apply rule with intent table
```

The file carries `_daecore_owned: cursor.rules.memory-layer@1` in its
YAML frontmatter so the upgrade engine identifies it without filename
matching. Other rule files in `~/.cursor/rules/` (and any project
`.cursor/rules/`) are never touched.

For the legacy in-repo install (`<project>/.cursor/rules/`), pass
`--scope project`.

## Behavior

The rule applies on every Cursor turn (`alwaysApply: true`, `globs: ["**/*"]`):

- Reminds the agent that Daecore is an augmented memory layer, not a
  passive search server.
- Lists the intent-routed `recall_*` tools and `prepare_agent_context` /
  `prepare_brief`.
- Spells out write policy + conflict handling.
- Restates the trust boundary on `<corpus-excerpt>` fences.

## Upgrade

`daecore setup --upgrade` compares the file's `content_hash:` marker
to its current on-disk hash. If they match, the file is overwritten
with the new template. If they differ (you edited it), `--upgrade`
prompts before clobbering.

To customise: edit between the section markers; `--upgrade` will
prompt rather than silently overwrite.

## Removing

```bash
rm .cursor/rules/00-daecore-memory-layer.mdc
```

The file is wholly owned by Daecore, so a clean delete is safe.
