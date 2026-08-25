# Claude Code integration

`daecore setup --host claude` writes session and subagent boundary adapters
into Claude's hook surface plus sentinel-aware patches into
`~/.claude/settings.json` and `~/.claude/CLAUDE.md`.
The default install is user-scoped so one setup reaches every Claude
Code workspace on the machine.

## Files written

By default, hook scripts and the settings.json patch land in
**`~/.claude/`** (user-scope) so a single install reaches every
workspace.

```
~/.claude/                                   # user-scope
├── hooks/
│   ├── session/session-daecore-first-banner.js   # SessionStart — receipt + orientation capsule
│   ├── session/session-start-daecore-daemon.js   # SessionStart — daemon auto-spawn
│   └── pre/pre-daecore-subagent-reminder.js      # PreToolUse:Agent — recall-only boundary
├── settings.json                            # 3 hook entries via sentinel patch
└── CLAUDE.md                                # Daecore instruction primer section
```

For the legacy in-repo install (everything under `<project>/.claude/`),
pass `--scope project`.

### Workspace opt-out

Set `DAECORE_DISABLE=1` in a workspace env to silence the user-scope
Claude hooks for that workspace. Useful for sensitive repos or OSS
clones where Daecore framing shouldn't fire. (Cursor MDC and Codex
MCP wiring are config-only; this env doesn't affect them.)

## What each hook does

| Hook | Trigger | Behavior |
|---|---|---|
| `session-daecore-first-banner` | SessionStart | Calls the hidden context-binding bridge, reuses or creates a content-free conversation receipt, and hands Claude a bounded ephemeral orientation capsule. |
| `session-start-daecore-daemon` | SessionStart | Provides shared daemon liveness helpers for Claude hooks. It does not start the daemon by default; the MCP launcher owns daemon autostart so Windows hosts do not get competing background spawn paths. Set `DAECORE_DAEMON_AUTOSTART=1` only if you intentionally want the legacy SessionStart spawn path. |
| `pre-daecore-subagent-reminder` | PreToolUse (Agent matcher) | Gives dispatched subagents the recall-only AUP-7 boundary: targeted recall is permitted, durable findings return to the parent, and the parent remains writer of record. Claude Code does not expose enforceable per-child MCP grants, so this boundary is advisory. `Explore` and `Plan` subagents are skipped to avoid noise. |

All hooks honor `DAECORE_DISABLE=1` to globally suppress; individual
hooks honor their own opt-out env vars listed in the hook source.

Daecore does not turn prompts, edits, shell commands, command output, or
compaction events into retrieval. After the bounded SessionStart orientation,
the agent fetches task evidence explicitly through the MCP operations. Retired
relay files are not part of setup's managed inventory and no compatibility
cleanup path ships.

## settings.json patches

Each upsert carries a `_daecore_owned: claude.hooks.<role>@1` sentinel.
`daecore setup --refresh-templates` finds entries by sentinel, not by array index,
so adopter-authored hooks alongside them are never reordered.

## Troubleshooting

- **Banner doesn't fire on session start** — Claude Code caches hook
  manifests; restart the session after first install.
- **Nothing is injected at prompt time** — that is the intended behavior.
  The MCP launcher is the default daemon autostart owner; SessionStart
  spawning is opt-in with `DAECORE_DAEMON_AUTOSTART=1`.
