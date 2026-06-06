# Claude Code integration

`daecore setup --host claude` writes per-turn reinforcement into Claude's
hook surface plus sentinel-aware patches into `~/.claude/settings.json`
and `~/.claude/CLAUDE.md`.
The default install is user-scoped so one setup reaches every Claude
Code workspace on the machine.

## Files written

By default, hook scripts and the settings.json patch land in
**`~/.claude/`** (user-scope) so a single install reaches every
workspace. Only the derived risk-domains JSON stays project-scoped
because it's re-generated per workspace from each project's
`daecore.toml`.

```
~/.claude/                                   # user-scope
├── hooks/
│   ├── session/session-daecore-first-banner.js   # SessionStart — banner + intent table
│   ├── session/session-start-daecore-daemon.js   # SessionStart — daemon auto-spawn
│   ├── prompt/prompt-lessons-injector.js         # UserPromptSubmit — daemon-backed Reflex injection
│   ├── prompt/prompt-daecore-intent-hint.js      # legacy compatibility hint script
│   ├── stop/stop-daecore-write-nudge.js          # Stop — write nudge after busy sessions
│   ├── pre/pre-daecore-subagent-reminder.js      # PreToolUse:Agent — subagent reminder
│   └── lib/                                    # shared HTTP/outbox helpers
│       ├── daecore-client.js
│       ├── daecore-write-outbox.js
│       ├── daecore-dedup.js
│       └── daecore-telemetry.js
├── settings.json                            # 5 hook entries via sentinel patch
└── CLAUDE.md                                # Daecore instruction primer section

<project>/.claude/                           # project-scope
└── hooks/lib/daecore-risk-domains.json        # derived from daecore.toml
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
| `session-daecore-first-banner` | SessionStart | One-time banner with intent → tool table; teaches the agent what `recall_*` / `prepare_agent_context` / `remember` are. |
| `session-start-daecore-daemon` | SessionStart | Provides shared daemon liveness helpers for Claude hooks. It does not start the daemon by default; the MCP launcher owns daemon autostart so Windows hosts do not get competing background spawn paths. Set `DAECORE_DAEMON_AUTOSTART=1` only if you intentionally want the legacy SessionStart spawn path. |
| `prompt-lessons-injector` | UserPromptSubmit | Classifies the prompt by intent and `[setup.risk_domains]`, calls `prepare_agent_context` through the local daemon, filters recent/deduped chunks, and injects Daecore context inline. Research-only prompts require at least two risk-domain matches before firing; actionable and planning prompts still fire. If the daemon is unavailable or `DAECORE_REFLEX=0`, it falls back to the compact `[DAECORE HINT]` directive. |
| `prompt-daecore-intent-hint` | UserPromptSubmit | Legacy compatibility script for older settings entries. Fresh setup points UserPromptSubmit at `prompt-lessons-injector`; this script stays silent when the richer hook is installed unless `DAECORE_INTENT_HINT_FORCE=1`. |
| `stop-daecore-write-nudge` | Stop | If the session had ≥12 tool calls or ≥3 edits AND zero `remember` calls, prints a stderr nudge. It also scans the transcript for explicit `remember` tool calls that failed with `Session terminated`, queues their exact inputs in a local outbox, and flushes them through the HTTP daemon when available with `daecore-write-recovery` attribution. |
| `pre-daecore-subagent-reminder` | PreToolUse (Agent matcher) | Reminds dispatched subagents to use Daecore. Skips `Explore` / `Plan` subagents to avoid noise. |

All hooks honor `DAECORE_DISABLE=1` to globally suppress; individual
hooks honor their own opt-out env vars listed in the hook source.
Prompt-time behavior has two separate knobs: `DAECORE_REFLEX=0`
disables daemon-backed context injection while keeping the compact hint
fallback, and `DAECORE_OUTBOX=0` disables failed-write outbox recovery.
Prompt Reflex also writes a local-only trace at
`~/.claude/hooks/data/daecore-reflex-trace.jsonl` so operators can
inspect fire/suppression behavior. Set `DAECORE_HOOK_DATA_DIR` to
relocate this trace and the per-session dedup cache.

## settings.json patches

Each upsert carries a `_daecore_owned: claude.hooks.<role>@1` sentinel.
`daecore setup --upgrade` finds entries by sentinel, not by array index,
so adopter-authored hooks alongside them are never reordered.

## Refresh after editing `daecore.toml`

```bash
daecore setup --refresh-config
```

Re-derives `.claude/hooks/lib/daecore-risk-domains.json` from
`daecore.toml`'s `[setup.risk_domains]` and `[setup.injector]` blocks.
The hook reads the JSON synchronously (~0.5ms) per prompt.

## Troubleshooting

- **Banner doesn't fire on session start** — Claude Code caches hook
  manifests; restart the session after first install.
- **Reflex or hint never fires on prompts** — check that
  `daecore-risk-domains.json` exists and lists at least one keyword
  matching your prompt text. If `DAECORE_REFLEX=0`, the hook should still
  emit the compact `[DAECORE HINT]` fallback.
- **Reflex is quiet or returns no reminder** — the daemon is unavailable,
  timed out, cold, or returned no salience result. The MCP launcher is the
  default daemon autostart owner; SessionStart spawning is opt-in with
  `DAECORE_DAEMON_AUTOSTART=1`.
- **Stop nudge is too noisy** — set `DAECORE_NUDGE_MIN_TOOLS=20` (or
  higher) in your project env to raise the threshold.
