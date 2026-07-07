# Claude Code integration

`daecore setup --host claude` writes per-turn reinforcement into Claude's
hook surface plus sentinel-aware patches into `~/.claude/settings.json`
and `~/.claude/CLAUDE.md`.
The default install is user-scoped so one setup reaches every Claude
Code workspace on the machine.

## Files written

By default, hook scripts and the settings.json patch land in
**`~/.claude/`** (user-scope) so a single install reaches every
workspace.

```
~/.claude/                                   # user-scope
├── hooks/
│   ├── session/session-daecore-first-banner.js   # SessionStart — banner + intent table
│   ├── session/session-start-daecore-daemon.js   # SessionStart — daemon auto-spawn
│   ├── prompt/prompt-salience-relay.js            # UserPromptSubmit — salience relay
│   ├── post/post-tooluse-salience-relay.js        # PostToolUse — tool-anchored salience relay
│   ├── stop/stop-daecore-write-nudge.js          # Stop — write nudge after busy sessions
│   ├── pre/pre-daecore-subagent-reminder.js      # PreToolUse:Agent — subagent reminder
│   ├── precompact/precompact-salience-budget-reset.js  # PreCompact — reset salience budget
│   └── lib/                                    # shared HTTP/outbox helpers
│       ├── daecore-client.js
│       ├── daecore-write-outbox.js
│       ├── daecore-dedup.js
│       └── daecore-telemetry.js
├── settings.json                            # 7 hook entries via sentinel patch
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
| `session-daecore-first-banner` | SessionStart | One-time banner with intent → tool table; teaches the agent what `recall_*` / `brief` / `remember` are. |
| `session-start-daecore-daemon` | SessionStart | Provides shared daemon liveness helpers for Claude hooks. It does not start the daemon by default; the MCP launcher owns daemon autostart so Windows hosts do not get competing background spawn paths. Set `DAECORE_DAEMON_AUTOSTART=1` only if you intentionally want the legacy SessionStart spawn path. |
| `prompt-salience-relay` | UserPromptSubmit | Relays each prompt to the daemon's `/salience/evaluate` endpoint and injects the pre-rendered `<system-reminder>` when salience fires. No client-side keyword classification. When the daemon is unavailable or `DAECORE_SALIENCE_ENABLED=0`, the hook emits nothing (day-0 quiet). |
| `post-tooluse-salience-relay` | PostToolUse (Edit/Write/MultiEdit/Bash/PowerShell/TodoWrite) | Tool-anchored sibling of the prompt relay: after a matched tool runs, relays a situation composed from the tool event (touched file/command digest) to the same `/salience/evaluate` endpoint, so the agent gets a relevant trap/decision/lesson for what it just did. Shares the per-session token budget and dedup with the prompt path, does no client-side classification, and is warm-daemon-only (a cold/down daemon yields nothing — it never spawns one). |
| `stop-daecore-write-nudge` | Stop | If the session had ≥12 tool calls or ≥3 edits AND zero `remember` calls, prints a stderr nudge. It also scans the transcript for explicit `remember` tool calls that failed with `Session terminated`, queues their exact inputs in a local outbox, and flushes them through the HTTP daemon when available with `daecore-write-recovery` attribution. |
| `pre-daecore-subagent-reminder` | PreToolUse (Agent matcher) | Reminds dispatched subagents to use Daecore. Skips `Explore` / `Plan` subagents to avoid noise. |
| `precompact-salience-budget-reset` | PreCompact | Resets the per-session salience advisory-token budget so the pre-attentive reminder allowance starts fresh after a context compaction. |

All hooks honor `DAECORE_DISABLE=1` to globally suppress; individual
hooks honor their own opt-out env vars listed in the hook source.
Prompt-time behavior has two separate knobs: `DAECORE_SALIENCE_ENABLED=0`
disables daemon-backed salience relay injection, and `DAECORE_OUTBOX=0`
disables failed-write outbox recovery.
The salience relay also writes a local-only trace at
`~/.claude/hooks/data/daecore-reflex-trace.jsonl` so operators can
inspect fire/suppression behavior. Set `DAECORE_HOOK_DATA_DIR` to
relocate this trace and the per-session dedup cache.

## settings.json patches

Each upsert carries a `_daecore_owned: claude.hooks.<role>@1` sentinel.
`daecore setup --refresh-templates` finds entries by sentinel, not by array index,
so adopter-authored hooks alongside them are never reordered.

## Troubleshooting

- **Banner doesn't fire on session start** — Claude Code caches hook
  manifests; restart the session after first install.
- **Salience relay is quiet** — the daemon is unavailable, timed out,
  cold, returned no salience result, or `DAECORE_SALIENCE_ENABLED=0`.
  Fresh installs stay quiet until salience activation supplies procedural
  rules. The MCP launcher is the default daemon autostart owner;
  SessionStart spawning is opt-in with `DAECORE_DAEMON_AUTOSTART=1`.
- **Stop nudge is too noisy** — set `DAECORE_NUDGE_MIN_TOOLS=20` (or
  higher) in your project env to raise the threshold.
