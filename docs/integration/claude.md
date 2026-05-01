# Claude Code integration

`daecore setup --host claude` writes per-turn reinforcement into Claude's
hook surface plus a sentinel-aware patch into `.claude/settings.json`.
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
│   ├── prompt/prompt-daecore-intent-hint.js      # UserPromptSubmit — risk-domain nudges
│   ├── stop/stop-daecore-write-nudge.js          # Stop — write nudge after busy sessions
│   ├── pre/pre-daecore-subagent-reminder.js      # PreToolUse:Agent — subagent reminder
│   └── lib/                                    # shared HTTP/outbox helpers
│       ├── daecore-client.js
│       └── daecore-write-outbox.js
└── settings.json                            # 4 hook entries via sentinel patch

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
| `prompt-daecore-intent-hint` | UserPromptSubmit | When the user's prompt matches a `[setup.risk_domains]` keyword, injects a one-line hint suggesting the right recall tool. If a richer project-local Reflex injector is installed beside it, this lightweight hook stays silent unless `DAECORE_INTENT_HINT_FORCE=1`. |
| `stop-daecore-write-nudge` | Stop | If the session had ≥12 tool calls or ≥3 edits AND zero `remember` calls, prints a stderr nudge. It also scans the transcript for explicit `remember` tool calls that failed with `Session terminated`, queues their exact inputs in a local outbox, and flushes them through the HTTP daemon when available with `daecore-write-recovery` attribution. |
| `pre-daecore-subagent-reminder` | PreToolUse (Agent matcher) | Reminds dispatched subagents to use Daecore. Skips `Explore` / `Plan` subagents to avoid noise. |

All hooks honor `DAECORE_DISABLE=1` to globally suppress; individual
hooks honor their own opt-out env vars listed in the hook source.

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
- **Hint never fires on prompts** — check that `daecore-risk-domains.json`
  exists and lists at least one keyword matching your prompt text.
- **Stop nudge is too noisy** — set `DAECORE_NUDGE_MIN_TOOLS=20` (or
  higher) in your project env to raise the threshold.
