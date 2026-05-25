<!-- daecore-setup:begin section=periodic-feedback-codex version=1.0.0 -->
<!-- _daecore_owned: codex.agents-section.periodic-feedback@1 -->
<!-- daecore-setup-template: v{VERSION} sha:{TEMPLATE_HASH} content_hash:{INSTALLED_HASH} -->

## Daecore — Periodic feedback (Codex)

Codex doesn't yet expose a per-turn hook surface — `~/.codex/config.toml` only
covers MCP registration. So the agent drives this directly: track turn count,
and emit at the threshold.

### When to emit

Call `daecore_emit_periodic_feedback` over MCP:

1. **First emission:** at turn 30. Codex doesn't expose context utilization to
   the agent, so activation is turn-count based.
2. **Subsequent emissions:** every 30 turns after the most recent emission.
3. **Cap:** 3 emissions per session. Stop after that until the next session.

Sessions ending before turn 30 produce zero emissions.

### Payload

```
daecore_emit_periodic_feedback({
  trigger: "turn_count_first" | "turn_count_cadence",
  turn_count: <integer>,
  context_utilization_pct: <float|null>,
  recall_quality_signal: "very_helpful" | "helpful" | "mixed" | "unhelpful" | "harmful",
  daecore_usefulness_assessment: "<=512 char honest free-text>",
  recall_calls_count: <integer>,
  remember_calls_count: <integer>,
  surfaced_records_referenced: ["<memory_id>", ...],
  surfaced_records_unused: ["<memory_id>", ...],
  surfaced_records_corrected: ["<memory_id>", ...],
  suggested_corrections: ["<=256 char string>", ...]
})
```

### Multi-agent mode

When Codex runs with `multi_agent = true` under `[features]` in
`~/.codex/config.toml`, subagents inherit the parent's MCP identity. Subagents
don't call this verb directly. The parent emits for the whole task scope.

### Be honest, not flattering

The structured lists are what Daecore acts on. A flattering paragraph distorts
the signal Daecore uses to tune recall quality. "Harmful" and "unhelpful" are
valid and important answers when they're true.

### Opt-out

`DAECORE_PERIODIC_FEEDBACK=0` in the environment, or
`[periodic_feedback].enabled = false` in `daecore.toml`.

### During warmup

For the first 7 days (or first 50 memories) of a fresh project, emit with
`warmup_mode_active=true`. Daecore stores those but holds off using them for
tuning until the project warms up — early assessments on an empty memory store
would skew recall in the wrong direction.

<!-- daecore-setup:end section=periodic-feedback-codex -->
