#!/usr/bin/env node
// _daecore_owned: antigravity.hooks.before-agent-periodic-feedback@1
// daecore-setup-template: v{VERSION} sha:{TEMPLATE_HASH} content_hash:{INSTALLED_HASH}
//
// Antigravity BeforeAgent hook — Daecore periodic feedback trigger.
//
// Inherits the Gemini CLI hook contract:
//   stdin  = JSON with {session_id, transcript_path, cwd, hook_event_name, timestamp, prompt}
//   stdout = JSON with {systemMessage?, hookSpecificOutput?, continue?, decision?}
//   exit 0 = success; exit 2 = block (NOT used here — periodic feedback never blocks)
//
// Fires on BeforeAgent. BeforeAgent hooks don't receive context-utilization
// signals from Antigravity today, so the design's context_pressure_40
// activation falls back to turn count.
//
// First emission: at turn 30. Subsequent emissions: every 30 turns after.
// Cap 3 emissions/session.
//
// State persistence per session: ~/.gemini/antigravity/daecore/pf-state-<session_id>.json
// SessionStart hook resets state; PreCompress hook resets the emission counter.
//
// Opt-out: DAECORE_PERIODIC_FEEDBACK=0 in env, OR [periodic_feedback].enabled=false in daecore.toml.

const fs = require('fs');
const path = require('path');
const os = require('os');

const STATE_DIR = path.join(os.homedir(), '.gemini', 'antigravity', 'daecore');
// First-fire threshold AND subsequent cadence both gate on this turn count.
// Equivalent to "fire at turn 30, then every 30 turns thereafter".
const TURN_THRESHOLD = parseInt(process.env.DAECORE_PERIODIC_FEEDBACK_TURNS || '30', 10);
const EMISSIONS_CAP = parseInt(process.env.DAECORE_PERIODIC_FEEDBACK_CAP || '3', 10);

function loadStdin() {
  try {
    return JSON.parse(fs.readFileSync(0, 'utf8'));
  } catch (_) {
    return null;
  }
}

function emitOutput(obj) {
  process.stdout.write(JSON.stringify(obj));
  process.exit(0);
}

function emitNoop() {
  // No injection; let Antigravity proceed normally
  emitOutput({});
}

function statePath(sessionId) {
  return path.join(STATE_DIR, `pf-state-${sessionId}.json`);
}

function loadState(sessionId) {
  try {
    const raw = fs.readFileSync(statePath(sessionId), 'utf8');
    return JSON.parse(raw);
  } catch (_) {
    return { turn_count: 0, emissions: 0, last_emission_at_turn: 0 };
  }
}

function saveState(sessionId, state) {
  try {
    fs.mkdirSync(STATE_DIR, { recursive: true });
    fs.writeFileSync(statePath(sessionId), JSON.stringify(state));
  } catch (_) {
    // State persistence failure is non-fatal; degrade to per-invocation triggering
  }
}

function isDisabled() {
  // Env opt-out wins over config
  if (process.env.DAECORE_PERIODIC_FEEDBACK === '0') return true;
  // Config check is best-effort; absence means default ON
  return false;
}

const PROMPT = [
  '',
  '[Daecore periodic assessment]',
  '',
  'Write your honest assessment of Daecore\'s usefulness so far in this session,',
  'including unhelpful or harmful surfaces. The structured list of records you',
  'used, ignored, or contradicted matters more than the prose — Daecore consumes',
  'the list to improve recall. Flattery distorts the signal; the system needs',
  'truth.',
  '',
  'Emit via `daecore_emit_periodic_feedback(payload)`. Schema:',
  '  - recall_quality_signal: very_helpful | helpful | mixed | unhelpful | harmful',
  '  - daecore_usefulness_assessment: ≤512-char free-text',
  '  - surfaced_records_referenced: memory_ids you cited or grounded action on',
  '  - surfaced_records_unused: memory_ids surfaced but ignored',
  '  - surfaced_records_corrected: memory_ids you contradicted in later reasoning',
  '  - suggested_corrections: ≤3 strings, each ≤256 char',
  '',
].join('\n');

function main() {
  const input = loadStdin();
  if (!input || !input.session_id) {
    emitNoop();
    return;
  }

  if (isDisabled()) {
    emitNoop();
    return;
  }

  const state = loadState(input.session_id);
  state.turn_count = (state.turn_count || 0) + 1;

  const turnsSinceLast = state.turn_count - (state.last_emission_at_turn || 0);
  const shouldEmit = (
    state.emissions < EMISSIONS_CAP &&
    turnsSinceLast >= TURN_THRESHOLD
  );

  if (shouldEmit) {
    state.emissions += 1;
    state.last_emission_at_turn = state.turn_count;
    saveState(input.session_id, state);

    emitOutput({
      systemMessage: PROMPT,
      hookSpecificOutput: {
        additionalContext: PROMPT,
      },
    });
    return;
  }

  saveState(input.session_id, state);
  emitNoop();
}

main();
