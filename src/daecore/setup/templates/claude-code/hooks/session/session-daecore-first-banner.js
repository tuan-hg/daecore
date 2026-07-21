#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.session-start-banner@1
//
// SessionStart hook — leads every Claude Code session with a banner
// that frames Daecore as the live agent context layer + lists the
// intent-routed tools, authority layers, and write surface.
//
// Why this hook exists
//
// The MCP server's instructions= block fires once at handshake and
// fades from the agent's working context by turn 10-20. Without a
// per-session re-fire, agents revert to treating Daecore as a generic
// search MCP. This hook re-injects the framing every session so the
// agent never "forgets" that Daecore is its live context layer.
//
// Behavior
//
// Emits ~25 lines of stderr at session start. Claude Code injects
// stderr from SessionStart hooks as agent-visible context. The hook
// is fail-open: any error → no output, never blocks the session.
//
// Escape hatch
//
//   DAECORE_BANNER=0         suppress the banner
//   DAECORE_DISABLE=1        silence ALL Daecore hooks in this workspace (env)
//   `daecore disable`        durable disable via ~/.daecore/disabled
'use strict';

// Master workspace kill-switch — silences ALL Daecore hooks in a workspace
// (e.g. temporary clones, sensitive repos, or project-level opt-out).
if (process.env.DAECORE_DISABLE === '1') process.exit(0);

// Durable lifecycle sentinel (`daecore disable` / `daecore enable`).
// User-scope: $DAECORE_HOME/disabled or ~/.daecore/disabled.
// Project-scope: <CLAUDE_PROJECT_DIR or CWD>/.daecore/disabled.
(function () {
  const _fs = require('fs');
  const _path = require('path');
  const _os = require('os');
  const userHome = process.env.DAECORE_HOME || _path.join(_os.homedir(), '.daecore');
  const projectDir = process.env.CLAUDE_PROJECT_DIR || process.cwd();
  if (
    _fs.existsSync(_path.join(userHome, 'disabled')) ||
    _fs.existsSync(_path.join(projectDir, '.daecore', 'disabled'))
  ) { process.exit(0); }
})();

// DAECORE_FIRST_BANNER is the honored pre-rename name: configs that set it
// keep their suppression across the rename instead of silently losing it.
if (
  process.env.DAECORE_BANNER === '0' ||
  process.env.DAECORE_FIRST_BANNER === '0'
) process.exit(0);

const agentUsePolicy = {{agent_use_policy_banner_json}};
const fs = require('fs');
const path = require('path');
const os = require('os');
const POLICY_VERSION = '{{agent_use_policy_version}}';
const MAX_COUNTER = 10000000;

function validCounter(value) {
  return Number.isInteger(value) && value >= 0 && value <= MAX_COUNTER;
}

function readAdoptionSummary() {
  try {
    const root = (process.env.DAECORE_HOME || '').trim() || path.join(os.homedir(), '.daecore');
    const content = fs.readFileSync(path.join(root, 'adoption-ledger.jsonl'), 'utf8');
    const summary = {
      distinct_sessions: 0,
      sessions_with_context_before_material_action: 0,
      lifecycle_actions_with_context: 0,
      lifecycle_actions_without_context: 0,
    };
    for (const line of content.split(/\r?\n/)) {
      if (!line.trim()) continue;
      let row;
      try { row = JSON.parse(line); } catch { continue; }
      if (
        !row || row.schema_version !== 2 || row.policy_version !== POLICY_VERSION ||
        typeof row.session_id_hash !== 'string' || typeof row.host_adapter !== 'string' ||
        !validCounter(row.lifecycle_action_with_prior_daecore_context_call_count) ||
        !validCounter(row.lifecycle_action_without_prior_daecore_context_call_count)
      ) continue;
      summary.distinct_sessions += 1;
      if (row.first_daecore_context_call_before_first_material_action === true) {
        summary.sessions_with_context_before_material_action += 1;
      }
      summary.lifecycle_actions_with_context += row.lifecycle_action_with_prior_daecore_context_call_count;
      summary.lifecycle_actions_without_context += row.lifecycle_action_without_prior_daecore_context_call_count;
    }
    return summary.distinct_sessions > 0 ? summary : null;
  } catch { return null; }
}

function adoptionBanner() {
  const summary = readAdoptionSummary();
  if (!summary || summary.distinct_sessions < 1) return '';
  const lifecycleTotal = summary.lifecycle_actions_with_context + summary.lifecycle_actions_without_context;
  return (
    `\n[DAECORE ADOPTION] retained ${summary.distinct_sessions} sessions: ` +
    `${summary.sessions_with_context_before_material_action} established Daecore context before material action; ` +
    `${summary.lifecycle_actions_with_context}/${lifecycleTotal} observed lifecycle actions had prior context. ` +
    'These are local coverage signals, not proof that retrieved evidence was useful.\n'
  );
}

const banner = [agentUsePolicy, adoptionBanner()].filter(Boolean);

try {
  // Blocking write to fd 2 avoids a Windows libuv race (UV_HANDLE_CLOSING)
  // where console.error's async stderr handle is still draining when the
  // process exits. Stderr from SessionStart hooks lands in agent context.
  require('fs').writeSync(2, banner.join('\n') + '\n');
} catch {
  // fail-open
}

process.exit(0);
