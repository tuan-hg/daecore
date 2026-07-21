#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.stop-write-nudge@1
//
// Stop hook: send bounded, content-free agent-use evidence to Daecore's
// internal recorder. The host adapter never fingerprints, locks, migrates,
// trims, or writes the materialized ledger itself.
'use strict';

if (process.env.DAECORE_DISABLE === '1') process.exit(0);

const childProcess = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { callTool } = require('../lib/daecore-client');
const writeOutbox = require('../lib/daecore-write-outbox');

const PROJECT_DIR = process.env.CLAUDE_PROJECT_DIR || process.cwd();
const RENDERED_DAECORE = '{{daecore_command}}';
const POLICY_VERSION = '{{agent_use_policy_version}}';
const EVENT_SCHEMA_VERSION = 'adoption-recorder.event.v1';
const DATA_DIR = path.join(PROJECT_DIR, '.claude', 'hooks', 'data');
const ACK_PREFIX = 'daecore-nudge-ack-';
const TOTAL_CALL_THRESHOLD = parseInt(process.env.DAECORE_NUDGE_MIN_TOOLS || '12', 10);
const EDIT_CALL_THRESHOLD = parseInt(process.env.DAECORE_NUDGE_MIN_EDITS || '3', 10);

const EDIT_TOOLS = new Set(['Edit', 'Write', 'MultiEdit', 'NotebookEdit']);
const LIFECYCLE_TOOLS = new Set([
  'mcp__daecore__remember',
  'mcp__daecore__annotate_memory',
  'mcp__daecore__supersede_memory',
  'mcp__daecore__merge_memories',
  'mcp__daecore__revert_correction',
]);
const MATERIAL_TOOLS = new Set([...EDIT_TOOLS, 'Bash', 'Agent', 'Task', ...LIFECYCLE_TOOLS]);
const CONTEXT_TOOLS = new Set([
  'mcp__daecore__brief',
  'mcp__daecore__recall_history',
  'mcp__daecore__recall_decisions',
  'mcp__daecore__recall_constraints',
  'mcp__daecore__recall_mechanism',
  'mcp__daecore__recall_procedure',
  'mcp__daecore__recall_risks',
  'mcp__daecore__recall_timeline',
  'mcp__daecore__recall_memory',
]);

(function durableDisable() {
  const userHome = process.env.DAECORE_HOME || path.join(os.homedir(), '.daecore');
  if (
    fs.existsSync(path.join(userHome, 'disabled')) ||
    fs.existsSync(path.join(PROJECT_DIR, '.daecore', 'disabled'))
  ) process.exit(0);
})();

function readSessionFile(sessionId) {
  try {
    return JSON.parse(fs.readFileSync(path.join(DATA_DIR, `session-${sessionId}.json`), 'utf8'));
  } catch { return null; }
}

function scanTranscript(sessionId) {
  if (!sessionId || sessionId === 'unknown') return null;
  const claudeDir = process.env.CLAUDE_CONFIG_DIR || path.join(os.homedir(), '.claude');
  const projectsDir = path.join(claudeDir, 'projects');
  let transcriptPath = null;
  try {
    for (const project of fs.readdirSync(projectsDir)) {
      const candidate = path.join(projectsDir, project, `${sessionId}.jsonl`);
      if (fs.existsSync(candidate)) { transcriptPath = candidate; break; }
    }
  } catch { return null; }
  if (!transcriptPath) return null;

  const toolCalls = {};
  const orderedToolCalls = [];
  let startedAt = null;
  try {
    for (const line of fs.readFileSync(transcriptPath, 'utf8').split('\n')) {
      if (!line.includes('"tool_use"')) continue;
      try {
        const obj = JSON.parse(line);
        if (!startedAt && typeof obj.timestamp === 'string') startedAt = obj.timestamp;
        const blocks = obj.message?.content;
        if (!Array.isArray(blocks)) continue;
        for (const block of blocks) {
          if (block.type !== 'tool_use' || typeof block.name !== 'string') continue;
          toolCalls[block.name] = (toolCalls[block.name] || 0) + 1;
          orderedToolCalls.push(block.name);
        }
      } catch { /* malformed transcript lines are ignored */ }
    }
  } catch { return null; }
  return {
    tool_calls: toolCalls,
    total_tool_calls: orderedToolCalls.length,
    ordered_tool_calls: orderedToolCalls,
    started_at: startedAt,
    transcript_path: transcriptPath,
  };
}

function count(toolCalls, name) {
  return Math.max(0, Number(toolCalls?.[name]) || 0);
}

function countSet(toolCalls, names) {
  let total = 0;
  for (const name of names) total += count(toolCalls, name);
  return total;
}

function orderedEvidence(session, substantive) {
  const ordered = Array.isArray(session.ordered_tool_calls) ? session.ordered_tool_calls : null;
  if (!ordered) {
    const contextCount = countSet(session.tool_calls, CONTEXT_TOOLS);
    const materialCount = countSet(session.tool_calls, MATERIAL_TOOLS);
    return {
      firstContextBeforeMaterial: materialCount > 0 && contextCount === 0 ? false : null,
      lifecycleWithContext: 0,
      lifecycleWithoutContext: 0,
      findingCodes: substantive && materialCount > 0 && contextCount === 0
        ? ['context-before-material-action-missing', 'ordering-unavailable']
        : ['ordering-unavailable'],
    };
  }
  let contextSeen = false;
  let firstContextBeforeMaterial = null;
  let lifecycleWithContext = 0;
  let lifecycleWithoutContext = 0;
  for (const name of ordered) {
    if (CONTEXT_TOOLS.has(name)) contextSeen = true;
    if (LIFECYCLE_TOOLS.has(name)) {
      if (contextSeen) lifecycleWithContext++;
      else lifecycleWithoutContext++;
    }
    if (firstContextBeforeMaterial === null && MATERIAL_TOOLS.has(name)) {
      firstContextBeforeMaterial = contextSeen;
    }
  }
  const findingCodes = [];
  if (substantive && firstContextBeforeMaterial === false) {
    findingCodes.push('context-before-material-action-missing');
  }
  if (lifecycleWithoutContext > 0) findingCodes.push('lifecycle-preflight-missing');
  return { firstContextBeforeMaterial, lifecycleWithContext, lifecycleWithoutContext, findingCodes };
}

function buildEvent(sessionId, session) {
  const toolCalls = session.tool_calls || {};
  const total = Math.max(0, Number(session.total_tool_calls) || 0);
  const edits = countSet(toolCalls, EDIT_TOOLS);
  const substantive = total >= TOTAL_CALL_THRESHOLD || edits >= EDIT_CALL_THRESHOLD;
  const ordered = orderedEvidence(session, substantive);
  return {
    schema_version: EVENT_SCHEMA_VERSION,
    policy_version: POLICY_VERSION,
    host_adapter: 'claude-code',
    raw_session_id: sessionId,
    started_at: typeof session.started_at === 'string' ? session.started_at : null,
    ended_at: new Date().toISOString(),
    substantive,
    brief_calls: count(toolCalls, 'mcp__daecore__brief'),
    history_calls: count(toolCalls, 'mcp__daecore__recall_history'),
    decision_calls: count(toolCalls, 'mcp__daecore__recall_decisions'),
    constraint_calls: count(toolCalls, 'mcp__daecore__recall_constraints'),
    mechanism_calls: count(toolCalls, 'mcp__daecore__recall_mechanism'),
    procedure_calls: count(toolCalls, 'mcp__daecore__recall_procedure'),
    risk_calls: count(toolCalls, 'mcp__daecore__recall_risks'),
    timeline_calls: count(toolCalls, 'mcp__daecore__recall_timeline'),
    memory_recall_calls: count(toolCalls, 'mcp__daecore__recall_memory'),
    remember_calls: count(toolCalls, 'mcp__daecore__remember'),
    annotate_calls: count(toolCalls, 'mcp__daecore__annotate_memory'),
    supersede_calls: count(toolCalls, 'mcp__daecore__supersede_memory'),
    merge_calls: count(toolCalls, 'mcp__daecore__merge_memories'),
    revert_calls: count(toolCalls, 'mcp__daecore__revert_correction'),
    first_daecore_context_call_before_first_material_action: ordered.firstContextBeforeMaterial,
    lifecycle_action_with_prior_daecore_context_call_count: ordered.lifecycleWithContext,
    lifecycle_action_without_prior_daecore_context_call_count: ordered.lifecycleWithoutContext,
    finding_codes: ordered.findingCodes,
  };
}

function renderedValue(value) {
  return !value || /^\{\{.*\}\}$/.test(value) ? '' : value;
}

function cliCandidates() {
  return [...new Set([process.env.DAECORE_CLI, renderedValue(RENDERED_DAECORE), 'daecore'].filter(Boolean))];
}

function record(event) {
  for (const command of cliCandidates()) {
    const result = childProcess.spawnSync(command, ['_adoption-record'], {
      input: JSON.stringify(event),
      encoding: 'utf8',
      windowsHide: true,
      timeout: 5000,
      maxBuffer: 8192,
    });
    if (result.error && result.error.code === 'ENOENT') continue;
    if (result.status !== 0) return { ok: false, code: 'recorder-unavailable' };
    try {
      const parsed = JSON.parse(String(result.stdout || '').trim());
      if (parsed.schema_version !== 'adoption-recorder.result.v1' || parsed.ok !== true) {
        return { ok: false, code: 'recorder-unavailable' };
      }
      return parsed;
    } catch { return { ok: false, code: 'recorder-unavailable' }; }
  }
  return { ok: false, code: 'recorder-unavailable' };
}

function ackPath(sessionId) {
  return path.join(DATA_DIR, `${ACK_PREFIX}${sessionId}`);
}

function alreadyNudged(sessionId) {
  try { return fs.existsSync(ackPath(sessionId)); } catch { return false; }
}

function markNudged(sessionId) {
  try {
    fs.mkdirSync(DATA_DIR, { recursive: true });
    fs.writeFileSync(ackPath(sessionId), new Date().toISOString());
  } catch { /* best-effort */ }
}

function finding(event) {
  const codes = new Set(event.finding_codes || []);
  if (!codes.has('context-before-material-action-missing') &&
      !codes.has('lifecycle-preflight-missing')) return '';
  return (
    '\n[DAECORE FINDING] This session crossed a governed context boundary without the required evidence preflight. ' +
    'Before non-trivial work, use brief(task) or the targeted recall tool. Before remember, annotate, supersede, ' +
    'merge, or revert, retrieve the candidate and related context, then choose the evidence-supported action. ' +
    'A no-op is correct when no new durable information exists.\n'
  );
}

async function main() {
  let input = {};
  try { input = JSON.parse(fs.readFileSync(0, 'utf8')); } catch { /* unavailable input */ }
  const sessionId = typeof input.session_id === 'string' ? input.session_id : 'unknown';
  if (sessionId === 'unknown') process.exit(0);
  const session = readSessionFile(sessionId) || scanTranscript(sessionId);
  if (!session) process.exit(0);

  const transcriptPath = input.transcript_path || input.transcriptPath || session.transcript_path || null;
  if (transcriptPath) {
    const failedWrites = writeOutbox.extractFailedRememberCalls(transcriptPath, { sessionId });
    writeOutbox.enqueueFailedRememberCalls(failedWrites);
    try { await writeOutbox.flushPending({ callTool }); } catch { /* independent best-effort recovery */ }
  }

  const event = buildEvent(sessionId, session);
  // Output suppression governs EVERY stderr line this hook can emit — including
  // the recorder-unavailable notice below — so the opt-out guarantees silence.
  // The recording itself still runs: the env var suppresses output, not the
  // recording.
  const suppressed = process.env.DAECORE_CONTEXT_NUDGE === '0';
  const result = record(event);
  if (!result.ok) {
    if (!suppressed) {
      try { fs.writeSync(2, '\n[DAECORE ADOPTION] recorder-unavailable\n'); } catch { /* fail-open */ }
    }
    process.exit(0);
  }
  if (suppressed || alreadyNudged(sessionId)) process.exit(0);
  const message = finding(event);
  if (message) {
    markNudged(sessionId);
    try { fs.writeSync(2, message); } catch { /* fail-open */ }
  }
  process.exit(0);
}

main();
