#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.stop-write-nudge@1
//
// Stop hook — emit a hard FINDING when a session did substantive work
// without any mcp__daecore__remember call. Also writes one line to
// `~/.daecore/adoption-ledger.jsonl` per session so the next session's
// banner can quote prior-session adoption rates.
//
// Behavior
//   - Reads `.claude/hooks/data/session-<id>.json` or scans the
//     Claude transcript to count tool calls + edits + remember.
//   - Always writes ONE ledger line (regardless of nudge firing).
//   - Emits the stderr FINDING when (total >= 12 OR edits >= 3) AND
//     remember count == 0. Never blocks (exit 0).
//
// Escape hatches
//   DAECORE_DISABLE=1            silence ALL Daecore hooks in this workspace (env)
//   `daecore disable`            durable disable via ~/.daecore/disabled
//   DAECORE_WRITE_NUDGE=0        silence just the Stop FINDING (ledger still writes)
//   DAECORE_NUDGE_MIN_TOOLS=N    override total threshold (default 12)
//   DAECORE_NUDGE_MIN_EDITS=N    override edit threshold (default 3)
'use strict';

if (process.env.DAECORE_DISABLE === '1') process.exit(0);

const fs = require('fs');
const path = require('path');
const os = require('os');
const { callTool } = require('../lib/daecore-client');
const writeOutbox = require('../lib/daecore-write-outbox');

const PROJECT_DIR = process.env.CLAUDE_PROJECT_DIR || process.cwd();

// Durable lifecycle sentinel (`daecore disable` / `daecore enable`).
// User-scope: $DAECORE_HOME/disabled or ~/.daecore/disabled.
// Project-scope: <PROJECT_DIR>/.daecore/disabled.
// Skips ledger write too — durable disable should not produce telemetry.
(function () {
  const userHome = process.env.DAECORE_HOME || path.join(os.homedir(), '.daecore');
  if (
    fs.existsSync(path.join(userHome, 'disabled')) ||
    fs.existsSync(path.join(PROJECT_DIR, '.daecore', 'disabled'))
  ) { process.exit(0); }
})();
const DATA_DIR = path.join(PROJECT_DIR, '.claude', 'hooks', 'data');
const LEDGER_PATH = path.join(os.homedir(), '.daecore', 'adoption-ledger.jsonl');
const ACK_PREFIX = 'daecore-nudge-ack-';

const EDIT_TOOLS = new Set(['Edit', 'Write', 'MultiEdit']);
const TOTAL_CALL_THRESHOLD = parseInt(process.env.DAECORE_NUDGE_MIN_TOOLS || '12', 10);
const EDIT_CALL_THRESHOLD = parseInt(process.env.DAECORE_NUDGE_MIN_EDITS || '3', 10);
const LEDGER_MAX_LINES = 200;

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
    for (const pDir of fs.readdirSync(projectsDir)) {
      const candidate = path.join(projectsDir, pDir, `${sessionId}.jsonl`);
      if (fs.existsSync(candidate)) { transcriptPath = candidate; break; }
    }
  } catch { return null; }
  if (!transcriptPath) return null;

  const toolCalls = {};
  let total = 0;
  try {
    const content = fs.readFileSync(transcriptPath, 'utf8');
    for (const line of content.split('\n')) {
      if (!line.includes('"tool_use"')) continue;
      try {
        const obj = JSON.parse(line);
        const blocks = obj.message?.content;
        if (!Array.isArray(blocks)) continue;
        for (const b of blocks) {
          if (b.type !== 'tool_use' || !b.name) continue;
          toolCalls[b.name] = (toolCalls[b.name] || 0) + 1;
          total++;
        }
      } catch { /* skip */ }
    }
  } catch { return null; }
  return { tool_calls: toolCalls, total_tool_calls: total, transcript_path: transcriptPath };
}

function countByPattern(toolCalls, pattern) {
  let n = 0;
  for (const [name, count] of Object.entries(toolCalls || {})) {
    if (pattern.test(name)) n += Number(count) || 0;
  }
  return n;
}

function countByMembership(toolCalls, set) {
  let n = 0;
  for (const [name, count] of Object.entries(toolCalls || {})) {
    if (set.has(name)) n += Number(count) || 0;
  }
  return n;
}

function isLedgerCount(value) {
  return Number.isInteger(value) && value >= 0;
}

function isValidLedgerEntry(entry) {
  return entry
    && typeof entry.session_id === 'string'
    && typeof entry.ts === 'string'
    && isLedgerCount(entry.total_tool_calls)
    && isLedgerCount(entry.edits)
    && isLedgerCount(entry.recall_calls)
    && isLedgerCount(entry.remember_calls)
    && isLedgerCount(entry.brief_calls);
}

function appendLedger(entry) {
  try {
    if (!isValidLedgerEntry(entry)) return;
    const dir = path.dirname(LEDGER_PATH);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    fs.appendFileSync(LEDGER_PATH, JSON.stringify(entry) + '\n');
    trimLedger();
  } catch { /* fail-open */ }
}

function trimLedger() {
  try {
    const content = fs.readFileSync(LEDGER_PATH, 'utf8');
    const lines = content.split('\n').filter(Boolean);
    if (lines.length <= LEDGER_MAX_LINES) return;
    const kept = lines.slice(lines.length - LEDGER_MAX_LINES);
    fs.writeFileSync(LEDGER_PATH, kept.join('\n') + '\n');
  } catch { /* best-effort */ }
}

function ackPath(sessionId) {
  return path.join(DATA_DIR, `${ACK_PREFIX}${sessionId}`);
}

function alreadyNudged(sessionId) {
  try { return fs.existsSync(ackPath(sessionId)); } catch { return false; }
}

function markNudged(sessionId) {
  try {
    if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
    fs.writeFileSync(ackPath(sessionId), new Date().toISOString());
  } catch { /* best-effort */ }
}

function buildFinding(stats) {
  const recall = stats.recall_calls;
  const writes = stats.remember_calls;
  return (
    '\n[DAECORE FINDING] Session did substantive work: ' +
    `${stats.total_tool_calls} tool calls, ${stats.edits} edits, ` +
    `${recall} daecore recall_* calls, ${writes} remember calls. ` +
    'Zero remember calls for a session this size is low. ' +
    'Daecore is the live agent context layer: canonical corpus + generated memory + timeline/history + governance, not just memory. ' +
    'Canonical corpus has higher default authority, but conflict is an investigation trigger: canon may be stale and generated memory may be correct. ' +
    'Call mcp__daecore__remember(content) now -- memory is for durable insights of all kinds, ' +
    'not just failures; the classifier reads the content and stamps the facets, no labels needed. ' +
    'If remember is not visible in a lazy-loaded runtime, discover/load Daecore remember with ' +
    '"Daecore remember write durable memory"; do not route write intent through brief, which is retrieval-only. ' +
    'Writes land in candidate state and decay if not surfaced under 2+ distinct queries -- ' +
    'over-write rather than under-write. Per-session adoption is recorded at ' +
    '~/.daecore/adoption-ledger.jsonl and quoted in the next session\'s banner.\n'
  );
}

async function main() {
  let raw = '';
  try { raw = fs.readFileSync(0, 'utf8'); } catch { /* empty stdin ok */ }
  let input = {};
  try { input = JSON.parse(raw); } catch { /* empty / malformed stdin ok */ }

  const sessionId = input.session_id || 'unknown';
  if (sessionId === 'unknown') process.exit(0);

  let session = readSessionFile(sessionId);
  if (!session) session = scanTranscript(sessionId);
  if (!session) process.exit(0);

  const transcriptPath = input.transcript_path || input.transcriptPath || session.transcript_path || null;
  if (transcriptPath) {
    const failedWrites = writeOutbox.extractFailedRememberCalls(transcriptPath, { sessionId });
    writeOutbox.enqueueFailedRememberCalls(failedWrites);
    try { await writeOutbox.flushPending({ callTool }); } catch { /* best-effort recovery */ }
  }

  const stats = {
    session_id: sessionId,
    ts: new Date().toISOString(),
    total_tool_calls: Number(session.total_tool_calls) || 0,
    edits: countByMembership(session.tool_calls, EDIT_TOOLS),
    recall_calls: countByPattern(session.tool_calls, /^mcp__daecore__recall_/),
    remember_calls: countByPattern(session.tool_calls, /^mcp__daecore__remember$/),
    brief_calls: countByPattern(session.tool_calls, /^mcp__daecore__brief$/),
  };
  appendLedger(stats);

  if (process.env.DAECORE_WRITE_NUDGE === '0') process.exit(0);
  if (alreadyNudged(sessionId)) process.exit(0);

  const substantive = stats.total_tool_calls >= TOTAL_CALL_THRESHOLD
                   || stats.edits >= EDIT_CALL_THRESHOLD;
  if (!substantive) process.exit(0);
  if (stats.remember_calls > 0) process.exit(0);

  markNudged(sessionId);
  try { fs.writeSync(2, buildFinding(stats)); } catch { /* fail-open */ }
  process.exit(0);
}

main();
