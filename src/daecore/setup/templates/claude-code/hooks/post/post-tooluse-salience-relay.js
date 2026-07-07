#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.posttooluse-salience@1
'use strict';
/**
 * PostToolUse — Daecore salience relay (tool-anchored firing).
 *
 * The prompt relay fires salience on the user's prompt. This relay fires AFTER a
 * tool runs, so the agent gets relevant durable memory for what it JUST DID —
 * surfacing a trap / decision / lesson for the touched surface so it can
 * spot-check the work and decide the next step. There is no prompt here, so the
 * situation's semantic query is COMPOSED from the tool event: the daemon embeds
 * `situation.prompt` verbatim for relevance (`salience/infer.py`:
 * `query = situation.prompt`), so for a tool event that field carries a digest
 * of the action (file path + a bounded excerpt of what was written, or the
 * command + its output tail).
 *
 * The daemon runs the SAME Observe -> Infer -> fail-closed gate -> compose
 * pipeline as the prompt path and returns a pre-rendered `<system-reminder>`;
 * this hook does no client-side classification or rendering. No daemon change is
 * needed — `salience/situation.py:build_situation` already reads `file`/`tool`/
 * `zone`/`recent_edit_paths` from the request payload.
 *
 * Best-effort, warm-daemon-only: a cold/down daemon yields nothing (the MCP
 * launcher owns daemon autostart; tool hooks must not spawn a second daemon).
 * The per-session token budget + dedup are SHARED with the prompt path, so
 * tool-triggered fires cannot exceed the session advisory budget — once the
 * budget is spent (or a memory was already shown), this stays quiet.
 *
 * Fires for Edit / Write / MultiEdit (file-anchored), Bash / PowerShell
 * (command-anchored), and TodoWrite (plan/intent — NL-anchored: the agent's
 * plan text, which embeds well for dense memory recall). The presence of
 * `file_path` is the lane signal — an NL-anchored event routes to dense
 * semantic memory recall; a file-anchored event will route to the symbol/zone
 * code lane once Memory Anchors lands (today every event uses the shared
 * dense recall, with the file anchor + derived zone captured for that future
 * firing-path consumer). Read / Glob / Grep are skipped.
 *
 * Secret hygiene: every digest is redacted (PEM private keys, bearer tokens,
 * secret/token/password/api-key assignments, AWS keys, basic-auth URLs) before it
 * leaves this process — the embed/recall path is a trusted-context surface.
 * Bash/PowerShell stdout/stderr is the highest-risk source (env dumps, auth
 * probes, API responses carry tokens), so it is NOT forwarded by default;
 * only the command is. Opt in to output with
 * DAECORE_SALIENCE_POSTTOOL_BASH_OUTPUT=1 (still redacted, covers both shells).
 */

const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');

const { evaluateSalience } = require('../lib/daecore-client');
const { excludeSet, loadCache, recordChunks } = require('../lib/daecore-dedup');
const { daemonAlive } = require('../session/session-start-daecore-daemon');

const TRUTHY = new Set(['1', 'true', 'yes', 'on']);
const FALSY = new Set(['0', 'false', 'no', 'off']);

// Bound the composed query so a large file write / verbose command output never
// bloats the embed input (the embedder truncates anyway; keep the signal dense).
const MAX_QUERY_CHARS = 600;
// Tight HTTP timeout: this runs after EVERY matched tool call, so it must bound
// the per-tool delay. Best-effort — skip rather than stall the agent.
const POSTTOOL_TIMEOUT_MS = Number(process.env.DAECORE_SALIENCE_POSTTOOL_TIMEOUT_MS) || 2000;

function envEnabled(name, defaultValue = true) {
  const raw = process.env[name];
  if (raw == null || raw === '') return defaultValue;
  const normalized = String(raw).trim().toLowerCase();
  if (FALSY.has(normalized)) return false;
  if (TRUTHY.has(normalized)) return true;
  return defaultValue;
}

function salienceEnabled() {
  return envEnabled('DAECORE_SALIENCE_ENABLED', true);
}

// PostToolUse firing is independently switchable, so an operator can keep
// prompt-time salience while opting out of per-tool firing (or vice versa).
function postToolFiringEnabled() {
  return envEnabled('DAECORE_SALIENCE_POSTTOOL', true);
}

// Bash/PowerShell stdout/stderr capture is opt-in and SEPARATE from post-tool
// firing, so an operator can keep tool-anchored salience while never
// forwarding command output (which commonly carries secrets) into the embed
// path. Default OFF — fail-closed on secret exposure; the command itself is
// always sent (and redacted).
function bashOutputEnabled() {
  return envEnabled('DAECORE_SALIENCE_POSTTOOL_BASH_OUTPUT', false);
}

function disabled() {
  if (process.env.DAECORE_DISABLE === '1') return true;
  const userHome = process.env.DAECORE_HOME || path.join(os.homedir(), '.daecore');
  const projectDir = process.env.CLAUDE_PROJECT_DIR || process.cwd();
  try {
    return (
      fs.existsSync(path.join(userHome, 'disabled')) ||
      fs.existsSync(path.join(projectDir, '.daecore', 'disabled'))
    );
  } catch {
    return false;
  }
}

function clip(text, max = MAX_QUERY_CHARS) {
  const s = String(text || '').replace(/\s+/g, ' ').trim();
  return s.length > max ? s.slice(0, max) : s;
}

function firstString(...vals) {
  for (const v of vals) {
    if (typeof v === 'string' && v.trim()) return v;
  }
  return '';
}

// Conservative secret redaction applied to EVERY tool digest before it leaves
// this process for the salience daemon's embed/recall path (a trusted-context
// surface). Catches the common leak shapes — PEM private keys, bearer tokens,
// secret/token/password/api-key assignments, AWS access-key ids, basic-auth in
// URLs — without over-redacting normal output. Best-effort, not a full DLP pass.
const SECRET_PATTERNS = [
  [/(-----BEGIN[^-]*PRIVATE KEY-----)[\s\S]*?(-----END[^-]*PRIVATE KEY-----)/g, '$1 [redacted] $2'],
  [/\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}/gi, '$1[redacted]'],
  [/\bAKIA[0-9A-Z]{16}\b/g, '[redacted-aws-key]'],
  [/\b([A-Za-z0-9_.-]*(?:secret|token|passwo?rd|api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret)[A-Za-z0-9_.-]*)(["']?\s*[=:]\s*["']?)[^\s"',;]+/gi, '$1$2[redacted]'],
  [/\b(https?:\/\/[^/\s:@]+:)[^/\s:@]+@/gi, '$1[redacted]@'],
];

function redactSecrets(text) {
  let s = String(text || '');
  for (const [re, repl] of SECRET_PATTERNS) s = s.replace(re, repl);
  return s;
}

// Extract the "what I just did" text + file anchor from a tool event. Returns
// null when the tool carries no useful signal (skip the fire). Every returned
// query is secret-redacted; Bash output is gated behind an explicit opt-in.
function digestToolEvent(toolName, toolInput, toolResponse) {
  const tool = String(toolName || '');
  const input = toolInput || {};
  if (tool === 'Edit' || tool === 'Write' || tool === 'MultiEdit') {
    const filePath = firstString(input.file_path, input.path);
    let content = firstString(input.new_string, input.content);
    if (!content && Array.isArray(input.edits)) {
      content = input.edits.map((e) => e && e.new_string).filter(Boolean).join(' ');
    }
    const query = clip(redactSecrets(`${filePath ? filePath + ': ' : ''}${content}`));
    if (!query) return null;
    return { query, file_path: filePath || null, tool };
  }
  if (tool === 'Bash' || tool === 'PowerShell') {
    const command = firstString(input.command);
    if (!command) return null;
    // Bash/PowerShell stdout/stderr is the highest-risk leak source (env
    // dumps, auth probes, API responses carry tokens), so it is NOT forwarded
    // by default — only the command (the agent's action, the relevance
    // signal) is. Opt in to output with DAECORE_SALIENCE_POSTTOOL_BASH_OUTPUT=1
    // (the same knob covers both shells). Both are redacted.
    let body = `$ ${command}`;
    if (bashOutputEnabled()) {
      const output = typeof toolResponse === 'string'
        ? toolResponse
        : firstString(
          toolResponse && toolResponse.stdout,
          toolResponse && toolResponse.stderr,
          toolResponse && toolResponse.output,
        );
      if (output) body += '\n' + output;
    }
    return { query: clip(redactSecrets(body)), file_path: null, tool };
  }
  if (tool === 'TodoWrite') {
    // The agent's plan IS its thought process in natural language. Use the
    // forward-looking items (pending + in-progress — what it is ABOUT to do), not
    // completed ones. No file anchor -> dense semantic memory recall.
    const todos = Array.isArray(input.todos) ? input.todos : [];
    const active = todos
      .filter((t) => t && t.status !== 'completed')
      .map((t) => firstString(t.content, t.activeForm))
      .filter(Boolean);
    const query = clip(redactSecrets(active.join('; ')));
    if (!query) return null;
    return { query, file_path: null, tool };
  }
  return null; // Read / Glob / Grep / etc. — high-frequency, low-signal; skip.
}

function buildToolSituation(input) {
  const digest = digestToolEvent(input.tool_name, input.tool_input, input.tool_response);
  if (!digest) return null;
  return {
    session_id: input.session_id || null,
    cwd: input.cwd || process.env.CLAUDE_PROJECT_DIR || process.cwd(),
    // The embed query (salience/infer.py: `query = situation.prompt`). Composed
    // from the tool event since there is no user prompt.
    prompt: digest.query,
    tool: digest.tool,
    file_path: digest.file_path,
    // A populated edit path makes this an ANCHORED turn (not a "research turn"),
    // so a single strong match fires without needing corroboration; the daemon
    // also derives the spatial `zone` from this path.
    recent_edit_paths: digest.file_path ? [digest.file_path] : [],
    recent_recall_ids: [],
    context_window_tokens: 0,
    estimated_used_tokens: 0,
  };
}

function reminderHash(text) {
  return crypto.createHash('sha256').update(String(text)).digest('hex').slice(0, 32);
}

async function runSalience(input) {
  const situation = buildToolSituation(input);
  if (!situation) return '';
  let res;
  try {
    res = await evaluateSalience(situation, { timeoutMs: POSTTOOL_TIMEOUT_MS });
  } catch {
    return '';
  }
  if (!res.ok) return '';
  const reminder = (res.result && res.result.system_reminder) || '';
  if (!reminder) return '';
  // Host-side double-fire dedup (shared cache with the prompt relay): never
  // re-inject an identical reminder within the dedup TTL window.
  const h = reminderHash(reminder);
  if (excludeSet(loadCache(input.session_id)).has(h)) return '';
  recordChunks(input.session_id, [h]);
  return reminder;
}

async function run(input) {
  if (disabled() || !salienceEnabled() || !postToolFiringEnabled()) return '';
  // Warm-only fast bail: a pidfile check is far cheaper than attempting (and
  // timing out) a connection on every tool call when the daemon is down.
  if (!daemonAlive()) return '';
  return await runSalience(input);
}

async function main() {
  let raw = '';
  for await (const chunk of process.stdin) raw += chunk;
  let input;
  try {
    input = JSON.parse(raw);
  } catch {
    process.exit(0);
  }
  const output = await run(input);
  if (output) {
    console.log(JSON.stringify({
      hookSpecificOutput: {
        hookEventName: 'PostToolUse',
        additionalContext: output,
      },
    }));
  }
}

module.exports = {
  bashOutputEnabled,
  buildToolSituation,
  digestToolEvent,
  disabled,
  envEnabled,
  postToolFiringEnabled,
  redactSecrets,
  reminderHash,
  run,
  runSalience,
  salienceEnabled,
};

if (require.main === module) {
  main().catch(() => process.exit(0));
}
