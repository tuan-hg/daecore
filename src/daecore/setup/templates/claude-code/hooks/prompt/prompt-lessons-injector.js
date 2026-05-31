#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.user-prompt-intent-hint@1
'use strict';
/**
 * UserPromptSubmit reflex — Salience relay.
 *
 * At each prompt this builds a situation and asks the daemon's
 * `/salience/evaluate` to fire relevant durable memory; the daemon runs the
 * whole Observe → Infer → fail-closed gate → compose pipeline and returns a
 * pre-rendered `<system-reminder>`, which the hook prints to stdout for the
 * harness to inject. The hook does no client-side intent classification or
 * rendering — the gate owns relevance, dedup, budget, and pedigree.
 *
 * Salience-only: the former keyword-classifier reflex (classifyIntent /
 * detectRiskDomains / fetchDaecoreContext) was removed — the risk-domain
 * taxonomy now lives in operator-seeded procedural rules (`daecore salience
 * seed`), so there are no firing rules until the operator seeds them.
 *
 * On a down/cold daemon the relay emits nothing (the daemon auto-spawns and
 * warms; `daemon_cold` / transport failures yield an empty reflex this turn).
 * The outbox flush (failed `remember()` retries) is independent of the reflex
 * and runs every turn.
 */

const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');

const { evaluateSalience, callTool } = require('../lib/daecore-client');
const { excludeSet, loadCache, recordChunks } = require('../lib/daecore-dedup');
const writeOutbox = require('../lib/daecore-write-outbox');
const { daemonAlive, spawnDaemon } = require('../session/session-start-daecore-daemon');

const TRUTHY = new Set(['1', 'true', 'yes', 'on']);
const FALSY = new Set(['0', 'false', 'no', 'off']);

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

function isOutboxEnabled() {
  return envEnabled('DAECORE_OUTBOX', true);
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

function buildSituation(input) {
  // UserPromptSubmit is a prompt-time event: no active file/tool and no
  // context-window accounting, so the situation is prompt-anchored. The daemon
  // defaults the rest; its gate treats an unanchored prompt as a research turn
  // (inferred memory needs corroboration; explicit rules still fire).
  return {
    session_id: input.session_id || null,
    cwd: input.cwd || process.env.CLAUDE_PROJECT_DIR || process.cwd(),
    prompt: input.user_prompt || input.prompt || '',
    recent_recall_ids: [],
    recent_edit_paths: [],
    context_window_tokens: 0,
    estimated_used_tokens: 0,
  };
}

function reminderHash(text) {
  return crypto.createHash('sha256').update(String(text)).digest('hex').slice(0, 32);
}

async function flushOutboxIfNeeded(transcriptPath, sessionId) {
  if (!transcriptPath || !isOutboxEnabled()) return;
  const failedWrites = writeOutbox.extractFailedRememberCalls(transcriptPath, { sessionId });
  writeOutbox.enqueueFailedRememberCalls(failedWrites);
  if (daemonAlive()) {
    await writeOutbox.flushPending({ callTool });
  }
}

async function runSalience(input) {
  let res;
  try {
    res = await evaluateSalience(buildSituation(input));
  } catch {
    return '';
  }
  if (!res.ok) {
    // Transport failure: respawn so the daemon is back for the next prompt; this
    // turn yields no reflex (the legacy classifier no longer backs salience up).
    if (res.reason === 'daemon_down' && !daemonAlive()) {
      try { spawnDaemon(); } catch { /* best-effort */ }
    }
    return '';
  }
  const reminder = (res.result && res.result.system_reminder) || '';
  if (!reminder) return '';
  // Host-side double-fire dedup (rollback-window safety): a daemon restart loses
  // its in-memory per-session dedup, so guard against re-injecting the identical
  // reminder within the dedup TTL window.
  const h = reminderHash(reminder);
  if (excludeSet(loadCache(input.session_id)).has(h)) return '';
  recordChunks(input.session_id, [h]);
  return reminder;
}

async function run(input) {
  if (disabled() || !salienceEnabled()) return '';
  const prompt = input.user_prompt || input.prompt || '';
  const transcriptPath = input.transcript_path || input.transcriptPath || null;
  // Outbox flush is independent of the reflex — runs even when salience is quiet.
  await flushOutboxIfNeeded(transcriptPath, input.session_id || null);
  if (!prompt || prompt.length < 10) return '';
  if (/^\s*\/(?:help|clear|compact|model|cost|status)/.test(prompt)) return '';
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
  if (output) console.log(output);
}

module.exports = {
  buildSituation,
  disabled,
  envEnabled,
  flushOutboxIfNeeded,
  isOutboxEnabled,
  reminderHash,
  run,
  runSalience,
  salienceEnabled,
};

if (require.main === module) {
  main().catch(() => process.exit(0));
}
