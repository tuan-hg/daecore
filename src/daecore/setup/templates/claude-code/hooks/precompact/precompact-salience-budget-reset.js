#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.salience-budget-reset@1
'use strict';
/**
 * PreCompact → reset the Salience per-session token budget + dedup window.
 *
 * Salience bounds its pre-attentive output by a per-session advisory token
 * budget and dedups already-shown reminders. A compaction starts a fresh
 * context window, so the budget + dedup memory must reset — otherwise the
 * engine stays starved (budget exhausted) and over-dedups against a window that
 * no longer exists. Best-effort: a down daemon is a no-op (a fresh daemon
 * starts empty), and any failure exits 0 so compaction is never blocked.
 */
const fs = require('fs');
const path = require('path');
const os = require('os');

const { resetSalienceBudget } = require('../lib/daecore-client');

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

function salienceEnabled() {
  const raw = process.env.DAECORE_SALIENCE_ENABLED;
  if (raw == null || raw === '') return true;
  return !['0', 'false', 'no', 'off'].includes(String(raw).trim().toLowerCase());
}

async function run(input) {
  if (disabled() || !salienceEnabled()) return;
  await resetSalienceBudget((input && input.session_id) || null);
}

async function main() {
  let raw = '';
  for await (const chunk of process.stdin) raw += chunk;
  let input = {};
  try {
    input = JSON.parse(raw);
  } catch {
    /* no session_id parsed → reset the default bucket */
  }
  try {
    await run(input);
  } catch {
    /* best-effort — never block compaction */
  }
}

module.exports = { disabled, run, salienceEnabled };

if (require.main === module) {
  main().catch(() => process.exit(0));
}
