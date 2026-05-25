#!/usr/bin/env node
// _daecore_owned: antigravity.hooks.session-start-pf-reset@1
// daecore-setup-template: v{VERSION} sha:{TEMPLATE_HASH} content_hash:{INSTALLED_HASH}
//
// Antigravity SessionStart hook — resets Daecore periodic-feedback state for the new session.
//
// Composes with `before-agent-daecore-periodic-feedback.js`: PF state is per-session;
// SessionStart wipes any lingering state file for the same session_id (defensive — should
// not exist on fresh session start, but covers crash-recovery cases).
//
// Inherits Gemini CLI's hook contract: stdin = JSON, stdout = JSON, exit 0.

const fs = require('fs');
const path = require('path');
const os = require('os');

const STATE_DIR = path.join(os.homedir(), '.gemini', 'antigravity', 'daecore');

function loadStdin() {
  try {
    return JSON.parse(fs.readFileSync(0, 'utf8'));
  } catch (_) {
    return null;
  }
}

function main() {
  const input = loadStdin();
  if (!input || !input.session_id) {
    process.stdout.write('{}');
    return;
  }
  try {
    const stateFile = path.join(STATE_DIR, `pf-state-${input.session_id}.json`);
    if (fs.existsSync(stateFile)) {
      fs.unlinkSync(stateFile);
    }
  } catch (_) {
    // Cleanup failure is non-fatal
  }
  process.stdout.write('{}');
}

main();
