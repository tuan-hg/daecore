#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.lib-daecore-telemetry@1
'use strict';

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

function dataDir() {
  return process.env.DAECORE_HOOK_DATA_DIR || path.resolve(__dirname, '..', 'data');
}

function tracePath() {
  return path.join(dataDir(), 'daecore-reflex-trace.jsonl');
}

function promptHash(prompt) {
  if (!prompt) return '';
  return crypto.createHash('sha1').update(prompt, 'utf8').digest('hex').slice(0, 16);
}

function append(record) {
  try {
    const dir = dataDir();
    fs.mkdirSync(dir, { recursive: true });
    fs.appendFileSync(tracePath(), JSON.stringify(record) + '\n', 'utf8');
  } catch {
    /* telemetry is best-effort */
  }
}

module.exports = {
  dataDir,
  get TRACE_PATH() {
    return tracePath();
  },
  promptHash,
  tracePath,
  append,
};
