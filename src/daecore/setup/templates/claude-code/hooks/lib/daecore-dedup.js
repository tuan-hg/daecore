#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.lib-daecore-dedup@1
'use strict';

const fs = require('fs');
const path = require('path');

const DEFAULT_TTL_MS = 30 * 60 * 1000;
const FILENAME_PREFIX = 'daecore-injected-';
const FILENAME_SUFFIX = '.json';

function dataDir() {
  return process.env.DAECORE_HOOK_DATA_DIR || path.resolve(__dirname, '..', 'data');
}

function cachePath(sessionId) {
  const safe = String(sessionId || 'no-session')
    .replace(/[^A-Za-z0-9_-]/g, '_')
    .slice(0, 64);
  return path.join(dataDir(), `${FILENAME_PREFIX}${safe}${FILENAME_SUFFIX}`);
}

function loadCache(sessionId, { ttlMs = DEFAULT_TTL_MS, now = Date.now() } = {}) {
  const empty = { chunks: {} };
  let raw;
  try {
    raw = fs.readFileSync(cachePath(sessionId), 'utf8');
  } catch {
    return empty;
  }
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return empty;
  }
  const chunks = (parsed && typeof parsed.chunks === 'object' && parsed.chunks) || {};
  const cutoff = now - ttlMs;
  const fresh = {};
  for (const [id, ts] of Object.entries(chunks)) {
    if (typeof ts === 'number' && ts >= cutoff) fresh[id] = ts;
  }
  return { chunks: fresh };
}

function excludeSet(cache) {
  return new Set(Object.keys((cache && cache.chunks) || {}));
}

function recordChunks(sessionId, newChunkIds, { ttlMs = DEFAULT_TTL_MS, now = Date.now() } = {}) {
  const cache = loadCache(sessionId, { ttlMs, now });
  for (const id of newChunkIds || []) {
    if (id) cache.chunks[id] = now;
  }
  try {
    fs.mkdirSync(dataDir(), { recursive: true });
    const target = cachePath(sessionId);
    const tmp = `${target}.${process.pid}.${Date.now()}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(cache) + '\n', 'utf8');
    fs.renameSync(tmp, target);
  } catch {
    /* dedup is best-effort */
  }
}

module.exports = {
  DEFAULT_TTL_MS,
  cachePath,
  dataDir,
  loadCache,
  excludeSet,
  recordChunks,
};
