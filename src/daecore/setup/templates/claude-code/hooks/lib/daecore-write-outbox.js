#!/usr/bin/env node
// _daecore_owned: claude.hooks.lib-daecore-write-outbox@1
'use strict';

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const DATA_DIR = path.resolve(__dirname, '..', 'data');
const DEFAULT_OUTBOX_PATH = path.join(DATA_DIR, 'daecore-write-outbox.jsonl');
const SESSION_TERMINATED_RE = /MCP error\s+32600:\s+Session terminated|Session terminated/i;

function stableInput(input) {
  const clean = {};
  for (const key of ['content', 'types', 'tier', 'scope', 'tags']) {
    if (Object.prototype.hasOwnProperty.call(input || {}, key)) clean[key] = input[key];
  }
  return clean;
}

function hashInput(input) {
  return crypto
    .createHash('sha256')
    .update(JSON.stringify(stableInput(input)))
    .digest('hex');
}

function blocksFrom(obj) {
  const blocks = obj && obj.message && obj.message.content;
  return Array.isArray(blocks) ? blocks : [];
}

function extractFailedRememberCalls(transcriptPath, { sessionId = null } = {}) {
  if (!transcriptPath) return [];
  let text;
  try { text = fs.readFileSync(transcriptPath, 'utf8'); } catch { return []; }
  const pending = new Map();
  const failed = [];
  for (const line of text.split('\n')) {
    if (!line.trim()) continue;
    let obj;
    try { obj = JSON.parse(line); } catch { continue; }
    for (const block of blocksFrom(obj)) {
      if (block.type === 'tool_use' && block.name === 'mcp__daecore__remember') {
        pending.set(block.id, {
          session_id: sessionId,
          source_tool_use_id: block.id,
          first_seen_at: obj.timestamp || null,
          input: stableInput(block.input || {}),
        });
      } else if (block.type === 'tool_result' && block.tool_use_id && block.is_error) {
        const candidate = pending.get(block.tool_use_id);
        const content = typeof block.content === 'string' ? block.content : JSON.stringify(block.content || '');
        if (candidate && SESSION_TERMINATED_RE.test(content)) {
          failed.push({
            ...candidate,
            failed_at: obj.timestamp || null,
            failure: content.slice(0, 300),
          });
        }
      }
    }
  }
  return failed;
}

function readJsonl(filePath) {
  let raw;
  try { raw = fs.readFileSync(filePath, 'utf8'); } catch { return []; }
  const rows = [];
  for (const line of raw.split('\n')) {
    if (!line.trim()) continue;
    try { rows.push(JSON.parse(line)); } catch {}
  }
  return rows;
}

function writeJsonlAtomic(filePath, rows) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmp = filePath + '.tmp';
  fs.writeFileSync(tmp, rows.map((row) => JSON.stringify(row)).join('\n') + (rows.length ? '\n' : ''), 'utf8');
  fs.renameSync(tmp, filePath);
}

function loadPending({ outboxPath = DEFAULT_OUTBOX_PATH } = {}) {
  return readJsonl(outboxPath).filter((row) => row && row.status !== 'flushed');
}

function enqueueFailedRememberCalls(records, { outboxPath = DEFAULT_OUTBOX_PATH, now = Date.now() } = {}) {
  const existing = loadPending({ outboxPath });
  const seen = new Set(existing.map((row) => row.hash).filter(Boolean));
  const queued = [];
  for (const record of records || []) {
    if (!record || !record.input || !record.input.content) continue;
    const input = stableInput(record.input);
    const hash = hashInput(input);
    if (seen.has(hash)) continue;
    seen.add(hash);
    queued.push({
      hash,
      status: 'pending',
      queued_at: new Date(now).toISOString(),
      attempts: 0,
      session_id: record.session_id || null,
      source_tool_use_id: record.source_tool_use_id || null,
      failed_at: record.failed_at || null,
      failure: record.failure || null,
      input,
    });
  }
  if (queued.length > 0) {
    writeJsonlAtomic(outboxPath, [...existing, ...queued]);
  }
  return { queued: queued.length, total: existing.length + queued.length };
}

function resultText(toolResult) {
  const part = toolResult && Array.isArray(toolResult.content)
    ? toolResult.content.find((p) => p && p.type === 'text' && typeof p.text === 'string')
    : null;
  return part ? part.text : '';
}

async function flushPending({
  outboxPath = DEFAULT_OUTBOX_PATH,
  callTool,
  host = '127.0.0.1',
  port = 7424,
  urlPath = '/mcp',
  timeoutMs = 3000,
} = {}) {
  if (typeof callTool !== 'function') {
    throw new TypeError('flushPending requires callTool');
  }
  const pending = loadPending({ outboxPath });
  if (pending.length === 0) {
    return { flushed: 0, remaining: 0 };
  }
  const remaining = [];
  let flushed = 0;
  for (const row of pending) {
    try {
      const toolResult = await callTool({
        host,
        port,
        urlPath,
        timeoutMs,
        clientName: 'daecore-write-recovery',
        toolName: 'remember',
        // Sanitize again at replay so an outbox row captured by an older
        // template cannot send a parameter the current remember API retired.
        args: stableInput(row.input),
      });
      const text = resultText(toolResult);
      if (/^ERROR:/i.test(text)) {
        remaining.push({
          ...row,
          attempts: (Number(row.attempts) || 0) + 1,
          last_error: text.slice(0, 300),
          last_attempt_at: new Date().toISOString(),
        });
      } else {
        flushed++;
      }
    } catch (err) {
      remaining.push({
        ...row,
        attempts: (Number(row.attempts) || 0) + 1,
        last_error: (err && err.message ? err.message : String(err)).slice(0, 300),
        last_attempt_at: new Date().toISOString(),
      });
    }
  }
  writeJsonlAtomic(outboxPath, remaining);
  return { flushed, remaining: remaining.length };
}

module.exports = {
  DEFAULT_OUTBOX_PATH,
  extractFailedRememberCalls,
  enqueueFailedRememberCalls,
  flushPending,
  loadPending,
  hashInput,
  stableInput,
};
