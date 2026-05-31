#!/usr/bin/env node
// _daecore_owned: claude.hooks.lib-daecore-client@1
'use strict';
/**
 * Daecore MCP HTTP client for UserPromptSubmit hooks.
 *
 * The agent-loop reflex layer (replacing the [DAECORE HINT] exhortation
 * pattern) calls fetchDaecoreContext() from prompt-lessons-injector.js
 * to fetch + render `prepare_agent_context` results synchronously,
 * inline, before the agent sees the prompt. The hook then prints the
 * rendered text to stdout, where the harness injects it as a
 * <system-reminder> block on the next turn.
 *
 * Daemon transport: `http://127.0.0.1:7424/mcp` (streamable-http).
 * The MCP launcher auto-spawns + idle-shuts the daemon; this client
 * just speaks JSON-RPC, doesn't manage lifecycle.
 *
 * On any transport / parse / timeout failure, fetchDaecoreContext()
 * returns { ok: false, reason } — caller falls back to the legacy
 * hint string, which keeps the hook graceful when the daemon is down.
 */

const http = require('http');

const DEFAULT_HOST = '127.0.0.1';
const DEFAULT_PORT = 7424;
const DEFAULT_PATH = '/mcp';
const DEFAULT_TIMEOUT_MS = 3000;
const MAX_QUERY_CHARS = 500;       // matches daecore.server._clamp_query

function postOnce({ host, port, urlPath, body, sessionId, timeoutMs }) {
  return new Promise((resolve, reject) => {
    const data = Buffer.from(JSON.stringify(body), 'utf8');
    const headers = {
      'Content-Type': 'application/json',
      'Accept': 'application/json, text/event-stream',
      'Content-Length': data.length,
    };
    if (sessionId) headers['Mcp-Session-Id'] = sessionId;

    const req = http.request(
      { host, port, path: urlPath, method: 'POST', headers },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json = null;
          // Streamable-http may return SSE; parse the first `data:` line.
          if (text.startsWith('event:') || text.startsWith('data:')) {
            const line = text.split('\n').find((l) => l.startsWith('data:'));
            if (line) {
              try { json = JSON.parse(line.slice(5).trim()); } catch {}
            }
          } else if (text.trim()) {
            try { json = JSON.parse(text); } catch {}
          }
          resolve({
            status: res.statusCode,
            sessionId: res.headers['mcp-session-id'] || sessionId,
            json,
            raw: text,
          });
        });
      },
    );
    req.on('error', reject);
    req.setTimeout(timeoutMs, () => req.destroy(new Error(`timeout ${timeoutMs}ms`)));
    req.end(data);
  });
}

/**
 * Run the MCP streamable-http handshake + a single tool call.
 * Returns the parsed `result` payload from tools/call, or throws.
 */
async function callTool({
  host,
  port,
  urlPath,
  toolName,
  args,
  timeoutMs,
  clientName = 'daecore-reflex-hook',
}) {
  const initRes = await postOnce({
    host, port, urlPath, timeoutMs,
    body: {
      jsonrpc: '2.0', id: 1, method: 'initialize',
      params: {
        protocolVersion: '2025-06-18',
        capabilities: {},
        clientInfo: { name: clientName, version: '0.1.0' },
      },
    },
  });
  if (initRes.status !== 200 || !initRes.json) {
    throw new Error(`initialize failed: status=${initRes.status}`);
  }
  const sid = initRes.sessionId;

  // Initialized notification — required by spec; no response expected.
  await postOnce({
    host, port, urlPath, sessionId: sid, timeoutMs,
    body: { jsonrpc: '2.0', method: 'notifications/initialized', params: {} },
  });

  const callRes = await postOnce({
    host, port, urlPath, sessionId: sid, timeoutMs,
    body: {
      jsonrpc: '2.0', id: 2, method: 'tools/call',
      params: { name: toolName, arguments: args },
    },
  });
  if (callRes.status !== 200 || !callRes.json) {
    throw new Error(`tools/call failed: status=${callRes.status}`);
  }
  if (callRes.json.error) {
    throw new Error(`tools/call error: ${callRes.json.error.message || 'unknown'}`);
  }
  return callRes.json.result;
}

/**
 * Extract the inner JSON bundle from prepare_agent_context's tools/call
 * result. The server's _wrap_with_banner prepends a one-line banner to
 * the JSON body, so strip everything before the first '{'.
 */
function parseContextBundle(toolResult) {
  if (!toolResult || !Array.isArray(toolResult.content)) return null;
  const textPart = toolResult.content.find(
    (p) => p && p.type === 'text' && typeof p.text === 'string',
  );
  if (!textPart) return null;
  const body = textPart.text;
  const start = body.indexOf('{');
  if (start === -1) return null;
  try {
    return JSON.parse(body.slice(start));
  } catch {
    return null;
  }
}

function chunkStableId(chunk) {
  return chunk && (chunk.chunk_id || chunk.memory_id || '');
}

/**
 * Extract a YYYY-MM-DD date from a chunk's known date locations:
 *   1. explicit `chunk.date` field (rare in current schema)
 *   2. leading date prefix on the source_path basename
 *      (e.g. "2026-05-08-foo.md")
 *   3. inline date in the chunk text (first match)
 *
 * Returns null when no date can be parsed — caller treats null chunks
 * as "no date signal," which the recency filter passes through (so
 * source like `rules/` or `skills/` aren't dropped for missing dates).
 */
function extractChunkDate(chunk) {
  if (chunk.date && /^\d{4}-\d{2}-\d{2}/.test(chunk.date)) {
    return chunk.date.slice(0, 10);
  }
  const sp = chunk.source_path || '';
  const fileBase = sp.split(/[\/\\]/).pop() || '';
  const m1 = fileBase.match(/^(\d{4}-\d{2}-\d{2})/);
  if (m1) return m1[1];
  const text = chunk.text || chunk.content || '';
  const m2 = text.match(/\((\d{4}-\d{2}-\d{2})\)/);
  if (m2) return m2[1];
  return null;
}

// Sources where recency matters — content rolls / decays / refers to
// in-flight work. The 3-day window filters out yesterday's debugging
// noise while keeping last week's still-relevant traps.
const TIME_SENSITIVE_SOURCES = new Set([
  'lessons',
  'errors',
  'handoffs',
  'lessons_archive',
  'errors_archive',
]);

// Sources where date is metadata, not relevance. ADRs from 6 months ago
// are still load-bearing rationale; rules are active invariants; skills
// and research are durable reference material. Recency would actively
// hurt these.
const DURABLE_SOURCES = new Set([
  'decisions',
  'rules',
  'skills',
  'research',
  'implementations',
  'docs_general',
]);

/**
 * Source-aware recency filter. Time-sensitive sources (lessons,
 * errors, handoffs) get a hard cutoff at `recencyDays`. Durable
 * sources (decisions, rules, skills, research, implementations,
 * docs_general) pass through regardless of age — their relevance is
 * semantic, not temporal. Unknown sources also pass through (fail
 * safe; better to inject one stale chunk than drop a new source the
 * filter hasn't been taught about).
 *
 * Chunks within a time-sensitive source but without a parseable date
 * also pass through (the date signal is missing, not stale — same
 * fail-safe principle).
 */
function applyRecencyFilter(chunks, recencyDays) {
  if (!recencyDays || recencyDays <= 0) return chunks;
  const cutoffMs = Date.now() - recencyDays * 864e5;
  return chunks.filter((c) => {
    const src = c.source || '';
    if (DURABLE_SOURCES.has(src) || !TIME_SENSITIVE_SOURCES.has(src)) return true;
    const d = extractChunkDate(c);
    if (!d) return true;
    const t = Date.parse(d + 'T00:00:00Z');
    if (!Number.isFinite(t)) return true;
    return t >= cutoffMs;
  });
}

/**
 * Remove chunks whose chunk_id appears in the dedup-skip set.
 */
function applyDedupFilter(chunks, excludeIds) {
  if (!excludeIds || excludeIds.size === 0) return chunks;
  return chunks.filter((c) => !excludeIds.has(chunkStableId(c)));
}

const REFLEX_SOURCE_PROFILES = {
  reflex_actionable: {
    caps: {
      lessons: 4,
      errors: 3,
      lessons_archive: 1,
      errors_archive: 1,
      generated_memory: 4,
    },
  },
  reflex_planning: {
    caps: {
      decisions: 3,
      rules: 2,
      docs_general: 2,
      implementations: 1,
      research: 1,
      lessons: 1,
      errors: 1,
      generated_memory: 4,
    },
  },
};

function sourceProfileForIntent(intent) {
  if (intent === 'actionable') return 'reflex_actionable';
  if (intent === 'planning' || intent === 'research' || intent === 'conversational') {
    return 'reflex_planning';
  }
  return null;
}

function applySourceProfile(chunks, sourceProfile) {
  if (!sourceProfile) return chunks;
  const profile = REFLEX_SOURCE_PROFILES[sourceProfile];
  if (!profile) return chunks;
  const counts = new Map();
  const out = [];
  for (const chunk of chunks) {
    const source = chunk.source || '';
    const cap = profile.caps[source] || 0;
    if (cap <= 0) continue;
    const used = counts.get(source) || 0;
    if (used >= cap) continue;
    counts.set(source, used + 1);
    out.push(chunk);
  }
  return out;
}

/**
 * Render the filtered chunks back into a markdown block matching
 * daecore's existing prepare_agent_context output style — so the agent
 * sees familiar formatting whether the reflex layer is on or off.
 */
function renderChunks(query, chunks, ms) {
  if (chunks.length === 0) {
    return '';
  }
  const lines = [];
  lines.push(`**\`Daecore\`** · reflex · ${chunks.length} hits · ${ms}ms\n`);
  lines.push(`# Agent context for: ${query}\n`);
  lines.push(
    'Guardrail: canonical corpus evidence outranks generated memory when ' +
    'they conflict. Captured dates are inline; verify against current code ' +
    'before acting on time-sensitive guidance.\n',
  );
  chunks.forEach((c, i) => {
    const score = typeof c.score === 'number' ? c.score.toFixed(4) : '?';
    const date = extractChunkDate(c) || 'undated';
    const source = c.source || '?';
    const path = c.source_path || '?';
    const text = (c.text || c.content || '').slice(0, 500);
    lines.push(
      `${i + 1}. score=${score} source=${source} date=${date} path=${path}`,
    );
    lines.push(`   ${text}${text.length === 500 ? ' …' : ''}`);
  });
  return lines.join('\n');
}

/**
 * Fetch + render `prepare_agent_context` output for a user prompt.
 *
 * Options:
 *   query         (required) user prompt; clamped to MAX_QUERY_CHARS.
 *   recencyDays   post-filter on chunk date; 0 disables. Default 3.
 *   excludeIds    Set<chunk_id> to skip (session dedup). Default empty.
 *   maxCorpus     forwarded to prepare_agent_context. Default 10.
 *   maxMemory     forwarded to prepare_agent_context. Default 5.
 *   sourceProfile optional reflex source profile. Default null.
 *   timeoutMs     hard cap on the whole MCP round-trip. Default 3000.
 *   host/port/urlPath   override the daemon endpoint.
 *
 * Returns:
 *   { ok: true,  text, chunks, ms }   — text is the rendered markdown;
 *                                       chunks is the filtered array
 *                                       (for dedup-cache update).
 *   { ok: false, reason }             — reason ∈ { daemon_down, timeout,
 *                                                  parse_error, empty }.
 */
async function fetchDaecoreContext(opts) {
  const {
    query,
    recencyDays = 3,
    excludeIds = new Set(),
    maxCorpus = 10,
    maxMemory = 5,
    sourceProfile = null,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    host = DEFAULT_HOST,
    port = DEFAULT_PORT,
    urlPath = DEFAULT_PATH,
  } = opts;

  if (!query || typeof query !== 'string') {
    return { ok: false, reason: 'empty' };
  }
  const clamped = query.slice(0, MAX_QUERY_CHARS);

  const t0 = Date.now();
  let toolResult;
  try {
    const args = {
      query: clamped,
      max_corpus: maxCorpus,
      max_memory: maxMemory,
      format: 'json',
    };
    if (sourceProfile) args.source_profile = sourceProfile;
    toolResult = await callTool({
      host, port, urlPath, timeoutMs,
      toolName: 'prepare_agent_context',
      args,
    });
  } catch (e) {
    const msg = (e && e.message) || String(e);
    if (/ECONNREFUSED|ECONNRESET|EHOSTUNREACH/i.test(msg)) {
      return { ok: false, reason: 'daemon_down' };
    }
    if (/timeout/i.test(msg)) {
      return { ok: false, reason: 'timeout' };
    }
    return { ok: false, reason: 'transport_error', detail: msg };
  }
  const ms = Date.now() - t0;

  const bundle = parseContextBundle(toolResult);
  if (!bundle || !Array.isArray(bundle.items)) {
    return { ok: false, reason: 'parse_error' };
  }

  let chunks = bundle.items.filter((c) => c && chunkStableId(c));
  chunks = applyDedupFilter(chunks, excludeIds);
  chunks = applyRecencyFilter(chunks, recencyDays);
  chunks = applySourceProfile(chunks, sourceProfile);

  if (chunks.length === 0) {
    return { ok: false, reason: 'empty' };
  }

  const text = renderChunks(clamped, chunks, ms);
  return { ok: true, text, chunks, ms };
}

/**
 * Resolve the daemon endpoint for the Salience routes. DAECORE_DAEMON_URL (a
 * full URL) wins; else DAECORE_DAEMON_PORT overrides the port; else defaults.
 * Mirrors envconf's daemon-endpoint knobs so an operator (or a test) can point
 * the relay at a non-default daemon without editing the template.
 */
function daemonEndpoint() {
  const url = process.env.DAECORE_DAEMON_URL;
  if (url) {
    try {
      const u = new URL(url);
      return {
        host: u.hostname || DEFAULT_HOST,
        port: Number(u.port) || DEFAULT_PORT,
      };
    } catch {
      /* malformed URL → fall through to host/port defaults */
    }
  }
  const port = Number(process.env.DAECORE_DAEMON_PORT) || DEFAULT_PORT;
  return { host: DEFAULT_HOST, port };
}

/**
 * Call POST /salience/evaluate with a situation payload. Unlike
 * fetchDaecoreContext (which renders chunks client-side), the daemon does the
 * whole Observe→Infer→Gate→Compose pipeline and returns a pre-rendered
 * `system_reminder`; the host just prints it.
 *
 * Returns:
 *   { ok: true,  result }   — result is the route's JSON
 *       ({system_reminder, fired_rule_ids, fired_record_ids, token_cost,
 *         reasons, skipped, skip_reason}).
 *   { ok: false, reason }   — reason ∈ { daemon_down, timeout, transport_error,
 *                                        bad_status }.
 */
async function evaluateSalience(situation, opts = {}) {
  const ep = daemonEndpoint();
  const {
    timeoutMs = DEFAULT_TIMEOUT_MS,
    host = ep.host,
    port = ep.port,
    urlPath = '/salience/evaluate',
    sessionId = (situation && situation.session_id) || null,
  } = opts;
  let res;
  try {
    res = await postOnce({ host, port, urlPath, timeoutMs, sessionId, body: situation || {} });
  } catch (e) {
    const msg = (e && e.message) || String(e);
    if (/ECONNREFUSED|ECONNRESET|EHOSTUNREACH/i.test(msg)) return { ok: false, reason: 'daemon_down' };
    if (/timeout/i.test(msg)) return { ok: false, reason: 'timeout' };
    return { ok: false, reason: 'transport_error', detail: msg };
  }
  if (res.status !== 200 || !res.json || typeof res.json !== 'object') {
    return { ok: false, reason: 'bad_status', status: res.status };
  }
  return { ok: true, result: res.json };
}

/**
 * Call POST /salience/reset to clear one session's firing budget (PreCompact).
 * Best-effort: a down daemon is a no-op (the budget is in-memory and a fresh
 * daemon starts empty anyway).
 */
async function resetSalienceBudget(sessionId, opts = {}) {
  const ep = daemonEndpoint();
  const {
    timeoutMs = DEFAULT_TIMEOUT_MS,
    host = ep.host,
    port = ep.port,
    urlPath = '/salience/reset',
  } = opts;
  try {
    const res = await postOnce({
      host, port, urlPath, timeoutMs, body: { session_id: sessionId || null },
    });
    return { ok: res.status === 200, result: res.json || null };
  } catch (e) {
    return { ok: false, reason: 'daemon_down', detail: (e && e.message) || String(e) };
  }
}

module.exports = {
  fetchDaecoreContext,
  evaluateSalience,
  resetSalienceBudget,
  daemonEndpoint,
  // Exported for unit tests:
  callTool,
  parseContextBundle,
  chunkStableId,
  extractChunkDate,
  applyRecencyFilter,
  applyDedupFilter,
  applySourceProfile,
  sourceProfileForIntent,
  REFLEX_SOURCE_PROFILES,
  renderChunks,
  TIME_SENSITIVE_SOURCES,
  DURABLE_SOURCES,
  DEFAULT_PORT,
  DEFAULT_TIMEOUT_MS,
  MAX_QUERY_CHARS,
};
