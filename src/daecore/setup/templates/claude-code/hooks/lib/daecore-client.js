#!/usr/bin/env node
// _daecore_owned: claude.hooks.lib-daecore-client@1
'use strict';
/**
 * Daecore MCP + Salience HTTP client for Claude Code hooks.
 *
 * Two capabilities, both used by the Salience relays:
 *   callTool()        one MCP streamable-http handshake plus one tool call
 *   evaluateSalience() the daemon's Observe→Infer→Gate→Compose route, which
 *                      returns a rendered `system_reminder` the hook prints
 *
 * Nothing here renders retrieved evidence. The daemon owns presentation:
 * `recall` returns one canonical, budget-bounded packet, and the Salience
 * route returns its own rendered reminder. A second renderer in the hook
 * would produce a different view of the same evidence depending on which
 * layer answered.
 *
 * Daemon transport: `http://127.0.0.1:7424/mcp` (streamable-http).
 * The MCP launcher auto-spawns + idle-shuts the daemon; this client
 * just speaks JSON-RPC, doesn't manage lifecycle.
 *
 * On any transport / parse / timeout failure the callers return
 * { ok: false, reason }, which keeps the hooks graceful when the daemon
 * is down.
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
 * Call POST /salience/evaluate with a situation payload. The daemon runs the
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
  callTool,
  evaluateSalience,
  resetSalienceBudget,
  daemonEndpoint,
  // Exported for unit tests:
  DEFAULT_PORT,
  DEFAULT_TIMEOUT_MS,
  MAX_QUERY_CHARS,
};
