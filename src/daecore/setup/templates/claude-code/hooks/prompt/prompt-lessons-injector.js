#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.user-prompt-intent-hint@1
'use strict';

const fs = require('fs');
const path = require('path');
const os = require('os');

const {
  fetchDaecoreContext,
  callTool,
  chunkStableId,
  sourceProfileForIntent,
} = require('../lib/daecore-client');
const { loadCache, excludeSet, recordChunks } = require('../lib/daecore-dedup');
const telemetry = require('../lib/daecore-telemetry');
const writeOutbox = require('../lib/daecore-write-outbox');
const { daemonAlive, spawnDaemon } = require('../session/session-start-daecore-daemon');

const DEFAULT_RISK_DOMAINS = {
  money_movement: ['webhook', 'ledger', 'payout', 'refund', 'settlement', 'payment', 'invoice'],
  auth_session: ['auth', 'session', 'jwt', 'cookie', 'csrf', 'guard', 'mfa', 'oauth'],
  data_schema: ['migration', 'schema', 'rls', 'trigger', 'partition', 'index', 'constraint'],
  external_apis: ['stripe', 'plaid', 'oauth', 'twilio', 'sendgrid', 'aws', 'gcp', 'github'],
  state_machine: ['transaction', 'state machine', 'idempoten', 'circuit breaker', 'retry', 'queue'],
  privacy_security: ['pii', 'secret', 'token', 'credential', 'encrypt', 'sanitize', 'redact'],
};
const DEFAULT_INJECTOR = { fire_on_planning: true, fire_on_actionable: true };
const TRUTHY = new Set(['1', 'true', 'yes', 'on']);
const FALSY = new Set(['0', 'false', 'no', 'off']);

const CONVERSATIONAL_LEADERS = /^\s*(?:what|how|why|when|where|who|which|is|are|can|could|do|does|did|should|would|will|may|might|tell\s+me|explain|describe|summari[sz]e|compare|show\s+me)\b/i;
const PLANNING_PHRASES = /\b(?:(?:let'?s|let\s+us)\s+(?:plan|discuss|think|brainstorm|consider|talk|explore)|(?:i'?m\s+thinking|thinking\s+about|considering|planning|brainstorming|exploring)|(?:should\s+(?:we|i)|what\s+(?:if|about)|any\s+(?:thoughts|ideas)|how\s+would\s+you|opinion\s+on|advice\s+on)|(?:walk\s+me\s+through|help\s+me\s+understand))\b/i;
const ACTIONABLE_VERBS = /\b(?:implement|build|create|write|add|develop|set\s*up|configure|install|deploy|wire\s+up|fix|repair|resolve|patch|debug|hotfix|update|modify|change|refactor|rename|delete|remove|move|migrate|extract|split|restructure|run|execute|invoke|test|verify|check|validate|audit)\b/i;
const ERROR_LANGUAGE = /\b(?:error|failing|failed|broken|crash|crashed|bug|issue|not\s+working|doesn'?t\s+work|panic|exception|throwing|hangs|hanging|timeout|deadlock|race\s+condition|regression|incorrect|wrong)\b/i;
const FILE_PATH_HINT = /(?:\.(?:ts|tsx|js|jsx|py|sql|md|json|yml|yaml|sh|go|rs|java|rb)\b|(?:^|[\/\\])(?:src|app|lib|api|web|backend|frontend|migrations|scripts)\/)/i;

function envEnabled(name, defaultValue = true) {
  const raw = process.env[name];
  if (raw == null || raw === '') return defaultValue;
  const normalized = String(raw).trim().toLowerCase();
  if (FALSY.has(normalized)) return false;
  if (TRUTHY.has(normalized)) return true;
  return defaultValue;
}

function isReflexEnabled() {
  return envEnabled('DAECORE_REFLEX', true);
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

function resolveRiskDomainsPath() {
  if (process.env.DAECORE_RISK_DOMAINS_FILE) return process.env.DAECORE_RISK_DOMAINS_FILE;
  const projectDir = process.env.CLAUDE_PROJECT_DIR || process.cwd();
  return path.join(projectDir, '.claude', 'hooks', 'lib', 'daecore-risk-domains.json');
}

function loadConfig() {
  try {
    const parsed = JSON.parse(fs.readFileSync(resolveRiskDomainsPath(), 'utf8'));
    const domains = parsed.domains && typeof parsed.domains === 'object'
      ? parsed.domains
      : DEFAULT_RISK_DOMAINS;
    const injector = parsed.injector && typeof parsed.injector === 'object'
      ? { ...DEFAULT_INJECTOR, ...parsed.injector }
      : DEFAULT_INJECTOR;
    return { domains, injector };
  } catch {
    return { domains: DEFAULT_RISK_DOMAINS, injector: DEFAULT_INJECTOR };
  }
}

function classifyIntent(prompt) {
  if (typeof prompt !== 'string' || prompt.length < 5) return 'unknown';
  const trimmed = prompt.trim();
  if (ERROR_LANGUAGE.test(trimmed)) return 'actionable';
  if (ACTIONABLE_VERBS.test(trimmed)) return 'actionable';
  if (FILE_PATH_HINT.test(trimmed)) return 'actionable';
  if (PLANNING_PHRASES.test(trimmed)) return 'planning';
  if (CONVERSATIONAL_LEADERS.test(trimmed)) return 'research';
  return 'unknown';
}

function detectRiskDomains(prompt, domains = DEFAULT_RISK_DOMAINS) {
  if (typeof prompt !== 'string') return [];
  const lower = prompt.toLowerCase();
  const matched = [];
  for (const keywords of Object.values(domains)) {
    if (!Array.isArray(keywords)) continue;
    for (const kw of keywords) {
      if (typeof kw !== 'string') continue;
      const escaped = kw.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/ /g, '[\\s-]');
      const re = new RegExp('\\b' + escaped + '\\b', 'i');
      if (re.test(lower)) {
        matched.push(kw);
        break;
      }
    }
    if (matched.length >= 5) break;
  }
  return matched;
}

function hasBroadDomainCorroboration(riskDomains) {
  if (!Array.isArray(riskDomains)) return false;
  const uniqueDomains = new Set(
    riskDomains
      .filter((domain) => typeof domain === 'string' && domain.trim())
      .map((domain) => domain.trim().toLowerCase()),
  );
  return uniqueDomains.size >= 2;
}

function legacyHint(intent, list) {
  if (intent === 'actionable') {
    return (
      `[DAECORE HINT] Touches: ${list}. Before editing, call ` +
      '`mcp__daecore__recall_lessons` for known TRAPs and ' +
      '`mcp__daecore__recall_errors` for prior root-cause/fix pairs. ' +
      'After the change, if a durable trap/pattern surfaced, ' +
      'call `mcp__daecore__remember(content, types=[...])` so the next session inherits it.'
    );
  }
  return (
    `[DAECORE HINT] Touches: ${list}. Before answering, call ` +
    '`mcp__daecore__prepare_agent_context("<your natural-language question>")` for the cross-source packet, ' +
    'or pick by intent: `recall_decisions` (ADR rationale), `recall_rules` (active invariants), `recall_errors` (prior failures on this topic).'
  );
}

function buildReflexFallback({ intent, list, reflexResult, daemonReachable = false }) {
  // No fetch attempted (reflex disabled): only point at the tools when the
  // daemon is actually reachable — never emit "call recall_*" at a dead tool
  // (confident noise that trains the agent to avoid the hints).
  if (!reflexResult) return daemonReachable ? legacyHint(intent, list) : null;
  if (reflexResult.reason === 'empty' || reflexResult.reason === 'already_loaded') return null;

  // The reflex's own fetch already probed the daemon. When it failed on
  // transport, the daemon is unreachable this turn — a recall_* call would
  // fail the same way, so suppress rather than emit a confident dead pointer.
  const unreachableReasons = new Set(['daemon_down', 'timeout', 'transport_error']);
  if (unreachableReasons.has(reflexResult.reason)) return null;

  // parse_error: the daemon DID respond (tools are live); the reflex just
  // couldn't parse the bundle. Pointing the agent at the tools is still useful.
  if (reflexResult.reason === 'parse_error') return legacyHint(intent, list);

  return null;
}

function transcriptBlocks(obj) {
  const blocks = obj && obj.message && obj.message.content;
  return Array.isArray(blocks) ? blocks : [];
}

function directDaecoreAlreadyLoaded(transcriptPath, riskDomains, {
  now = Date.now(),
  windowMs = 30 * 60 * 1000,
} = {}) {
  if (!transcriptPath || !Array.isArray(riskDomains) || riskDomains.length === 0) return false;
  let raw;
  try {
    raw = fs.readFileSync(transcriptPath, 'utf8');
  } catch {
    return false;
  }
  const cutoff = now - windowMs;
  const pending = new Map();
  for (const line of raw.split('\n')) {
    if (!line.trim()) continue;
    let obj;
    try {
      obj = JSON.parse(line);
    } catch {
      continue;
    }
    const t = Date.parse(obj.timestamp || '');
    if (Number.isFinite(t) && t < cutoff) continue;
    for (const block of transcriptBlocks(obj)) {
      if (
        block.type === 'tool_use' &&
        /^mcp__daecore__(?:recall_|prepare_)/.test(block.name || '')
      ) {
        pending.set(block.id, block);
      } else if (block.type === 'tool_result' && block.tool_use_id) {
        const call = pending.get(block.tool_use_id);
        if (!call || block.is_error) continue;
        const content = typeof block.content === 'string'
          ? block.content
          : JSON.stringify(block.content || '');
        if (/MCP error|Session terminated/i.test(content)) continue;
        const inputText = JSON.stringify(call.input || {}).toLowerCase();
        if (riskDomains.some((domain) => inputText.includes(String(domain).toLowerCase()))) {
          return true;
        }
      }
    }
  }
  return false;
}

function telemetryOutcome({ injected, reflexResult }) {
  if (injected) return 'fired';
  const reason = reflexResult && reflexResult.reason;
  if (reason === 'empty') return 'empty_after_dedup';
  if (reason === 'already_loaded') return 'suppressed_already_loaded';
  if (typeof reason === 'string' && (
    reason.startsWith('suppressed_') || reason === 'disabled_by_config'
  )) {
    return reason;
  }
  return 'fallback_hint';
}

function recordTelemetry({ input, prompt, intent, riskDomains, injected, reflexResult, respawned }) {
  telemetry.append({
    ts: Date.now(),
    session_id: input.session_id || null,
    prompt_hash: telemetry.promptHash(prompt),
    prompt_len: prompt.length,
    intent,
    risk_domains: riskDomains.slice(0, 5),
    outcome: telemetryOutcome({ injected, reflexResult }),
    reason: reflexResult ? (reflexResult.reason || null) : null,
    chunk_ids: injected
      ? reflexResult.chunks.map((c) => chunkStableId(c)).filter(Boolean)
      : [],
    bytes_injected: injected ? reflexResult.text.length : 0,
    ms: reflexResult && typeof reflexResult.ms === 'number' ? reflexResult.ms : null,
    reflex_disabled: !isReflexEnabled(),
    outbox_disabled: !isOutboxEnabled(),
    respawned,
  });
}

async function flushOutboxIfNeeded(transcriptPath, sessionId) {
  if (!transcriptPath || !isOutboxEnabled()) return;
  const failedWrites = writeOutbox.extractFailedRememberCalls(transcriptPath, { sessionId });
  writeOutbox.enqueueFailedRememberCalls(failedWrites);
  if (daemonAlive()) {
    await writeOutbox.flushPending({ callTool });
  }
}

async function run(input) {
  if (disabled()) return '';
  const prompt = input.user_prompt || input.prompt || '';
  if (!prompt || prompt.length < 10) return '';
  if (/^\s*\/(?:help|clear|compact|model|cost|status)/.test(prompt)) return '';

  const transcriptPath = input.transcript_path || input.transcriptPath || null;
  await flushOutboxIfNeeded(transcriptPath, input.session_id || null);

  const intent = classifyIntent(prompt);
  if (intent === 'unknown') {
    recordTelemetry({
      input,
      prompt,
      intent,
      riskDomains: [],
      injected: false,
      reflexResult: { ok: false, reason: 'suppressed_unknown_intent' },
      respawned: false,
    });
    return '';
  }

  const { domains, injector } = loadConfig();
  const riskDomains = detectRiskDomains(prompt, domains);
  if (riskDomains.length === 0) {
    recordTelemetry({
      input,
      prompt,
      intent,
      riskDomains,
      injected: false,
      reflexResult: { ok: false, reason: 'suppressed_no_domain' },
      respawned: false,
    });
    return '';
  }
  if (intent === 'actionable' && !injector.fire_on_actionable) {
    recordTelemetry({
      input,
      prompt,
      intent,
      riskDomains,
      injected: false,
      reflexResult: { ok: false, reason: 'disabled_by_config' },
      respawned: false,
    });
    return '';
  }
  if (intent === 'planning' && !injector.fire_on_planning) {
    recordTelemetry({
      input,
      prompt,
      intent,
      riskDomains,
      injected: false,
      reflexResult: { ok: false, reason: 'disabled_by_config' },
      respawned: false,
    });
    return '';
  }
  if (intent === 'research' && !hasBroadDomainCorroboration(riskDomains)) {
    recordTelemetry({
      input,
      prompt,
      intent,
      riskDomains,
      injected: false,
      reflexResult: { ok: false, reason: 'suppressed_uncorroborated_research' },
      respawned: false,
    });
    return '';
  }
  if (intent === 'research' && !injector.fire_on_planning) {
    recordTelemetry({
      input,
      prompt,
      intent,
      riskDomains,
      injected: false,
      reflexResult: { ok: false, reason: 'disabled_by_config' },
      respawned: false,
    });
    return '';
  }

  const list = riskDomains.slice(0, 5).join(', ');
  const alreadyLoaded = directDaecoreAlreadyLoaded(transcriptPath, riskDomains);
  let injected = false;
  let reflexResult = null;
  let respawned = false;

  if (alreadyLoaded) {
    reflexResult = { ok: false, reason: 'already_loaded' };
  } else if (isReflexEnabled()) {
    try {
      const cache = loadCache(input.session_id);
      reflexResult = await fetchDaecoreContext({
        query: prompt,
        recencyDays: 3,
        excludeIds: excludeSet(cache),
        maxCorpus: 8,
        maxMemory: 4,
        sourceProfile: sourceProfileForIntent(intent),
      });
      if (reflexResult.ok && reflexResult.text) {
        injected = true;
        recordChunks(
          input.session_id,
          reflexResult.chunks.map((c) => chunkStableId(c)).filter(Boolean),
        );
        recordTelemetry({ input, prompt, intent, riskDomains, injected, reflexResult, respawned });
        return reflexResult.text;
      }
      if (reflexResult.reason === 'daemon_down' && !daemonAlive()) {
        const spawn = spawnDaemon();
        respawned = Boolean(spawn && spawn.spawned);
      }
    } catch (e) {
      reflexResult = {
        ok: false,
        reason: 'transport_error',
        detail: (e && e.message) || String(e),
      };
    }
  }

  recordTelemetry({ input, prompt, intent, riskDomains, injected, reflexResult, respawned });
  return buildReflexFallback({
    intent,
    list,
    reflexResult,
    daemonReachable: daemonAlive(),
  }) || '';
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
  DEFAULT_RISK_DOMAINS,
  buildReflexFallback,
  classifyIntent,
  detectRiskDomains,
  directDaecoreAlreadyLoaded,
  disabled,
  envEnabled,
  flushOutboxIfNeeded,
  hasBroadDomainCorroboration,
  isOutboxEnabled,
  isReflexEnabled,
  legacyHint,
  loadConfig,
  recordTelemetry,
  resolveRiskDomainsPath,
  run,
  telemetryOutcome,
};

if (require.main === module) {
  main().catch(() => process.exit(0));
}
