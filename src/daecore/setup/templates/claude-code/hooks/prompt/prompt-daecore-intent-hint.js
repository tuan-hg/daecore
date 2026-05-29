#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.user-prompt-intent-hint@1
//
// UserPromptSubmit hook — emits a Daecore-targeted hint when the user's
// prompt touches a high-risk domain. Branches by intent:
//
//   actionable (implement / fix / debug verbs)
//     → hint targets recall_lessons + recall_errors + remember
//       (the trap-avoidance + write-discipline path)
//
//   conversational (planning / question / explanation)
//     → hint targets prepare_agent_context + recall_decisions + recall_rules
//       (the reasoning path — ADRs and active invariants matter most here)
//
// Risk domains come from the derived JSON file at
//   .claude/hooks/lib/daecore-risk-domains.json
// which `daecore setup` regenerates from daecore.toml [setup.risk_domains].
// On JSON parse error or missing file, falls back to a built-in default
// universal list so the hook always works.
//
// The hook stays dormant on:
//   - prompts shorter than 10 chars
//   - slash commands (/help, /clear, /compact, /model, /cost, /status)
//   - prompts with no risk-domain match
//
// Escape hatches
//
//   DAECORE_INTENT_HINT=0   suppress the hint
//   DAECORE_RISK_DOMAINS_FILE=<path>   override the derived JSON path
//   `daecore disable`                  durable disable via ~/.daecore/disabled
'use strict';

// Master workspace kill-switch — silences ALL Daecore hooks in a workspace
// (e.g. for OSS clones, sensitive repos, or just opting out per-project).
if (process.env.DAECORE_DISABLE === '1') process.exit(0);

const fs = require('fs');
const path = require('path');
const os = require('os');

// Liveness check (resilient import — present in the standard hook set).
let daemonAlive = null;
try {
  ({ daemonAlive } = require('../session/session-start-daecore-daemon'));
} catch { /* helper absent in a minimal install; liveness gate is skipped */ }

// Durable lifecycle sentinel (`daecore disable` / `daecore enable`).
(function () {
  const userHome = process.env.DAECORE_HOME || path.join(os.homedir(), '.daecore');
  const projectDir = process.env.CLAUDE_PROJECT_DIR || process.cwd();
  if (
    fs.existsSync(path.join(userHome, 'disabled')) ||
    fs.existsSync(path.join(projectDir, '.daecore', 'disabled'))
  ) { process.exit(0); }
})();

if (process.env.DAECORE_INTENT_HINT === '0') process.exit(0);

// If the richer Reflex injector is installed beside this legacy hint hook,
// let it own UserPromptSubmit output. This hook remains useful for plain
// Daecore installs that only ship the lightweight hint path.
if (process.env.DAECORE_INTENT_HINT_FORCE !== '1' && process.env.DAECORE_REFLEX !== '0') {
  try {
    if (fs.existsSync(path.join(__dirname, 'prompt-lessons-injector.js'))) {
      process.exit(0);
    }
  } catch { /* fail-open to legacy hint */ }
}

const DEFAULT_RISK_DOMAINS = {
  money_movement: ['webhook', 'ledger', 'payout', 'refund', 'settlement', 'payment', 'invoice'],
  auth_session: ['auth', 'session', 'jwt', 'cookie', 'csrf', 'guard', 'mfa', 'oauth'],
  data_schema: ['migration', 'schema', 'rls', 'trigger', 'partition', 'index', 'constraint'],
  external_apis: ['stripe', 'plaid', 'oauth', 'twilio', 'sendgrid', 'aws', 'gcp', 'github'],
  state_machine: ['transaction', 'state machine', 'idempoten', 'circuit breaker', 'retry', 'queue'],
  privacy_security: ['pii', 'secret', 'token', 'credential', 'encrypt', 'sanitize', 'redact'],
};

const DEFAULT_INJECTOR = { fire_on_planning: true, fire_on_actionable: true };

function resolveRiskDomainsPath() {
  if (process.env.DAECORE_RISK_DOMAINS_FILE) {
    return process.env.DAECORE_RISK_DOMAINS_FILE;
  }
  const projectDir = process.env.CLAUDE_PROJECT_DIR || process.cwd();
  return path.join(projectDir, '.claude', 'hooks', 'lib', 'daecore-risk-domains.json');
}

function loadConfig() {
  try {
    const raw = fs.readFileSync(resolveRiskDomainsPath(), 'utf8');
    const parsed = JSON.parse(raw);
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

const CONVERSATIONAL_LEADERS = /^\s*(?:what|how|why|when|where|who|which|is|are|can|could|do|does|did|should|would|will|may|might|tell\s+me|explain|describe|summari[sz]e|compare|show\s+me)\b/i;
const PLANNING_PHRASES = /\b(?:let'?s\s+(?:plan|discuss|think|brainstorm|consider|talk|explore)|(?:i'?m\s+thinking|thinking\s+about|considering|planning|brainstorming|exploring)|(?:should\s+(?:we|i)|what\s+(?:if|about)|any\s+(?:thoughts|ideas)|how\s+would\s+you|opinion\s+on|advice\s+on)|(?:walk\s+me\s+through|help\s+me\s+understand))\b/i;
const ACTIONABLE_VERBS = /\b(?:implement|build|create|write|add|develop|set\s*up|configure|install|deploy|wire\s+up|fix|repair|resolve|patch|debug|hotfix|update|modify|change|refactor|rename|delete|remove|move|migrate|extract|split|restructure|run|execute|invoke|test|verify|check|validate|audit)\b/i;
const ERROR_LANGUAGE = /\b(?:error|failing|failed|broken|crash|crashed|bug|issue|not\s+working|doesn'?t\s+work|panic|exception|throwing|hangs|hanging|timeout|deadlock|race\s+condition|regression|incorrect|wrong)\b/i;
const FILE_PATH_HINT = /(?:\.(?:ts|tsx|js|jsx|py|sql|md|json|yml|yaml|sh|go|rs|java|rb)\b|(?:^|[\/\\])(?:src|app|lib|api|web|backend|frontend|migrations|scripts)\/)/i;

function classifyIntent(prompt) {
  if (typeof prompt !== 'string' || prompt.length < 5) return 'unknown';
  const trimmed = prompt.trim();
  if (ERROR_LANGUAGE.test(trimmed)) return 'actionable';
  if (ACTIONABLE_VERBS.test(trimmed)) return 'actionable';
  if (FILE_PATH_HINT.test(trimmed)) return 'actionable';
  if (CONVERSATIONAL_LEADERS.test(trimmed)) return 'conversational';
  if (PLANNING_PHRASES.test(trimmed)) return 'conversational';
  return 'unknown';
}

function detectRiskDomains(prompt, domains) {
  if (typeof prompt !== 'string') return [];
  const lower = prompt.toLowerCase();
  const matched = [];
  for (const [category, keywords] of Object.entries(domains)) {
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

async function main() {
  let raw = '';
  for await (const chunk of process.stdin) raw += chunk;
  let input;
  try { input = JSON.parse(raw); } catch { process.exit(0); }

  const prompt = input.user_prompt || input.prompt || '';
  if (!prompt || prompt.length < 10) process.exit(0);
  if (/^\s*\/(?:help|clear|compact|model|cost|status)/.test(prompt)) process.exit(0);

  const intent = classifyIntent(prompt);
  if (intent === 'unknown') process.exit(0);

  const { domains, injector } = loadConfig();
  const matched = detectRiskDomains(prompt, domains);
  if (matched.length === 0) process.exit(0);

  if (intent === 'actionable' && !injector.fire_on_actionable) process.exit(0);
  if (intent === 'conversational' && !injector.fire_on_planning) process.exit(0);

  const list = matched.slice(0, 5).join(', ');
  let hint;
  if (intent === 'actionable') {
    hint =
      `[DAECORE HINT] Touches: ${list}. Before editing, call ` +
      '`mcp__daecore__recall_lessons` for known TRAPs and ' +
      '`mcp__daecore__recall_errors` for prior root-cause/fix pairs. ' +
      'After the change, if a durable trap/pattern surfaced, ' +
      'call `mcp__daecore__remember(content, types=[...])` so the next session inherits it.';
  } else {
    hint =
      `[DAECORE HINT] Touches: ${list}. Before answering, call ` +
      '`mcp__daecore__prepare_agent_context("<your natural-language question>")` for the cross-source packet, ' +
      'or pick by intent: `recall_decisions` (ADR rationale), `recall_rules` (active invariants), `recall_errors` (prior failures on this topic).';
  }
  // Liveness-gate: don't tell the agent to call recall_* when the daemon is
  // unreachable — that confident-but-dead pointer trains hint avoidance. If
  // liveness can't be determined (helper absent), fall through and emit.
  if (typeof daemonAlive === 'function' && !daemonAlive()) process.exit(0);
  console.log(hint);
}

main().catch(() => process.exit(0));
