#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: {{host_hook_sentinel}}
//
// AgentUse V3 SessionStart adapter. Raw host session identity exists only in
// this process and the bounded stdin sent to `daecore _context-bind`.
'use strict';

if (process.env.DAECORE_DISABLE === '1') process.exit(0);

const fs = require('fs');
const os = require('os');
const path = require('path');
const childProcess = require('child_process');
const RENDERED_DAECORE = '{{daecore_command}}';
const HOST_ADAPTER_ID = '{{host_adapter_id}}';
const MAX_HOOK_INPUT_BYTES = 65536;
const MAX_BIND_RESULT_BYTES = 24576;
const BIND_TIMEOUT_MS = 3500;
const ACK_TIMEOUT_MS = 750;

function renderedValue(value) {
  return !value || /^\{\{.*\}\}$/.test(value) ? '' : value;
}

function cliCandidates() {
  return [...new Set([
    process.env.DAECORE_CLI,
    renderedValue(RENDERED_DAECORE),
    'daecore',
  ].filter(Boolean))];
}

function disabledForWorkspace(cwd) {
  const userHome = process.env.DAECORE_HOME || path.join(os.homedir(), '.daecore');
  return fs.existsSync(path.join(userHome, 'disabled')) ||
    fs.existsSync(path.join(cwd, '.daecore', 'disabled'));
}

function readHookInput() {
  try {
    const bytes = fs.readFileSync(0);
    if (bytes.length > MAX_HOOK_INPUT_BYTES) return null;
    const value = JSON.parse(bytes.toString('utf8'));
    return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
  } catch {
    return null;
  }
}

function eventKind(source) {
  if (source === 'resume') return 'resume';
  if (source === 'compact') return 'compaction_reentry';
  return 'session_start';
}

function declaredDeliveryCapabilities() {
  if (HOST_ADAPTER_ID === 'cursor-agent') {
    return ['session_identity', 'session_seed_context', 'handoff_ack', 'fallback_available'];
  }
  return ['session_identity', 'session_seed_context', 'handoff_ack'];
}

function buildRequest(input) {
  const workspaceRoot = Array.isArray(input.workspace_roots) && input.workspace_roots.length
    ? input.workspace_roots[0]
    : null;
  const cwd = typeof input.cwd === 'string' && input.cwd
    ? input.cwd
    : (typeof workspaceRoot === 'string' && workspaceRoot ? workspaceRoot : process.cwd());
  const rawSessionId = typeof input.session_id === 'string'
    ? input.session_id
    : input.conversation_id;
  const sessionId = typeof rawSessionId === 'string' && rawSessionId
    ? rawSessionId
    : null;
  return {
    schema_version: 'conversation-bind.request.v1',
    policy_id: '{{agent_use_policy_version}}',
    host_adapter_id: HOST_ADAPTER_ID,
    host_version: typeof input.host_version === 'string' && input.host_version
      ? input.host_version
      : (typeof input.cursor_version === 'string' && input.cursor_version
        ? input.cursor_version
        : 'unreported'),
    adapter_contract_version: '1',
    raw_host_session_id: sessionId,
    event_kind: eventKind(input.source),
    request_cwd: cwd,
    declared_delivery_capabilities: declaredDeliveryCapabilities(),
    created_at: new Date().toISOString(),
  };
}

function bind(request) {
  const input = JSON.stringify(request);
  for (const command of cliCandidates()) {
    const result = childProcess.spawnSync(command, ['_context-bind'], {
      input,
      encoding: 'utf8',
      windowsHide: true,
      timeout: BIND_TIMEOUT_MS,
      maxBuffer: MAX_BIND_RESULT_BYTES,
    });
    if (result.error && result.error.code === 'ENOENT') continue;
    if (result.status !== 0) return null;
    try {
      const value = JSON.parse(String(result.stdout || '').trim());
      if (
        !value || value.schema_version !== 'conversation-bind.result.v1' ||
        value.ok !== true || typeof value.capsule !== 'string' ||
        typeof value.receipt_id !== 'string' ||
        typeof value.orientation_digest !== 'string' ||
        typeof value.handoff_token !== 'string' ||
        Buffer.byteLength(value.capsule, 'utf8') > 8192
      ) return null;
      return {command, value};
    } catch {
      return null;
    }
  }
  return null;
}

function acknowledge(bound, handoffStatus) {
  const request = {
    schema_version: 'conversation-bind.handoff.v1',
    receipt_id: bound.value.receipt_id,
    orientation_digest: bound.value.orientation_digest,
    host_adapter_id: HOST_ADAPTER_ID,
    handoff_status: handoffStatus,
    handoff_token: bound.value.handoff_token,
    observed_at: new Date().toISOString(),
  };
  try {
    childProcess.spawnSync(bound.command, ['_context-bind'], {
      input: JSON.stringify(request),
      encoding: 'utf8',
      windowsHide: true,
      timeout: ACK_TIMEOUT_MS,
      maxBuffer: MAX_BIND_RESULT_BYTES,
    });
  } catch {
    // Handoff evidence is best-effort and never changes host startup.
  }
}

const hookInput = readHookInput();
if (!hookInput) process.exit(0);
const request = buildRequest(hookInput);
if (disabledForWorkspace(request.request_cwd)) process.exit(0);
const bound = bind(request);
if (!bound) process.exit(0);

function deliveredContext(value) {
  if (
    typeof value.release_notice !== 'string' ||
    !value.release_notice ||
    Buffer.byteLength(value.release_notice, 'utf8') > 1024
  ) {
    return value.capsule;
  }
  const combined = `${value.capsule}\n\n${value.release_notice}`;
  return Buffer.byteLength(combined, 'utf8') <= 8192 ? combined : value.capsule;
}

let handoffStatus = 'failed';
try {
  const context = deliveredContext(bound.value);
  const hostOutput = HOST_ADAPTER_ID === 'cursor-agent'
    ? {additional_context: context}
    : {
        hookSpecificOutput: {
          hookEventName: 'SessionStart',
          additionalContext: context,
        },
      };
  fs.writeSync(1, JSON.stringify(hostOutput) + '\n');
  handoffStatus = 'handed_off';
} catch {
  // fail-open
}
acknowledge(bound, handoffStatus);

process.exit(0);
