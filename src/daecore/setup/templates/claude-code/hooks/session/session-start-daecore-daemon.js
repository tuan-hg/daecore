#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.session-daemon-autostart@1
'use strict';

const path = require('node:path');
const fs = require('node:fs');
const childProcess = require('node:child_process');
const crypto = require('node:crypto');
const http = require('node:http');
const os = require('node:os');

const RENDERED_DAECORE = '{{daecore_command}}';
// User-scope setup renders this empty; project-scope setup may bake an explicit config path.
const RENDERED_CONFIG = '{{config_path}}';
const RENDERED_HOST = '{{daemon_bind_host}}';
const RENDERED_PORT = '{{daemon_port}}';
// 28800s = 8h, matching the CLI argparse + env defaults so the idle window is
// the same no matter how the daemon is spawned.
const IDLE_TIMEOUT_SEC = '28800';
const MCP_RATE_LIMIT_PER_MIN = '180';
const TRUTHY = new Set(['1', 'true', 'yes', 'on']);
const LIFECYCLE_HEARTBEAT_MAX_AGE_MS = 15000;

function renderedValue(value) {
  if (!value || /^\{\{.*\}\}$/.test(value)) return '';
  return value;
}

function daemonAutostartEnabled() {
  const raw = process.env.DAECORE_DAEMON_AUTOSTART;
  return raw != null && TRUTHY.has(String(raw).trim().toLowerCase());
}

function daemonHost() {
  return process.env.DAECORE_DAEMON_HOST || renderedValue(RENDERED_HOST) || '127.0.0.1';
}

function daemonPort() {
  const raw = process.env.DAECORE_DAEMON_PORT || renderedValue(RENDERED_PORT) || '7424';
  const parsed = Number(raw);
  return Number.isInteger(parsed) && parsed > 0 ? parsed : 7424;
}

function daecoreHome() {
  return process.env.DAECORE_HOME || path.join(os.homedir(), '.daecore');
}

function projectDir() {
  return process.env.CLAUDE_PROJECT_DIR || process.cwd();
}

function configPath(root = projectDir()) {
  return process.env.DAECORE_CONFIG || renderedValue(RENDERED_CONFIG) || path.join(root, 'daecore.toml');
}

function disabled(root = projectDir()) {
  if (process.env.DAECORE_DISABLE === '1') return true;
  try {
    return (
      fs.existsSync(path.join(daecoreHome(), 'disabled')) ||
      fs.existsSync(path.join(root, '.daecore', 'disabled'))
    );
  } catch {
    return false;
  }
}

function pidFile() {
  return path.join(daecoreHome(), 'daemon.pid');
}

function lifecycleLockFile() {
  if (process.platform === 'win32') {
    const base = process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local');
    return path.join(base, 'DaecoreControl', 'control', 'lifecycle.lock');
  }
  if (process.env.XDG_RUNTIME_DIR) {
    return path.join(process.env.XDG_RUNTIME_DIR, 'daecore-control', 'control', 'lifecycle.lock');
  }
  const base = process.env.XDG_STATE_HOME || path.join(os.homedir(), '.local', 'state');
  return path.join(base, 'daecore-control', 'control', 'lifecycle.lock');
}

function uninstallJournalFile() {
  if (process.platform === 'win32') {
    return path.join(path.dirname(lifecycleLockFile()), 'uninstall-transaction.json');
  }
  const base = process.env.XDG_STATE_HOME || path.join(os.homedir(), '.local', 'state');
  return path.join(base, 'daecore-control', 'control', 'uninstall-transaction.json');
}

function maintenanceIntentFile() {
  return path.join(path.dirname(uninstallJournalFile()), 'maintenance-intent.json');
}

function maintenanceManifestFile() {
  return path.join(path.dirname(uninstallJournalFile()), 'maintenance-operation.json');
}

function canonicalJson(value) {
  if (Array.isArray(value)) {
    return `[${value.map(canonicalJson).join(',')}]`;
  }
  if (value && typeof value === 'object') {
    const entries = Object.keys(value)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonicalJson(value[key])}`);
    return `{${entries.join(',')}}`;
  }
  return JSON.stringify(value);
}

function uninstallRecoveryFailure(reason) {
  return {
    kind: 'daecore.lifecycle.uninstall-recovery',
    status: 'failed',
    spawn_allowed: false,
    retryable: false,
    reason,
  };
}

function maintenanceIntentFailure(reason) {
  return {
    kind: 'daecore.lifecycle.maintenance',
    active: true,
    mode: 'maintenance',
    operation: null,
    retryable: true,
    owner_pid: null,
    owner_start_identity: null,
    correlation_id: null,
    reason,
  };
}

function lowerHex(value, length) {
  return (
    typeof value === 'string' &&
    value.length === length &&
    value === value.toLowerCase() &&
    /^[0-9a-f]+$/.test(value)
  );
}

function awareIsoTime(value) {
  return (
    typeof value === 'string' &&
    /(?:Z|[+-]\d{2}:\d{2})$/.test(value) &&
    Number.isFinite(Date.parse(value))
  );
}

function maintenanceIntent() {
  let info;
  try {
    info = JSON.parse(fs.readFileSync(maintenanceIntentFile(), 'utf8'));
  } catch (e) {
    if (e && e.code === 'ENOENT') return null;
    return maintenanceIntentFailure(
      `maintenance intent unavailable: ${e && e.message ? e.message : String(e)}`,
    );
  }
  const keys = [
    'schema_version',
    'operation',
    'owner_pid',
    'owner_start_identity',
    'correlation_id',
    'preexisting_user_disabled',
    'created_at',
    'intent_hash',
  ];
  if (
    !info ||
    typeof info !== 'object' ||
    Array.isArray(info) ||
    Object.keys(info).sort().join('\0') !== keys.slice().sort().join('\0')
  ) {
    return maintenanceIntentFailure(
      'maintenance intent fields do not match the supported schema',
    );
  }
  const fields = { ...info };
  delete fields.intent_hash;
  const actualHash = crypto
    .createHash('sha256')
    .update(canonicalJson(fields), 'utf8')
    .digest('hex');
  if (
    !Number.isInteger(info.schema_version) ||
    info.schema_version !== 1 ||
    typeof info.operation !== 'string' ||
    !info.operation.trim() ||
    info.operation !== info.operation.trim() ||
    !Number.isInteger(info.owner_pid) ||
    info.owner_pid <= 0 ||
    typeof info.owner_start_identity !== 'string' ||
    !info.owner_start_identity.trim() ||
    info.owner_start_identity !== info.owner_start_identity.trim() ||
    !lowerHex(info.correlation_id, 32) ||
    typeof info.preexisting_user_disabled !== 'boolean' ||
    !awareIsoTime(info.created_at) ||
    !lowerHex(info.intent_hash, 64) ||
    info.intent_hash !== actualHash
  ) {
    return maintenanceIntentFailure('maintenance intent failed integrity validation');
  }
  return {
    kind: 'daecore.lifecycle.maintenance',
    active: true,
    mode: 'maintenance',
    operation: info.operation,
    retryable: true,
    owner_pid: info.owner_pid,
    owner_start_identity: info.owner_start_identity,
    correlation_id: info.correlation_id,
    reason: 'durable maintenance intent is active',
  };
}

function maintenanceManifest() {
  let info;
  try {
    info = JSON.parse(fs.readFileSync(maintenanceManifestFile(), 'utf8'));
  } catch (e) {
    if (e && e.code === 'ENOENT') return null;
    return maintenanceIntentFailure(
      `maintenance manifest unavailable: ${e && e.message ? e.message : String(e)}`,
    );
  }
  const refusal = maintenanceIntentFailure(
    'durable maintenance manifest exists without a usable intent',
  );
  if (
    info &&
    typeof info === 'object' &&
    !Array.isArray(info) &&
    typeof info.operation === 'string' &&
    info.operation.trim() &&
    info.operation === info.operation.trim()
  ) {
    refusal.operation = info.operation;
  }
  return refusal;
}

function pidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e && e.code === 'EPERM';
  }
}

function daemonAlive() {
  // The daemon writes daemon.pid as a bare integer string (serving) or
  // {"state":"draining","pid":N} while draining — see daemon/runtime.py. It
  // never writes a port, so the old {pid,port} JSON check matched neither form
  // and always returned false (silently breaking autostart-skip + the outbox
  // flush at prompt-salience-relay.js). Parse both real forms; a draining
  // daemon is not serving.
  let raw;
  try {
    raw = fs.readFileSync(pidFile(), 'utf8').trim();
  } catch {
    return false;
  }
  let pid;
  if (/^\d+$/.test(raw)) {
    pid = Number(raw);
  } else {
    let info;
    try {
      info = JSON.parse(raw);
    } catch {
      return false;
    }
    if (!info || typeof info.pid !== 'number') return false;
    if (info.state === 'draining') return false;
    pid = info.pid;
  }
  return Number.isInteger(pid) && pid > 0 && pidAlive(pid);
}

function lifecycleMaintenance(nowMs = Date.now()) {
  // Node has no stdlib byte-range-lock probe. The Python launcher and `serve`
  // enforce the OS lease authoritatively; this hook observes its heartbeat so
  // it can defer without spawning a child. A crashed owner becomes eligible
  // after the bounded freshness window and can never create a permanent lock.
  let info;
  try {
    info = JSON.parse(fs.readFileSync(lifecycleLockFile(), 'utf8'));
  } catch {
    return null;
  }
  if (!info || info.state !== 'active') return null;
  const heartbeatMs = Number(info.heartbeat_at) * 1000;
  if (!Number.isFinite(heartbeatMs)) return null;
  if (nowMs - heartbeatMs > LIFECYCLE_HEARTBEAT_MAX_AGE_MS) return null;
  if (!pidAlive(info.owner_pid)) return null;
  return {
    kind: 'daecore.lifecycle.maintenance',
    active: true,
    mode: info.mode || null,
    operation: info.operation || null,
    retryable: true,
    owner_pid: Number.isInteger(info.owner_pid) ? info.owner_pid : null,
    owner_start_identity: info.owner_start_identity || null,
    correlation_id: info.correlation_id || null,
    reason: 'lifecycle maintenance/startup lease is active',
  };
}

function uninstallRecovery() {
  let info;
  try {
    info = JSON.parse(fs.readFileSync(uninstallJournalFile(), 'utf8'));
  } catch (e) {
    if (e && e.code === 'ENOENT') return null;
    return uninstallRecoveryFailure(
      `cannot verify uninstall journal: ${e && e.message ? e.message : String(e)}`,
    );
  }
  if (!info || info.schema_version !== 1 || !info.intent || typeof info.plan_hash !== 'string') {
    return uninstallRecoveryFailure('uninstall journal is missing its committed intent');
  }
  const actualHash = crypto
    .createHash('sha256')
    .update(canonicalJson(info.intent), 'utf8')
    .digest('hex');
  if (actualHash !== info.plan_hash) {
    return uninstallRecoveryFailure('uninstall journal plan hash mismatch');
  }
  const scope = info.intent.scope;
  const purge = info.intent.purge;
  const systemRemoval = info.intent.system_removal;
  const completed = info.completed_steps;
  if (
    !['user', 'project', 'all'].includes(scope) ||
    typeof purge !== 'boolean' ||
    typeof systemRemoval !== 'boolean' ||
    systemRemoval !== (scope === 'all') ||
    (purge && scope !== 'all')
  ) {
    return uninstallRecoveryFailure('uninstall journal scope or removal intent is invalid');
  }
  if (
    typeof info.transaction_id !== 'string' || !info.transaction_id ||
    typeof info.created_at !== 'string' ||
    typeof info.updated_at !== 'string' ||
    !Array.isArray(completed) ||
    !completed.every((step) => typeof step === 'string' && step.length > 0)
  ) {
    return uninstallRecoveryFailure('uninstall journal transaction metadata is invalid');
  }
  if (info.phase === 'prepared') {
    if (info.disposition !== 'staged' || completed.length > 0) {
      return uninstallRecoveryFailure('prepared uninstall journal disposition is invalid');
    }
    return null;
  }
  const recoverable = ['committed', 'applying', 'verifying', 'recovery_failed'];
  if (recoverable.includes(info.phase)) {
    if (info.disposition !== 'recovery_required') {
      return uninstallRecoveryFailure('recoverable uninstall journal disposition is invalid');
    }
    if (['user', 'project'].includes(scope)) return null;
    return {
      kind: 'daecore.lifecycle.uninstall-recovery',
      status: 'pending',
      spawn_allowed: false,
      retryable: true,
      transaction_id: info.transaction_id,
      scope: 'all',
      disposition: info.disposition,
      reason: 'committed full uninstall requires automatic recovery',
    };
  }
  if (info.phase === 'complete') {
    const expected = purge ? 'purged' : scope === 'all' ? 'uninstalled' : 'scoped_complete';
    if (!['rolled_back', expected].includes(info.disposition)) {
      return uninstallRecoveryFailure('uninstall journal disposition is inconsistent with intent');
    }
    if (['rolled_back', 'scoped_complete'].includes(info.disposition)) return null;
    return {
      kind: 'daecore.lifecycle.uninstall-recovery',
      status: 'uninstalled',
      spawn_allowed: false,
      retryable: false,
      transaction_id: info.transaction_id || null,
      scope: 'all',
      disposition: info.disposition,
      reason: 'Daecore is uninstalled; run daecore install before startup',
    };
  }
  return uninstallRecoveryFailure('uninstall journal phase or disposition is invalid');
}

function cliCandidates() {
  const rendered = renderedValue(RENDERED_DAECORE);
  return dedupe([
    process.env.DAECORE_CLI,
    rendered,
    'daecore',
  ].filter(Boolean));
}

function dedupe(values) {
  const seen = new Set();
  const out = [];
  for (const value of values) {
    if (seen.has(value)) continue;
    seen.add(value);
    out.push(value);
  }
  return out;
}

function resolveDaecoreCli(env) {
  const checked = [];
  for (const command of cliCandidates()) {
    checked.push(command);
    const check = childProcess.spawnSync(command, ['version'], {
      env,
      stdio: 'ignore',
      windowsHide: true,
      timeout: 5000,
    });
    if (check.status === 0) return { command };
    if (check.error && check.error.code === 'ENOENT') continue;
  }
  return { error: `no Daecore CLI found; checked ${checked.join(', ')}` };
}

function daemonEnv(root = projectDir()) {
  return {
    ...process.env,
    DAECORE_CONFIG: configPath(root),
    DAECORE_DAEMON_HOST: daemonHost(),
    DAECORE_DAEMON_PORT: String(daemonPort()),
    DAECORE_MCP_RATE_LIMIT_PER_MIN: process.env.DAECORE_MCP_RATE_LIMIT_PER_MIN || MCP_RATE_LIMIT_PER_MIN,
  };
}

function spawnBlocker(root) {
  const recovery = uninstallRecovery();
  if (recovery) {
    return {
      spawned: false,
      maintenance: recovery,
      error: 'daemon spawn deferred by Daecore uninstall recovery',
    };
  }
  const intent = maintenanceIntent();
  if (intent) {
    return {
      spawned: false,
      maintenance: intent,
      error: 'daemon spawn deferred while Daecore maintenance is active',
    };
  }
  const manifest = maintenanceManifest();
  if (manifest) {
    return {
      spawned: false,
      maintenance: manifest,
      error: 'daemon spawn deferred while Daecore maintenance is active',
    };
  }
  if (disabled(root)) {
    return {
      spawned: false,
      disabled: true,
      error: 'daemon spawn skipped while Daecore is disabled',
    };
  }
  const maintenance = lifecycleMaintenance();
  if (maintenance) {
    return {
      spawned: false,
      maintenance,
      error: 'daemon spawn deferred while Daecore maintenance is active',
    };
  }
  return null;
}

function spawnDaemonUnchecked(root) {
  const env = daemonEnv(root);
  const resolved = resolveDaecoreCli(env);
  if (!resolved.command) return { spawned: false, error: resolved.error };

  const args = [
    'serve',
    '--host', daemonHost(),
    '--port', String(daemonPort()),
    '--idle-timeout-sec', IDLE_TIMEOUT_SEC,
  ];

  try {
    const child = childProcess.spawn(resolved.command, args, {
      env,
      detached: true,
      stdio: 'ignore',
      windowsHide: true,
      cwd: root,
    });
    child.unref();
    return { spawned: true, pid: child.pid };
  } catch (e) {
    return { spawned: false, error: (e && e.message) || String(e) };
  }
}

function spawnDaemon() {
  const root = projectDir();
  const blocker = spawnBlocker(root);
  if (blocker) return blocker;
  return spawnDaemonUnchecked(root);
}

function daemonServing(timeoutMs = 800) {
  // Prove the *configured* endpoint actually serves Daecore before suppressing a
  // spawn. A live pid alone (daemonAlive) can be a reused pid from a stale
  // pidfile, or a daemon left on a since-changed DAECORE_DAEMON_PORT — either
  // would wrongly skip the spawn the current endpoint needs. pid-liveness stays
  // good enough for the cheaper prompt-hook gating, but not for spawn decisions.
  return new Promise((resolve) => {
    let settled = false;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      resolve(value);
    };
    let req;
    try {
      req = http.get(
        { host: daemonHost(), port: daemonPort(), path: '/health', timeout: timeoutMs },
        (res) => {
          res.resume();
          finish(res.statusCode === 200);
        },
      );
    } catch {
      finish(false);
      return;
    }
    req.on('error', () => finish(false));
    req.on('timeout', () => {
      req.destroy();
      finish(false);
    });
  });
}

async function run() {
  if (!daemonAutostartEnabled()) return null;
  const root = projectDir();
  const blocker = spawnBlocker(root);
  if (blocker) {
    if (blocker.disabled) return null;
    return {
      maintenance: blocker.maintenance,
      stderr: `${JSON.stringify(blocker.maintenance)}\n`,
    };
  }
  // Skip the spawn only when the configured endpoint is actually serving — see
  // daemonServing(). A reused pid or a daemon on a since-changed port must NOT
  // suppress the spawn the current endpoint needs. This path is opt-in because
  // the MCP launcher is the default daemon autostart owner.
  if (await daemonServing()) return null;
  const res = spawnDaemonUnchecked(root);
  if (res.spawned) {
    return {
      stderr: `[daecore-daemon] startup requested pid=${res.pid} on ${daemonHost()}:${daemonPort()} (central readiness pending; idle-timeout ${IDLE_TIMEOUT_SEC}s)\n`,
    };
  }
  return { stderr: `[daecore-daemon] auto-spawn skipped: ${res.error}\n` };
}

module.exports = {
  daemonAlive,
  daemonAutostartEnabled,
  daemonEnv,
  daemonHost,
  daemonPort,
  daemonServing,
  disabled,
  cliCandidates,
  lifecycleLockFile,
  lifecycleMaintenance,
  maintenanceIntent,
  maintenanceIntentFile,
  maintenanceManifest,
  maintenanceManifestFile,
  uninstallJournalFile,
  uninstallRecovery,
  pidAlive,
  resolveDaecoreCli,
  run,
  spawnDaemon,
};

if (require.main === module) {
  run()
    .then((res) => {
      if (res && res.stderr) process.stderr.write(res.stderr);
      process.exit(0);
    })
    .catch(() => process.exit(0));
}
