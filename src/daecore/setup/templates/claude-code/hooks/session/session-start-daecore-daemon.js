#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.session-daemon-autostart@1
'use strict';

const path = require('node:path');
const fs = require('node:fs');
const childProcess = require('node:child_process');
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

function spawnDaemon() {
  const root = projectDir();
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
  if (disabled()) return null;
  // Skip the spawn only when the configured endpoint is actually serving — see
  // daemonServing(). A reused pid or a daemon on a since-changed port must NOT
  // suppress the spawn the current endpoint needs. This path is opt-in because
  // the MCP launcher is the default daemon autostart owner.
  if (await daemonServing()) return null;
  const res = spawnDaemon();
  if (res.spawned) {
    return {
      stderr: `[daecore-daemon] spawned pid=${res.pid} on ${daemonHost()}:${daemonPort()} (idle-timeout ${IDLE_TIMEOUT_SEC}s)\n`,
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
