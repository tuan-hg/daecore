#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.session-daemon-autostart@1
'use strict';

const path = require('node:path');
const fs = require('node:fs');
const childProcess = require('node:child_process');
const os = require('node:os');

const RENDERED_PYTHON = '{{python_executable}}';
// User-scope setup renders this empty; project-scope setup may bake an explicit config path.
const RENDERED_CONFIG = '{{config_path}}';
const RENDERED_HOST = '{{daemon_bind_host}}';
const RENDERED_PORT = '{{daemon_port}}';
const IDLE_TIMEOUT_SEC = '3600';

function renderedValue(value) {
  if (!value || /^\{\{.*\}\}$/.test(value)) return '';
  return value;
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
  let raw;
  try {
    raw = fs.readFileSync(pidFile(), 'utf8');
  } catch {
    return false;
  }
  let info;
  try {
    info = JSON.parse(raw);
  } catch {
    return false;
  }
  if (!info || typeof info.pid !== 'number') return false;
  if (info.port !== daemonPort()) return false;
  return pidAlive(info.pid);
}

function pythonCandidates() {
  const rendered = renderedValue(RENDERED_PYTHON);
  const renderedPythonw = pythonwSibling(rendered);
  const home = os.homedir();
  return dedupe([
    process.env.DAECORE_PYTHON,
    renderedPythonw,
    rendered,
    path.join(home, 'pipx', 'venvs', 'daecore', 'Scripts', 'pythonw.exe'),
    path.join(home, 'pipx', 'venvs', 'daecore', 'Scripts', 'python.exe'),
    path.join(home, '.local', 'share', 'pipx', 'venvs', 'daecore', 'bin', 'python'),
    'python',
    'python3',
  ].filter(Boolean));
}

function pythonwSibling(pyExe) {
  if (!pyExe || process.platform !== 'win32') return '';
  if (path.basename(pyExe).toLowerCase() !== 'python.exe') return '';
  return path.join(path.dirname(pyExe), 'pythonw.exe');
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

function resolvePython(env) {
  const checked = [];
  for (const pyExe of pythonCandidates()) {
    checked.push(pyExe);
    const check = childProcess.spawnSync(pyExe, ['-c', 'import daecore'], {
      env,
      stdio: 'ignore',
      windowsHide: true,
      timeout: 5000,
    });
    if (check.status === 0) return { pyExe };
    if (check.error && check.error.code === 'ENOENT') continue;
  }
  return { error: `no Daecore-capable Python found; checked ${checked.join(', ')}` };
}

function daemonEnv(root = projectDir()) {
  return {
    ...process.env,
    DAECORE_CONFIG: configPath(root),
    DAECORE_DAEMON_HOST: daemonHost(),
    DAECORE_DAEMON_PORT: String(daemonPort()),
  };
}

function spawnDaemon() {
  const root = projectDir();
  const env = daemonEnv(root);
  const resolved = resolvePython(env);
  if (!resolved.pyExe) return { spawned: false, error: resolved.error };

  const args = [
    '-m', 'daecore',
    'serve',
    '--host', daemonHost(),
    '--port', String(daemonPort()),
    '--idle-timeout-sec', IDLE_TIMEOUT_SEC,
  ];

  try {
    const child = childProcess.spawn(resolved.pyExe, args, {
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

function run() {
  if (process.env.DAECORE_DAEMON_AUTOSTART === '0') return null;
  if (disabled()) return null;
  if (daemonAlive()) return null;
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
  daemonEnv,
  daemonHost,
  daemonPort,
  disabled,
  pidAlive,
  pythonCandidates,
  resolvePython,
  run,
  spawnDaemon,
};

if (require.main === module) {
  const res = run();
  if (res && res.stderr) process.stderr.write(res.stderr);
  process.exit(0);
}
