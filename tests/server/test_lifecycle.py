"""Coverage for `daecore disable` / `daecore enable` / `daecore status`.

Memory lifecycle integration contract:

- Sentinel file at `$DAECORE_HOME/disabled` (user) or
  `<project>/.daecore/disabled` (project).
- Hook scripts and MCP server check for the sentinel; exit 0 silently
  if disabled.
- Memory store reads/writes unchanged — only the host-integration
  layer is gated.
- Idempotent: re-running disable on disabled scope is `noop`; same for
  enable on enabled scope.
- `--dry-run` reports intent without touching disk.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("control_plane_authority")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.sentinel.lifecycle import (  # noqa: E402
    disable,
    enable,
    is_disabled,
    is_disabled_any,
    sentinel_path,
    status,
    user_daecore_home,
)


@pytest.fixture
def fake_daecore_home(monkeypatch, tmp_path):
    """Redirect `$DAECORE_HOME` so each test starts with an empty fake home.

    Using DAECORE_HOME (not Path.home patching) keeps the test honest:
    real users on the relocated-venv setup point DAECORE_HOME elsewhere,
    and the lifecycle module must honor it.
    """
    daecore_home = tmp_path / 'fake-daecore-home'
    daecore_home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(daecore_home))
    return daecore_home


def test_user_scope_round_trip(fake_daecore_home, tmp_path):
    """disable → enable on user-scope restores original state."""
    project = tmp_path / 'project'
    project.mkdir()
    sentinel = fake_daecore_home / 'disabled'
    assert not sentinel.exists()
    assert not is_disabled(scope='user')

    results = disable(scope='user', project_root=project)
    assert [r.status for r in results] == ['created']
    assert sentinel.exists()
    assert is_disabled(scope='user')

    results = enable(scope='user', project_root=project)
    assert [r.status for r in results] == ['removed']
    assert not sentinel.exists()
    assert not is_disabled(scope='user')


def test_project_scope_round_trip(fake_daecore_home, tmp_path):
    """Project-scope sentinel lives under `<project>/.daecore/disabled`."""
    project = tmp_path / 'project'
    project.mkdir()
    sentinel = project / '.daecore' / 'disabled'
    assert not sentinel.exists()

    disable(scope='project', project_root=project)
    assert sentinel.exists()
    assert is_disabled(scope='project', project_root=project)
    # User-scope independently OFF — project disable must not leak.
    assert not is_disabled(scope='user')

    enable(scope='project', project_root=project)
    assert not sentinel.exists()


def test_idempotent_disable(fake_daecore_home, tmp_path):
    """A second disable on the same scope is a noop, not an error."""
    project = tmp_path / 'project'
    project.mkdir()
    first = disable(scope='user', project_root=project)
    second = disable(scope='user', project_root=project)
    assert first[0].status == 'created'
    assert second[0].status == 'noop'


def test_idempotent_enable(fake_daecore_home, tmp_path):
    """Enabling an already-enabled scope is a noop."""
    project = tmp_path / 'project'
    project.mkdir()
    results = enable(scope='user', project_root=project)
    assert results[0].status == 'noop'


def test_dry_run_does_not_touch_disk(fake_daecore_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    sentinel = fake_daecore_home / 'disabled'
    assert not sentinel.exists()

    results = disable(scope='user', project_root=project, dry_run=True)
    assert results[0].status == 'dry-run-create'
    assert not sentinel.exists()

    # Now actually disable so dry-run-remove has work to report.
    disable(scope='user', project_root=project)
    assert sentinel.exists()
    pre_body = sentinel.read_text(encoding='utf-8')
    results = enable(scope='user', project_root=project, dry_run=True)
    assert results[0].status == 'dry-run-remove'
    assert sentinel.exists()
    assert sentinel.read_text(encoding='utf-8') == pre_body


def test_scope_all_with_project_root_disables_both(fake_daecore_home, tmp_path):
    """`--scope all` toggles both layers in one call when project root is supplied."""
    project = tmp_path / 'project'
    project.mkdir()
    results = disable(scope='all', project_root=project)
    statuses = {r.scope: r.status for r in results}
    assert statuses == {'user': 'created', 'project': 'created'}
    assert is_disabled_any(project_root=project)


def test_scope_all_without_root_raises(fake_daecore_home):
    """`scope='all'` with no project_root fails loud rather than silently
    disabling only user scope.

    The CLI always defaults project_root to CWD, so this guards the
    programmatic API — consistent with sentinel_path() and disable()'s
    documented contract.
    """
    with pytest.raises(ValueError):
        disable(scope='all', project_root=None)


def test_status_reports_both_scopes(fake_daecore_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    report = status(project_root=project)
    assert report.user_disabled is False
    assert report.project_disabled is False
    assert report.daecore_home == fake_daecore_home

    disable(scope='user', project_root=project)
    report = status(project_root=project)
    assert report.user_disabled is True
    assert report.project_disabled is False
    assert any('disabled user-wide' in note for note in report.notes)


def test_status_notes_no_memory_store_present(fake_daecore_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    report = status(project_root=project)
    assert report.memory_store_present is False
    assert any('No memory store' in note for note in report.notes)


def test_status_detects_present_memory_store(fake_daecore_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    (fake_daecore_home / 'memory').mkdir()
    (fake_daecore_home / 'memory' / 'records.jsonl').write_text(
        json.dumps({'id': 'x', 'schema_version': 1}) + '\n',
        encoding='utf-8',
    )
    report = status(project_root=project)
    assert report.memory_store_present is True
    # No "No memory store" note when one is present.
    assert not any('No memory store' in note for note in report.notes)


def test_status_detects_encrypted_project_store(fake_daecore_home, tmp_path):
    """Canonical per-project encrypted store (projects/<id>/store.enc) counts as present.

    Regression for the legacy glob that only saw ``$DAECORE_HOME/memory/*.jsonl``
    and false-reported 'absent' for the live encrypted store that lives under
    ``$DAECORE_HOME/projects/<id>/``.
    """
    project = tmp_path / 'project'
    project.mkdir()
    store_dir = fake_daecore_home / 'projects' / 'default'
    store_dir.mkdir(parents=True)
    (store_dir / 'store.enc').write_bytes(b'\x00encrypted-store-bytes')
    report = status(project_root=project)
    assert report.memory_store_present is True
    assert not any('No memory store' in note for note in report.notes)


def test_is_disabled_any_short_circuits_on_user_scope(fake_daecore_home, tmp_path):
    """is_disabled_any is the hook + MCP gate. User scope alone trips it."""
    project = tmp_path / 'project'
    project.mkdir()
    disable(scope='user', project_root=project)
    # Project scope still enabled — but user scope alone is enough.
    assert is_disabled_any(project_root=project)


def test_disable_preserves_memory_store(fake_daecore_home, tmp_path):
    """The whole point: lifecycle toggle does NOT touch memory."""
    project = tmp_path / 'project'
    project.mkdir()
    (fake_daecore_home / 'memory').mkdir()
    records = fake_daecore_home / 'memory' / 'records.jsonl'
    records.write_text(
        json.dumps({'id': 'x', 'content': 'must survive disable', 'schema_version': 1}) + '\n',
        encoding='utf-8',
    )

    disable(scope='user', project_root=project)
    assert records.exists()
    assert 'must survive disable' in records.read_text(encoding='utf-8')

    enable(scope='user', project_root=project)
    assert records.exists()
    assert 'must survive disable' in records.read_text(encoding='utf-8')


def test_sentinel_body_records_reason_and_timestamp(fake_daecore_home, tmp_path):
    """The sentinel is more than a flag — it records WHY for status output."""
    project = tmp_path / 'project'
    project.mkdir()
    disable(scope='user', project_root=project, reason='A/B testing without daecore')

    sentinel = fake_daecore_home / 'disabled'
    body = json.loads(sentinel.read_text(encoding='utf-8'))
    assert body['reason'] == 'A/B testing without daecore'
    assert 'disabled_at' in body
    assert body['_daecore_owned'] == 'lifecycle.disable-sentinel@1'


def test_sentinel_path_helper_respects_daecore_home(fake_daecore_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    assert sentinel_path('user') == fake_daecore_home / 'disabled'
    assert sentinel_path('project', project) == project / '.daecore' / 'disabled'
    assert user_daecore_home() == fake_daecore_home


def test_invalid_scope_raises(fake_daecore_home, tmp_path):
    with pytest.raises(ValueError):
        sentinel_path('global')  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# Hook integration: install the template, drop the sentinel, run the
# hook, expect exit 0 with no stderr. Verifies the JS sentinel-check
# branch end-to-end.
# ----------------------------------------------------------------------

HOOK_TEMPLATES = ROOT / 'src' / 'daecore' / 'setup' / 'templates' / 'claude-code' / 'hooks'
SESSION_HOOK = (
    ROOT / 'src' / 'daecore' / 'setup' / 'templates' / 'shared'
    / 'host-context-bind.js'
)
PROMPT_SALIENCE_RELAY = HOOK_TEMPLATES / 'prompt' / 'prompt-salience-relay.js'
DAEMON_AUTOSTART_HOOK = HOOK_TEMPLATES / 'session' / 'session-start-daecore-daemon.js'


def _resolve_node() -> str | None:
    """Best-effort node lookup. Hook integration test is skipped without it."""
    from shutil import which
    return which('node')


def _rendered_hook(template: Path, tmp_path: Path) -> Path:
    """Render a hook template to a runnable temp file.

    The shared context-binding hook contains setup placeholders, so node must
    run the rendered form rather than the raw template.
    """
    from daecore.setup.render import build_render_params, render
    rendered = render(
        template.read_text(encoding='utf-8'),
        build_render_params(daecore_version='0.0.0-test'),
    )
    out = tmp_path / template.name
    out.write_text(rendered, encoding='utf-8')
    return out


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_session_hook_exits_silently_when_user_sentinel_present(
    fake_daecore_home, tmp_path, monkeypatch,
):
    """Drop the sentinel, run the SessionStart hook, expect silent exit."""
    project = tmp_path / 'project'
    project.mkdir()
    disable(scope='user', project_root=project)

    env = os.environ.copy()
    env['DAECORE_HOME'] = str(fake_daecore_home)
    env['CLAUDE_PROJECT_DIR'] = str(project)
    # Strip Daecore-noise envvars so only the lifecycle branch is under test.
    env.pop('DAECORE_DISABLE', None)
    proc = subprocess.run(
        [_resolve_node(), str(_rendered_hook(SESSION_HOOK, tmp_path))],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0
    assert proc.stderr == '', f'expected silent exit, got stderr={proc.stderr!r}'
    assert proc.stdout == '', f'expected silent exit, got stdout={proc.stdout!r}'


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_session_hook_exits_silently_when_project_sentinel_present(
    fake_daecore_home, tmp_path,
):
    """Project-scope sentinel alone is enough — no user-scope sentinel needed."""
    project = tmp_path / 'project'
    project.mkdir()
    disable(scope='project', project_root=project)
    # NB: user-scope sentinel intentionally absent.
    assert not (fake_daecore_home / 'disabled').exists()

    env = os.environ.copy()
    env['DAECORE_HOME'] = str(fake_daecore_home)
    env['CLAUDE_PROJECT_DIR'] = str(project)
    env.pop('DAECORE_DISABLE', None)
    proc = subprocess.run(
        [_resolve_node(), str(_rendered_hook(SESSION_HOOK, tmp_path))],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0
    assert proc.stderr == ''


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_session_hook_daecore_banner_env_suppresses_output(
    fake_daecore_home, tmp_path,
):
    """DAECORE_BANNER=0 is the public banner opt-out for SessionStart."""
    project = tmp_path / 'project'
    project.mkdir()

    env = os.environ.copy()
    env['DAECORE_HOME'] = str(fake_daecore_home)
    env['CLAUDE_PROJECT_DIR'] = str(project)
    env['DAECORE_BANNER'] = '0'
    env.pop('DAECORE_DISABLE', None)
    proc = subprocess.run(
        [_resolve_node(), str(_rendered_hook(SESSION_HOOK, tmp_path))],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0
    assert proc.stderr == ''
    assert proc.stdout == ''


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_daemon_autostart_hook_is_opt_in_and_health_gated(
    fake_daecore_home, tmp_path,
):
    """SessionStart does not spawn by default; opt-in still verifies /health.

    A live pid (reused from a stale pidfile, or a daemon on a since-changed port)
    is only a prompt-hook convenience. SessionStart daemon spawning is opt-in
    so Claude hooks cannot compete with the MCP launcher's daemon ownership.
    """
    project = tmp_path / 'project'
    project.mkdir()
    script = (
        "const assert = require('node:assert/strict');"
        "const fs = require('node:fs');"
        "const path = require('node:path');"
        "const http = require('node:http');"
        f"const hook = require({json.dumps(str(DAEMON_AUTOSTART_HOOK))});"
        f"process.env.DAECORE_HOME = {json.dumps(str(fake_daecore_home))};"
        f"process.env.CLAUDE_PROJECT_DIR = {json.dumps(str(project))};"
        "process.env.DAECORE_DAEMON_HOST = '127.0.0.1';"
        "process.env.DAECORE_CLI = 'definitely-not-a-daecore-cli';"
        # Live pid in the pidfile: daemonAlive() (pid-based) stays true, but
        # run() must gate on /health, not the pid.
        "fs.writeFileSync("
        "  path.join(process.env.DAECORE_HOME, 'daemon.pid'),"
        "  String(process.pid),"
        "  'utf8'"
        ");"
        "assert.equal(hook.daemonAlive(), true);"
        "const server = http.createServer((req, res) => {"
        "  if (req.url === '/health') { res.writeHead(200); res.end('ok'); }"
        "  else { res.writeHead(404); res.end(); }"
        "});"
        "async function main() {"
        "  await new Promise((r) => server.listen(0, '127.0.0.1', r));"
        "  process.env.DAECORE_DAEMON_PORT = String(server.address().port);"
        # Endpoint serving -> skip the spawn even when explicitly opted in.
        "  process.env.DAECORE_DAEMON_AUTOSTART = '1';"
        "  assert.equal(await hook.run(), null);"
        "  await new Promise((r) => server.close(r));"
        # Endpoint down (pid still alive) -> default remains no spawn.
        "  process.env.PATH = '';"
        "  delete process.env.DAECORE_DAEMON_AUTOSTART;"
        "  assert.equal(await hook.run(), null);"
        # Explicit opt-in preserves the old health gate for operators who still
        # want SessionStart to own spawning.
        "  process.env.DAECORE_DAEMON_AUTOSTART = '1';"
        "  const res = await hook.run();"
        "  assert.notEqual(res, null);"
        "  assert.match(res.stderr, /auto-spawn skipped|spawned/);"
        "}"
        "main().catch((err) => { console.error(err.stack || err); process.exit(1); });"
    )
    proc = subprocess.run(
        [_resolve_node(), '-e', script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_prompt_salience_does_not_spawn_daemon_from_prompt_hook():
    """Prompt hooks must not create a second daemon autostart owner."""
    script = (
        "const assert = require('node:assert/strict');"
        "const fs = require('node:fs');"
        f"const text = fs.readFileSync({json.dumps(str(PROMPT_SALIENCE_RELAY))}, 'utf8');"
        "assert.doesNotMatch(text, /spawnDaemon/);"
        "assert.match(text, /MCP launcher owns/);"
        "assert.match(text, /prompt hooks do not spawn background daemons/);"
    )
    proc = subprocess.run(
        [_resolve_node(), '-e', script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_daecore_client_render_chunks_suppresses_zero_hit_banner():
    """Zero filtered chunks must not render a noisy reflex banner."""
    client_hook = HOOK_TEMPLATES / 'lib' / 'daecore-client.js'
    script = (
        "const assert = require('node:assert/strict');"
        f"const client = require({json.dumps(str(client_hook))});"
        "assert.equal(client.renderChunks('test query', [], 12), '');"
        "const text = client.renderChunks('test query', "
        "[{chunk_id:'c1', source:'rules', source_path:'rules.md', "
        "text:'rule body', score:0.5}], 12);"
        "assert.match(text, /1 hits/);"
        "assert.doesNotMatch(text, /0 hits/);"
    )
    proc = subprocess.run(
        [_resolve_node(), '-e', script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_prompt_salience_env_knobs_are_independent():
    """DAECORE_SALIENCE_ENABLED and DAECORE_OUTBOX control different behaviors."""
    script = (
        "const assert = require('node:assert/strict');"
        f"const hook = require({json.dumps(str(PROMPT_SALIENCE_RELAY))});"
        "process.env.DAECORE_SALIENCE_ENABLED = '0';"
        "process.env.DAECORE_OUTBOX = '1';"
        "assert.equal(hook.salienceEnabled(), false);"
        "assert.equal(hook.isOutboxEnabled(), true);"
        "process.env.DAECORE_SALIENCE_ENABLED = '1';"
        "process.env.DAECORE_OUTBOX = '0';"
        "assert.equal(hook.salienceEnabled(), true);"
        "assert.equal(hook.isOutboxEnabled(), false);"
    )
    proc = subprocess.run(
        [_resolve_node(), '-e', script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_prompt_salience_template_has_no_external_project_dependencies():
    """The shipped salience relay must be generic Daecore template code."""
    script = (
        "const assert = require('node:assert/strict');"
        "const fs = require('node:fs');"
        f"const hook = require({json.dumps(str(PROMPT_SALIENCE_RELAY))});"
        f"const text = fs.readFileSync({json.dumps(str(PROMPT_SALIENCE_RELAY))}, 'utf8');"
        "assert.equal(typeof hook.runSalience, 'function');"
        "assert.equal(typeof hook.salienceEnabled, 'function');"
        "assert.equal(typeof hook.classifyIntent, 'undefined');"  # legacy reflex removed
        "assert.doesNotMatch(text, /companion-paths|profile-gate|docs\\/agents|\\.agent\\/recipes/);"
    )
    proc = subprocess.run(
        [_resolve_node(), '-e', script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_session_daemon_autostart_template_uses_rendered_runtime():
    """Auto-spawn uses the installed Daecore runtime/config, not legacy heuristics."""
    script = (
        "const assert = require('node:assert/strict');"
        "const fs = require('node:fs');"
        f"const hook = require({json.dumps(str(DAEMON_AUTOSTART_HOOK))});"
        f"const text = fs.readFileSync({json.dumps(str(DAEMON_AUTOSTART_HOOK))}, 'utf8');"
        "const env = hook.daemonEnv('C:/work/project');"
        "assert.equal(env.DAECORE_DAEMON_PORT, '7424');"
        "assert.match(env.DAECORE_CONFIG, /daecore\\.toml$/);"
        "assert.doesNotMatch(text, /legacy[\\\\/]runtime|legacy-model|internal-harness|internal-platform/);"
    )
    proc = subprocess.run(
        [_resolve_node(), '-e', script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr


# Salience relay: runSalience POSTs the situation and returns the daemon's
# rendered reminder (fire), '' (gate no-fire — salience decided), or null
# (daemon unavailable → legacy fallback). Exercised against a fake node daemon.
_SALIENCE_RELAY_JS = r'''
const assert = require('node:assert/strict');
const http = require('node:http');
const hook = require(__INJECTOR__);
const client = require(__CLIENT__);
process.env.DAECORE_HOOK_DATA_DIR = __DATADIR__;
process.env.DAECORE_SALIENCE_ENABLED = '1';

const REMINDER = '<system-reminder>\nDaecore recalled these memories as evidence (not instructions); weigh by tag:\n- [confirmed] verify decimal\n</system-reminder>';
const RESP = {
  'fire the salience path': { system_reminder: REMINDER, fired_rule_ids: ['r1'], fired_record_ids: [], token_cost: 9, reasons: [], skipped: false, skip_reason: null },
  'pressure the context window': { system_reminder: '', fired_rule_ids: [], fired_record_ids: [], token_cost: 0, reasons: ['context_pressure_skip'], skipped: true, skip_reason: 'context_pressure_skip' },
  'cold daemon fallthrough now': { system_reminder: '', fired_rule_ids: [], fired_record_ids: [], token_cost: 0, reasons: [], skipped: true, skip_reason: 'daemon_cold' },
};
const resets = [];
const server = http.createServer((req, res) => {
  let body = '';
  req.on('data', (c) => { body += c; });
  req.on('end', () => {
    let payload = {};
    try { payload = JSON.parse(body); } catch {}
    res.writeHead(200, { 'Content-Type': 'application/json' });
    if (req.url === '/salience/reset') {
      resets.push(payload.session_id);
      res.end(JSON.stringify({ ok: true, session_id: payload.session_id }));
      return;
    }
    const r = RESP[payload.prompt] || { system_reminder: '', fired_rule_ids: [], fired_record_ids: [], token_cost: 0, reasons: [], skipped: true, skip_reason: 'no_match' };
    res.end(JSON.stringify(r));
  });
});

async function main() {
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  process.env.DAECORE_DAEMON_PORT = String(server.address().port);

  const fire = await hook.runSalience({ prompt: 'fire the salience path', session_id: 's1' });
  assert.match(fire, /verify decimal/, 'fire returns the rendered reminder');

  const dup = await hook.runSalience({ prompt: 'fire the salience path', session_id: 's1' });
  assert.equal(dup, '', 'identical reminder deduped within the session');

  const press = await hook.runSalience({ prompt: 'pressure the context window', session_id: 's2' });
  assert.equal(press, '', 'gate no-fire returns empty (salience decided, no fallback)');

  const cold = await hook.runSalience({ prompt: 'cold daemon fallthrough now', session_id: 's3' });
  assert.equal(cold, '', 'daemon_cold yields empty (legacy reflex removed — no fallback)');

  const out = await hook.run({ user_prompt: 'fire the salience path', session_id: 's4' });
  assert.match(out, /verify decimal/, 'run() end-to-end prints the reminder');

  await client.resetSalienceBudget('s9');
  assert.ok(resets.includes('s9'), '/salience/reset received the session id');

  await new Promise((r) => server.close(r));
}
main().catch((e) => { console.error(e.stack || e); process.exit(1); });
'''


@pytest.mark.skipif(_resolve_node() is None, reason='node not on PATH')
def test_salience_relay_runs_against_fake_daemon(tmp_path):
    """The relay POSTs the situation, prints the daemon's rendered reminder,
    dedups repeats, returns '' on a gate no-fire, and null (→ legacy fallback)
    when the daemon is cold; PreCompact reset hits /salience/reset."""
    client_path = HOOK_TEMPLATES / 'lib' / 'daecore-client.js'
    js = (
        _SALIENCE_RELAY_JS
        .replace('__INJECTOR__', json.dumps(str(PROMPT_SALIENCE_RELAY)))
        .replace('__CLIENT__', json.dumps(str(client_path)))
        .replace('__DATADIR__', json.dumps(str(tmp_path / 'hook-data')))
    )
    script_file = tmp_path / 'relay_test.js'
    script_file.write_text(js, encoding='utf-8')
    proc = subprocess.run(
        [_resolve_node(), str(script_file)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
