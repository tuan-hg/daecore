"""The hook manifest is the only inventory of managed executable hooks.

The predecessor of this file scraped string literals out of ``plan.py`` and
``detection.py``. That guard could only see the surfaces it happened to parse,
which is how install's orphan search kept a four-entry subdirectory tuple and
Doctor kept watching the retired Stop hook: neither literal lived where the
scraper looked.

Everything here compares *data* — manifest entries against parsed host patch
templates, and manifest entries against the sets the live planning, uninstall,
detection, and Doctor functions actually produce. A consumer that stops
deriving from the manifest fails an exact-set assertion rather than escaping
notice.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from daecore import _version
from daecore.setup import template_root
from daecore.setup.cli import HOST_NAMES
from daecore.setup.config import load_setup_config
from daecore.setup.detection import detect_all, detect_project_scope_artefacts
from daecore.setup.hook_manifest import (
    ACTIVE_HOOKS,
    ALL_HOOKS,
    RETIRED_HOOKS,
    ManagedHook,
    active_hooks,
    hook_path,
    managed_hooks,
    registrations,
    source_path,
)
from daecore.setup.install.apply import _autofix_orphans
from daecore.setup.install.planning import _orphan_target_filenames
from daecore.setup.plan import build_plan
from daecore.setup.render import build_render_params
from daecore.setup.sentinel_drift import (
    SentinelFixAction,
    collect_setup_sentinel_issues,
    iter_hook_target_paths,
)
from daecore.setup.uninstall import build_uninstall_plan

_CLAUDE_PATCH = template_root() / 'claude-code' / 'settings.json.patch'
_CURSOR_PATCH = template_root() / 'cursor' / 'hooks.json.patch'
_CODEX_PATCH = template_root() / 'codex' / 'config.toml.patch'

_HOOKS_ROOT_REF = re.compile(
    r'\{\{(?:claude|cursor)_hooks_root\}\}/([^"\s]+\.(?:js|mjs|py|sh))'
)


def _patch_ops(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding='utf-8')).get('patches', [])


def _registered_targets(path: Path, prefix: str) -> set[str]:
    """Every executable a patch's upsert ops invoke, as a manifest target."""
    found: set[str] = set()
    for op in _patch_ops(path):
        if op.get('op') != 'upsert-by-sentinel':
            continue
        value = op.get('value') or {}
        commands = [
            hook.get('command', '') for hook in value.get('hooks', [])
        ] or [value.get('command', '')]
        for command in commands:
            found.update(f'{prefix}{rel}' for rel in _HOOKS_ROOT_REF.findall(command))
    return found


def _patch_sentinels(path: Path, operation: str) -> set[str]:
    return {
        op['sentinel'] for op in _patch_ops(path)
        if op.get('op') == operation and op.get('sentinel')
    }


def _uninstall_hook_targets(scope: str, project_root: Path) -> set[Path]:
    return {
        item.target_path
        for item in build_uninstall_plan(project_root, scope=scope)
        if item.kind == 'delete-file'
    }


# --------------------------------------------------------------- manifest data


def test_every_active_hook_ships_a_readable_packaged_source():
    """Filesystem proof the import-time data checks deliberately do not do."""
    missing = sorted(
        entry.target for entry in ACTIVE_HOOKS if not source_path(entry).is_file()
    )
    assert missing == [], (
        f'active hook declares a source absent from the packaged tree: {missing}'
    )


def test_every_packaged_hook_template_is_claimed_by_the_manifest():
    """No hook script ships that nothing installs — the reverse of the above.

    Covers the shared bind template too, not only the per-host tree: one
    orphaned payload there would otherwise ride along in every wheel.
    """
    roots = (template_root() / 'claude-code' / 'hooks', template_root() / 'shared')
    packaged = {
        path.relative_to(template_root()).as_posix()
        for root in roots
        for path in root.rglob('*.js')
    }
    claimed = {entry.source for entry in ACTIVE_HOOKS}
    assert sorted(packaged - claimed) == [], (
        'packaged hook scripts no manifest entry deploys (dead payload in the '
        f'wheel): {sorted(packaged - claimed)}'
    )


def test_the_installed_file_carries_the_ownership_key_the_manifest_declares():
    """The manifest's key is the file's own sentinel, not a parallel label."""
    mismatched = []
    for entry in ACTIVE_HOOKS:
        text = source_path(entry).read_text(encoding='utf-8')
        match = re.search(r'_daecore_owned:\s*(\S+)', text)
        assert match is not None, f'{entry.source} carries no ownership line'
        declared = match.group(1)
        if declared == '{{host_hook_sentinel}}':
            continue  # rendered per host from the shared bind template
        if declared != f'{entry.ownership_key}@1':
            mismatched.append((entry.target, declared, entry.ownership_key))
    assert mismatched == [], (
        f'manifest ownership key disagrees with the shipped file: {mismatched}'
    )


def test_manifest_keys_agree_with_the_sentinel_registry():
    """The two authorities own different things and must not disagree.

    The sentinel registry owns key VERSIONS and which keys are retired; the
    manifest owns filesystem targets. An active hook whose key the registry
    calls retired (or does not know at all) would install a file Doctor then
    refuses to verify.
    """
    from daecore.sentinel import SentinelRegistry

    registry = SentinelRegistry()
    known = {str(key) for key in registry.all_items()}
    retired_keys = {str(key) for key in registry.retired_keys()}

    for entry in ACTIVE_HOOKS:
        assert entry.ownership_key in known, (
            f'{entry.target} declares unregistered sentinel {entry.ownership_key}'
        )
        assert entry.ownership_key not in retired_keys, (
            f'{entry.target} is active but its sentinel is retired'
        )
    for entry in RETIRED_HOOKS:
        assert entry.ownership_key in retired_keys, (
            f'{entry.target} is a tombstone but its sentinel is not retired; '
            'cleanup validates against the frozen retired version'
        )


def test_active_and_retired_are_disjoint_states():
    active = {(e.host, e.target) for e in ACTIVE_HOOKS}
    retired = {(e.host, e.target) for e in RETIRED_HOOKS}
    assert active & retired == set()
    assert all(e.source is not None for e in ACTIVE_HOOKS)
    assert all(e.source is None for e in RETIRED_HOOKS)
    assert len(ALL_HOOKS) == len(ACTIVE_HOOKS) + len(RETIRED_HOOKS)


# ------------------------------------------------------- registration symmetry


def test_claude_patch_registers_exactly_the_manifest_targets():
    registered = _registered_targets(_CLAUDE_PATCH, 'hooks/')
    declared = {
        entry.target for entry, _reg in registrations('claude')
        if entry in ACTIVE_HOOKS
    }
    assert registered == declared, (
        'settings.json.patch and the hook manifest disagree about which '
        f'executables Claude is wired to invoke: only in patch={registered - declared}, '
        f'only in manifest={declared - registered}'
    )


def test_claude_patch_sentinels_and_pointers_match_the_manifest():
    upserted = _patch_sentinels(_CLAUDE_PATCH, 'upsert-by-sentinel')
    declared = {
        reg.sentinel for entry, reg in registrations('claude')
        if entry in ACTIVE_HOOKS
    }
    assert upserted == declared

    pointer_by_sentinel = {
        op['sentinel']: op['path']
        for op in _patch_ops(_CLAUDE_PATCH)
        if op.get('op') == 'upsert-by-sentinel'
    }
    for entry, reg in registrations('claude'):
        if entry not in ACTIVE_HOOKS:
            continue
        assert pointer_by_sentinel[reg.sentinel] == reg.pointer, (
            f'{entry.target} is registered at {pointer_by_sentinel[reg.sentinel]} '
            f'but the manifest records {reg.pointer}'
        )


def test_a_retired_hook_is_removed_by_the_patch_and_never_upserted():
    removed = _patch_sentinels(_CLAUDE_PATCH, 'remove-by-sentinel')
    upserted = _patch_sentinels(_CLAUDE_PATCH, 'upsert-by-sentinel')
    for entry in RETIRED_HOOKS:
        if entry.host != 'claude' or entry.registration is None:
            continue
        assert entry.registration.sentinel in removed, (
            f'retired hook {entry.target} is not unregistered by the patch; its '
            'settings block would survive an update'
        )
        assert entry.registration.sentinel not in upserted


def test_cursor_and_codex_registrations_match_their_templates():
    cursor_targets = _registered_targets(_CURSOR_PATCH, '')
    assert cursor_targets == {
        entry.target.split('/', 1)[1] for entry, _ in registrations('cursor')
    }
    assert _patch_sentinels(_CURSOR_PATCH, 'upsert-by-sentinel') >= {
        reg.sentinel for _entry, reg in registrations('cursor')
    }
    codex_text = _CODEX_PATCH.read_text(encoding='utf-8')
    for _entry, reg in registrations('codex'):
        assert f'_daecore_owned: {reg.sentinel}' in codex_text


# ---------------------------------------------------- live-consumer derivation


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / 'proj'
    (root / '.claude').mkdir(parents=True)
    (root / '.cursor' / 'rules').mkdir(parents=True)
    return root


@pytest.fixture
def host_integration_authority():
    """Admit the host-wiring mutation the orphan scrub requires."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


def _deployed(scope: str, workspace: Path) -> set[Path]:
    setup_config = load_setup_config()
    plans = build_plan(
        signals=detect_all(workspace),
        enabled_hosts=dict.fromkeys(HOST_NAMES, True),
        setup_config=setup_config,
        render_params=build_render_params(
            daecore_version=_version.__version__,
            daemon_port=setup_config.daemon_port,
            daemon_bind_host=setup_config.daemon_bind_host,
            codex_approval_mode=setup_config.codex_approval_mode,
        ),
        project_root=workspace,
        host_scopes=dict.fromkeys(HOST_NAMES, scope),
    )
    manifest_targets = {
        hook_path(entry, scope=entry_scope, project_root=workspace)
        for host in ('claude', 'cursor', 'codex')
        for entry_scope in (scope,)
        for entry in active_hooks(host, scope=entry_scope)
    }
    return {
        item.target_path
        for plan in plans if plan.enabled
        for item in plan.items
        if item.target_path in manifest_targets
    }


@pytest.mark.parametrize('scope', ['user', 'project'])
def test_setup_deploys_exactly_the_active_manifest_for_each_scope(scope, workspace):
    expected = {
        hook_path(entry, scope=scope, project_root=workspace)
        for host in ('claude', 'cursor', 'codex')
        for entry in active_hooks(host, scope=scope)
    }
    assert _deployed(scope, workspace) == expected


@pytest.mark.parametrize('scope', ['user', 'project'])
def test_uninstall_removes_every_managed_hook_for_each_scope(scope, workspace):
    """Teardown covers active files AND retired tombstones, per scope."""
    removed = _uninstall_hook_targets(scope, workspace)
    expected = {
        hook_path(entry, scope=scope, project_root=workspace)
        for host in ('claude', 'cursor', 'codex')
        for entry in managed_hooks(host, scope=scope)
    }
    assert expected <= removed, (
        'managed hooks the uninstall plan never deletes (orphaned on '
        f'teardown): {sorted(str(p) for p in expected - removed)}'
    )


def test_uninstall_unregisters_every_registered_hook():
    plan = build_uninstall_plan(Path('proj'), scope='all')
    torn_down = {
        sentinel
        for item in plan
        if item.kind in ('json-remove-by-sentinel', 'toml-remove-blocks')
        for sentinel in item.sentinels
    }
    declared = {
        reg.sentinel
        for host in ('claude', 'cursor', 'codex')
        for _entry, reg in registrations(host)
    }
    assert declared <= torn_down, (
        'registered hooks with no uninstall teardown (their host entry '
        f'survives removal): {sorted(declared - torn_down)}'
    )


def test_project_copy_detection_covers_every_project_scope_hook(workspace):
    seeded = []
    for host in ('claude', 'cursor'):
        for entry in managed_hooks(host, scope='project'):
            path = hook_path(entry, scope='project', project_root=workspace)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f'// _daecore_owned: {entry.ownership_key}@1\n', encoding='utf-8',
            )
            seeded.append(path)
    detected = set(detect_project_scope_artefacts(workspace))
    assert set(seeded) <= detected, (
        'project-scope hook copies the double-fire detector misses (they keep '
        f'firing beside the user-scope install): {sorted(str(p) for p in set(seeded) - detected)}'
    )


def test_doctor_watches_every_active_hook_at_every_scope(workspace):
    watched = {path for path, _entry in iter_hook_target_paths(workspace)}
    for host in ('claude', 'cursor', 'codex'):
        for scope in ('user', 'project'):
            for entry in active_hooks(host, scope=scope):
                path = hook_path(entry, scope=scope, project_root=workspace)
                assert path in watched, f'Doctor does not observe {path}'


def test_an_absent_retired_hook_is_not_a_healthy_requirement(workspace):
    """A tombstone must never make a correctly-installed host look unhealthy."""
    issues = collect_setup_sentinel_issues(workspace)
    retired_paths = {
        hook_path(entry, scope=scope, project_root=workspace)
        for entry in RETIRED_HOOKS
        for scope in entry.scopes
    }
    assert {issue.path for issue in issues} & retired_paths == set(), (
        'Doctor reports a retired hook that is not on disk; uninstall removes '
        'that file, so its absence is the healthy state'
    )


def test_a_leftover_retired_hook_stays_recognisable_for_removal(workspace):
    """The other half of the tombstone contract: present means removable."""
    entry = RETIRED_HOOKS[0]
    path = hook_path(entry, scope='project', project_root=workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env node\nconsole.log('legacy');\n", encoding='utf-8')

    issues = {issue.path: issue for issue in collect_setup_sentinel_issues(workspace)}
    assert path in issues, (
        f'a leftover {entry.filename} is invisible to Doctor, so nothing can '
        'offer to back it up and remove it'
    )
    assert issues[path].action is SentinelFixAction.BACKUP_THEN_SETUP


def test_setup_never_deploys_a_retired_hook(workspace):
    """Recognisable for removal must not leak into the deployment set."""
    retired_paths = {
        hook_path(entry, scope=scope, project_root=workspace)
        for entry in RETIRED_HOOKS
        for scope in entry.scopes
    }
    for scope in ('user', 'project'):
        assert _deployed(scope, workspace) & retired_paths == set()


def test_orphan_ownership_matches_exact_manifest_targets_only(workspace):
    chains = workspace / '.claude' / 'hooks' / 'chains'
    chains.mkdir(parents=True)
    dispatcher = chains / 'chain.js'
    dispatcher.write_text(
        "require('../lib/daecore-client-shim')\n", encoding='utf-8',
    )
    assert _orphan_target_filenames(workspace) == []

    dispatcher.write_text(
        "require('../lib/daecore-client')\n", encoding='utf-8',
    )
    assert _orphan_target_filenames(workspace) == ['daecore-client.js']


def test_nested_manifest_subdirectories_are_not_truncated():
    entry = ManagedHook(
        host='claude',
        target='hooks/nested/deeper/example.js',
        ownership_key='claude.hooks.session-start-banner',
        scopes=('user',),
        source='shared/host-context-bind.js',
    )
    assert entry.subdir == 'nested/deeper'


@pytest.mark.parametrize(
    'entry',
    [e for e in ACTIVE_HOOKS if e.host == 'claude' and e.registration is not None],
    ids=lambda e: e.subdir,
)
def test_a_present_hook_in_any_subdirectory_is_never_a_false_orphan(
    entry, workspace, host_integration_authority,
):
    """The `post`/`precompact` regression: a file on disk reported as orphaned.

    Install's search knew `session`, `prompt`, `stop`, and `pre` only, so a
    hook registered from any other directory looked absent, was declared an
    orphan, and had its live settings block scrubbed out from under it.
    """
    path = hook_path(entry, scope='project', project_root=workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'// _daecore_owned: {entry.ownership_key}@1\n', encoding='utf-8')
    settings = workspace / '.claude' / 'settings.json'
    settings.write_text(json.dumps({'hooks': {
        entry.registration.pointer.rsplit('/', 1)[-1]: [{
            '_daecore_owned': entry.registration.sentinel,
            'hooks': [{
                'type': 'command',
                'command': f'node "${{CLAUDE_PROJECT_DIR}}/.claude/{entry.target}"',
            }],
        }],
    }}), encoding='utf-8')

    assert _orphan_target_filenames(workspace) == [], (
        f'{entry.filename} exists at {path} but was reported as an orphan'
    )


@pytest.mark.parametrize(
    'entry',
    [e for e in ACTIVE_HOOKS if e.host == 'claude' and e.registration is not None],
    ids=lambda e: e.subdir,
)
def test_a_genuinely_missing_hook_is_repaired_in_any_subdirectory(
    entry, workspace, host_integration_authority,
):
    """The other half: a real orphan must be scrubbable wherever it lived."""
    settings = workspace / '.claude' / 'settings.json'
    event = entry.registration.pointer.rsplit('/', 1)[-1]
    settings.write_text(json.dumps({'hooks': {
        event: [{
            '_daecore_owned': entry.registration.sentinel,
            'hooks': [{
                'type': 'command',
                'command': f'node "${{CLAUDE_PROJECT_DIR}}/.claude/{entry.target}"',
            }],
        }],
    }}), encoding='utf-8')

    orphans = _orphan_target_filenames(workspace)
    assert orphans == [entry.filename]

    blocks, _lines = _autofix_orphans(workspace, orphans)
    assert blocks == orphans, f'{entry.filename} orphan block could not be scrubbed'
    remaining = json.loads(settings.read_text(encoding='utf-8'))
    assert remaining['hooks'][event] == [], (
        f'the stale {event} block for {entry.filename} survived repair'
    )


# ------------------------------------------------------- retired-hook reporting


def _claude_host_plan(scope: str, workspace: Path):
    setup_config = load_setup_config()
    plans = build_plan(
        signals=detect_all(workspace),
        enabled_hosts=dict.fromkeys(HOST_NAMES, True),
        setup_config=setup_config,
        render_params=build_render_params(
            daecore_version=_version.__version__,
            daemon_port=setup_config.daemon_port,
            daemon_bind_host=setup_config.daemon_bind_host,
            codex_approval_mode=setup_config.codex_approval_mode,
        ),
        project_root=workspace,
        host_scopes=dict.fromkeys(HOST_NAMES, scope),
    )
    return next(plan for plan in plans if plan.host == 'claude')


@pytest.mark.parametrize('scope', ['user', 'project'])
def test_the_setup_preview_finds_a_retired_hook_at_the_scope_it_installs(
    scope, workspace,
):
    """The warning's root must agree with the manifest's own resolution.

    The printer reads the host root off a planned absolute target. This pins
    both scopes against ``hook_path`` so a hook that moves deeper in the tree
    cannot silently point the search at the wrong directory.
    """
    from daecore.setup.cli import _retired_hook_rows

    entry = next(item for item in RETIRED_HOOKS if item.host == 'claude')
    host_plan = _claude_host_plan(scope, workspace)

    assert _retired_hook_rows(host_plan) == [], (
        'an absent tombstone is the healthy case and must stay silent'
    )

    tombstone = hook_path(entry, scope=scope, project_root=workspace)
    tombstone.parent.mkdir(parents=True, exist_ok=True)
    tombstone.write_text('// stale\n', encoding='utf-8')

    rows = _retired_hook_rows(host_plan)
    assert len(rows) == 1, f'expected one {scope}-scope warning, got {rows}'
    level, shown, message = rows[0]
    assert level == 'warn'
    assert entry.filename in shown
    assert entry.ownership_key in message
