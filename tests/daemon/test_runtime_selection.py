"""One fixture matrix binds the standalone stub, relay and runtime custody."""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import _daecore_entry as entry
from daecore.daemon import runtime
from daecore.relay_support import runtime_selection
from tests._helpers.runtime_targets import entry_python, make_runtime_target, run_entry
from tests.relay._spawn import capture_spawn_commands


@pytest.mark.parametrize(('target_version', 'caller_version'), [('3.12.7', (3, 14)), ('3.14.0', (3, 12))])
@pytest.mark.parametrize('key', ['version', 'version_info'])
@pytest.mark.parametrize('owner', [entry, runtime_selection], ids=['stub', 'relay'])
def test_posix_selection_uses_the_targets_python_version(tmp_path, monkeypatch, target_version, caller_version, key, owner):
    target = tmp_path / 'runtime' / 'daecore-target'
    scripts = target / 'bin'
    scripts.mkdir(parents=True)
    for name in ('python', 'daecore', 'daecore-mcp'):
        (scripts / name).touch()
    base = tmp_path / 'base'
    base.mkdir()
    version = '.'.join(target_version.split('.')[:2])
    (base / f'python{version}').touch()
    (target / 'pyvenv.cfg').write_text(f'home = {base}\n{key} = {target_version}\n')
    site = target / 'lib' / f'python{version}' / 'site-packages'
    (site / 'daecore').mkdir(parents=True)
    (site / 'daecore/__init__.py').touch()
    dist = site / 'daecore-1.0.dist-info'
    dist.mkdir()
    (dist / 'METADATA').write_text('Name: daecore\nVersion: 1.0\n')
    (dist / 'RECORD').write_text('daecore/__init__.py,,\n')
    _pointer(tmp_path, target)
    with monkeypatch.context() as platform:
        platform.setattr(owner, 'os', SimpleNamespace(**{**vars(os), 'name': 'posix'}))
        if owner is entry:  # the stub reads the caller's interpreter version; the relay's runtime_selection never does
            platform.setattr(owner, 'sys', SimpleNamespace(**{**vars(sys), 'version_info': SimpleNamespace(major=caller_version[0], minor=caller_version[1])}))
        assert owner.select_runtime(tmp_path).target == target
        assert owner.venv_base_python(target) == base / f'python{version}'


@pytest.mark.parametrize(('name', 'owner'), [
    ('venv_base_python', Path(runtime_selection.__file__)),
    ('suppress_windows_error_dialogs', Path(runtime_selection.__file__).parents[1] / '_error_mode.py'),
], ids=['venv_base_python', 'suppress_windows_error_dialogs'])
def test_standalone_platform_policy_parity(name, owner):
    nodes = []
    for path in (Path(entry.__file__), owner):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        nodes.append(next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name))
    assert ast.dump(nodes[0]) == ast.dump(nodes[1])


@pytest.mark.parametrize('owner', [entry, runtime_selection], ids=['stub', 'relay'])
def test_base_python_refuses_an_uninspectable_venv_marker(tmp_path, monkeypatch, owner):
    runtime, base = tmp_path / 'runtime', tmp_path / 'base'
    runtime.mkdir()
    base.mkdir()
    executable = base / ('python.exe' if os.name == 'nt' else 'python')
    executable.touch()
    (runtime / 'pyvenv.cfg').write_text(f'home = {base}\n')
    assert owner.venv_base_python(runtime) == executable
    stat_path = Path.stat

    def unreadable(path, *args, **kwargs):
        if path == base / 'pyvenv.cfg':
            raise PermissionError('base interpreter marker is inaccessible')
        return stat_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', unreadable)
    assert owner.venv_base_python(runtime) is None


def _pointer(home: Path, target: Path | str) -> None:
    path = home / 'runtime/current'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(target), encoding='utf-8')


def _receipt(home: Path, target: Path | str) -> None:
    (home / 'update-state.json').write_text(
        json.dumps({'runtime_target': str(target)}), encoding='utf-8',
    )


@pytest.mark.parametrize('owner', [entry, runtime_selection], ids=['stub', 'relay'])
@pytest.mark.parametrize('state', ['staged', 'failed', 'untracked'])
def test_fallback_skips_newer_unverified_runtime_and_release_check_hint(tmp_path, owner, state):
    from daecore.daemon.runtime import record_runtime_outcome
    from daecore.runtime_use import RUNTIME_USE_RECORD

    verified = make_runtime_target(tmp_path, 'daecore-verified')
    rejected = make_runtime_target(tmp_path, 'daecore-newer', verified=False)
    if state == 'failed':
        record_runtime_outcome(rejected, verified=False)
    elif state == 'untracked':
        (rejected / RUNTIME_USE_RECORD).unlink()
    os.utime(rejected, ns=(2**60, 2**60))
    _receipt(tmp_path, rejected)
    assert owner.select_runtime(tmp_path).target == verified


def _break(target: Path, fault: str) -> None:
    package = runtime_selection.installed_package_root(target)
    assert package is not None
    dist = package.parent / 'daecore-1.0.0.dist-info'
    if fault == 'wrapper':
        (target / ('Scripts/daecore-mcp.exe' if os.name == 'nt' else 'bin/daecore-mcp')).unlink()
    elif fault == 'pyvenv':
        (target / 'pyvenv.cfg').unlink()
    elif fault == 'python':
        (target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')).unlink()
    elif fault == 'two-distributions':
        (package.parent / 'daecore-2.0.0.dist-info').mkdir()
    elif fault == 'record':
        (dist / 'RECORD').write_text(' \n', encoding='utf-8')
    elif fault == 'version':
        (dist / 'METADATA').write_text('Name: daecore\n', encoding='utf-8')
    elif fault == 'package':
        (package / '__init__.py').unlink()
    else:
        raise AssertionError(fault)


@pytest.mark.parametrize('case', [
    'current', 'receipt', 'scan', 'tie', 'relative-symlink', 'outside',
    'traversal', 'relative-marker', 'relative-receipt', 'retired', 'nested',
    'wrapper', 'pyvenv', 'python', 'two-distributions', 'record', 'version',
    'package', 'malformed-receipt', 'unreadable-receipt', 'unreadable-directory',
    'empty-pointer', 'no-evidence', 'first-update-debris', 'none-intact',
])
def test_selection_parity(tmp_path, monkeypatch, case):
    home = tmp_path / 'home'
    home.mkdir()
    root = home / 'runtime'
    expected = None
    managed = case not in {'no-evidence', 'first-update-debris'}
    if case == 'no-evidence':
        pass
    elif case == 'first-update-debris':
        make_runtime_target(home)
    elif case == 'current':
        expected = make_runtime_target(home, 'daecore-current')
        _pointer(home, expected)
        _receipt(home, make_runtime_target(home, 'daecore-other'))
    elif case == 'receipt':
        expected = make_runtime_target(home, 'daecore-recorded')
        _pointer(home, root / 'daecore-missing')
        _receipt(home, expected)
        later = make_runtime_target(home, 'daecore-later')
        os.utime(expected, times=(10, 10))
        os.utime(later, times=(20, 20))
    elif case in {'scan', 'tie'}:
        _pointer(home, root / 'daecore-missing')
        _receipt(home, root / 'daecore-other-missing')
        first = make_runtime_target(home, 'daecore-a')
        second = make_runtime_target(home, 'daecore-z')
        os.utime(first, times=(10, 10))
        os.utime(second, times=(20, 20) if case == 'scan' else (10, 10))
        expected = second if case == 'scan' else first
    elif case == 'relative-symlink':
        expected = make_runtime_target(home)
        try:
            (root / 'current').symlink_to(expected.name, target_is_directory=True)
        except OSError:
            pytest.skip('symlink creation is unavailable')
        assert entry.read_runtime_pointer(root / 'current') == expected
        assert runtime_selection.read_runtime_pointer(root / 'current') == expected
    elif case in {'outside', 'traversal'}:
        outside = make_runtime_target(tmp_path / 'outside')
        target = outside if case == 'outside' else root / '..' / '..' / 'outside/runtime' / outside.name
        _pointer(home, target)
    elif case in {'relative-marker', 'relative-receipt'}:
        # Relative state cannot make a directory elsewhere in cwd authoritative.
        if case == 'relative-marker':
            _pointer(home, 'runtime/daecore-local')
        else:
            _receipt(home, 'runtime/daecore-local')
    elif case == 'retired':
        target = make_runtime_target(home, 'daecore-retired.gc-tmp')
        _pointer(home, target)
    elif case == 'nested':
        target = make_runtime_target(home / 'runtime/nested')
        _pointer(home, target)
    elif case in {'wrapper', 'pyvenv', 'python', 'two-distributions', 'record', 'version', 'package'}:
        target = make_runtime_target(home)
        _pointer(home, target)
        _break(target, case)
        assert runtime.is_managed_runtime(target, runtime_root=root) is False
    elif case == 'empty-pointer':
        _pointer(home, '')
    elif case == 'malformed-receipt':
        (home / 'update-state.json').write_text('{', encoding='utf-8')
    elif case == 'unreadable-receipt':
        _receipt(home, root / 'daecore-missing')
        read = Path.read_text

        def denied(path, *args, **kwargs):
            if path == home / 'update-state.json':
                raise PermissionError('receipt denied')
            return read(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'read_text', denied)
    elif case == 'unreadable-directory':
        root.mkdir()
        iterdir = Path.iterdir

        def denied(path):
            if path == root:
                raise PermissionError('inventory denied')
            return iterdir(path)

        monkeypatch.setattr(Path, 'iterdir', denied)
    else:
        _pointer(home, root / 'daecore-missing')
        (root / 'daecore-partial').mkdir()

    monkeypatch.setenv('DAECORE_HOME', str(home))
    observed = []
    for owner in (entry, runtime_selection):
        selection = owner.select_runtime(home)
        assert selection.target == expected
        assert selection.managed is managed
        if managed and expected is None:
            with pytest.raises(owner.DaemonRuntimeError, match='repair'):
                selection.require_target()
            assert 'runtime/current' in selection.refusal()
            assert 'update-state.json' in selection.refusal()
            assert 'runtime/daecore-' in selection.refusal()
        else:
            assert selection.require_target() == expected
        observed.append((selection.target, selection.managed, selection.problems, selection.evidence_mtime))
    assert observed[0] == observed[1]
    if not managed:
        assert runtime.find_repair_target() is None
    if managed and expected is None:
        with pytest.raises(runtime_selection.DaemonRuntimeError, match='repair'):
            runtime_selection.select_runtime(home).require_target()
    else:
        assert runtime_selection.select_runtime(home).require_target() == expected


@pytest.mark.parametrize('fault', ['wrapper', 'pyvenv', 'python', 'two-distributions', 'record', 'version', 'package'])
def test_partial_current_uses_intact_receipt(tmp_path, monkeypatch, fault):
    broken = make_runtime_target(tmp_path, 'daecore-broken')
    _break(broken, fault)
    good = make_runtime_target(tmp_path, 'daecore-good')
    _pointer(tmp_path, broken)
    _receipt(tmp_path, good)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    for owner in (entry, runtime_selection):
        selection = owner.select_runtime(tmp_path)
        assert selection.target == good
        assert selection.require_target() == good
    assert runtime.health().state is runtime.RuntimeState.BROKEN
    assert runtime.find_repair_target() == good


@pytest.mark.parametrize('pointer', ['missing', 'empty', 'outside'])
def test_custody_and_registered_recipe_repair_to_receipt(tmp_path, monkeypatch, pointer):
    from daecore.assurance.repair.contracts import VerificationVerdict
    from daecore.assurance.repair.registry import RepairInvocation
    from daecore.assurance_runtime.repair import build_builtin_repair_registry
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import REPAIR_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    good = make_runtime_target(tmp_path, 'daecore-recorded')
    later = make_runtime_target(tmp_path, 'daecore-newest')
    os.utime(good, times=(10, 10))
    os.utime(later, times=(20, 20))
    _receipt(tmp_path, good)
    if pointer == 'empty':
        _pointer(tmp_path, '')
    elif pointer == 'outside':
        _pointer(tmp_path, make_runtime_target(tmp_path / 'foreign'))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    assert runtime.health().state is runtime.RuntimeState.BROKEN
    assert runtime.find_repair_target() == good
    recipe_id = 'runtime.current-pointer.repair'
    binding = build_builtin_repair_registry().get(recipe_id)
    invocation = RepairInvocation('work-1', recipe_id, 'runtime.configuration:global', 'occ-1', 'global', 1)
    with operation_scope(REPAIR_OPERATION_TYPES[recipe_id], initiator=Initiator.INTERNAL):
        binding.steps['flip-current'].apply(invocation)
        assert binding.verifier.verify(invocation).verdict is VerificationVerdict.PASS
    assert runtime.current_target() == good


def test_runtime_provider_reports_missing_committed_pointer(tmp_path, monkeypatch):
    from daecore.assurance.providers import ObservationVerdict
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from daecore.config import ResourcesConfig, packaged_authority_template_bytes

    good = make_runtime_target(tmp_path)
    _receipt(tmp_path, good)
    (tmp_path / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    catalog = build_builtin_catalog()
    providers = build_assurance_provider_set(
        home=tmp_path, config=SimpleNamespace(index_path=tmp_path / 'index.db', resources=ResourcesConfig()),
        master=SimpleNamespace(key=b'k' * 32),
        ledger=SimpleNamespace(), catalog=catalog, checkpoint_engine=SimpleNamespace(),
        integrity_owner=SimpleNamespace(), workspace_count=0,
    )
    provider = providers.observations.require('runtime.configuration.provider')
    observation = provider.observe(catalog.health_contracts['runtime.configuration.health'])
    assert observation.verdict is ObservationVerdict.FAIL
    assert observation.reason_code == 'runtime_pointer_broken'
    assert observation.counts['runtime_pointer'] == 0


@pytest.mark.parametrize('installed_at,allowed', [(10, False), (20, False), (30, True)])
@pytest.mark.parametrize('reexec', ['0', '1'])
def test_only_a_newer_reinstalled_seed_can_recover(
    tmp_path, monkeypatch, capsys, installed_at, allowed, reexec,
):
    seed = tmp_path / 'seed'
    site = seed / ('Lib/site-packages' if os.name == 'nt' else 'lib/python3.12/site-packages')
    dist = site / 'daecore-0.2.0.dist-info'
    dist.mkdir(parents=True)
    (seed / 'pipx_metadata.json').write_text(json.dumps({'main_package': {'apps': ['daecore']}}), encoding='utf-8')
    home = tmp_path / 'home'
    _pointer(home, home / 'runtime/daecore-broken')
    broken = home / 'runtime/daecore-broken'
    broken.mkdir()
    for path in (broken, home / 'runtime', home / 'runtime/current'):
        os.utime(path, times=(20, 20))
    os.utime(dist, times=(installed_at, installed_at))
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('DAECORE_REEXEC', reexec)
    monkeypatch.setattr(sys, 'prefix', str(seed))
    if allowed:
        assert run_entry(entry) == ('run', 'cli')
    else:
        assert run_entry(entry) == ('refused', 1)
        assert 'newer than all committed managed evidence' in capsys.readouterr().err
    # Reinstall recovery belongs to the CLI, never to relay daemon spawn.
    with pytest.raises(runtime_selection.DaemonRuntimeError, match='repair'):
        runtime_selection.select_runtime(home).require_target()


def test_selected_handoff_does_not_follow_the_running_interpreter_symlink(tmp_path, monkeypatch):
    target = make_runtime_target(tmp_path)
    _pointer(tmp_path, target)
    monkeypatch.setattr(sys, 'prefix', str(target))
    monkeypatch.setattr(sys, 'executable', str(tmp_path / 'base-python/python'))
    monkeypatch.delenv('DAECORE_REEXEC', raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    assert run_entry(entry) == ('exec', entry_python(target))


@pytest.mark.parametrize('payload', [[], {'runtime_target': 1}])
def test_malformed_receipt_is_managed_evidence(tmp_path, payload):
    (tmp_path / 'update-state.json').write_text(json.dumps(payload), encoding='utf-8')
    for owner in (entry, runtime_selection):
        result = owner.select_runtime(tmp_path)
        assert result.managed and result.target is None
        assert 'malformed' in result.refusal()


@pytest.mark.parametrize('target', ['absent', None, '', 'interpreter-venv'])
def test_a_receipt_naming_no_runtime_entry_leaves_the_installation_unmanaged(tmp_path, target):
    """Every installation's release check records the interpreter it runs from.

    On a seed or development install that is a venv outside this home's runtime
    directory, which must not commit the installation to managed code.
    """
    payload = {
        'schema_version': 1, 'source_kind': 'published', 'installed_version': '0.2.0',
        'checked_at': 1.0, 'latest_version': None,
    }
    if target == 'interpreter-venv':
        payload['runtime_target'] = str(tmp_path / 'venvs' / 'daecore')
    elif target != 'absent':
        payload['runtime_target'] = target
    (tmp_path / 'update-state.json').write_text(json.dumps(payload), encoding='utf-8')
    for owner in (entry, runtime_selection):
        result = owner.select_runtime(tmp_path)
        assert (result.managed, result.target) == (False, None), owner.__name__


def _directory_link(link: Path, target: Path) -> None:
    if os.name != 'nt':
        link.symlink_to(target, target_is_directory=True)
        return
    import _winapi

    _winapi.CreateJunction(str(target), str(link))


@pytest.mark.parametrize('fallback', [False, True])
@pytest.mark.parametrize('spelling', ['direct', 'parent-traversal', 'home-alias'])
def test_escaping_recorded_entry_remains_managed_evidence(
    tmp_path, monkeypatch, fallback, spelling, capsys,
):
    outside = make_runtime_target(tmp_path / 'outside')
    home = tmp_path / 'home'
    root = home / 'runtime'
    root.mkdir(parents=True)
    recorded = root / 'daecore-recorded'
    _directory_link(recorded, outside)
    if spelling == 'parent-traversal':
        recorded = root / '..' / 'runtime' / recorded.name
    elif spelling == 'home-alias':
        alias = tmp_path / 'home-alias'
        _directory_link(alias, home)
        recorded = alias / 'runtime' / recorded.name
    _receipt(home, recorded)
    selected = make_runtime_target(home, 'daecore-intact') if fallback else None
    assert not (root / 'current').exists()
    for owner in (entry, runtime_selection):
        result = owner.select_runtime(home)
        assert result.managed
        assert result.target == selected
        if selected is None:
            with pytest.raises(RuntimeError, match='No intact managed runtime'):
                result.require_target()
        else:
            assert result.require_target() == selected

    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(sys, 'prefix', str(tmp_path / 'old-seed'))
    monkeypatch.setattr(sys, 'argv', ['daecore-mcp'])
    monkeypatch.setattr('daecore.scripts.mcp_launcher.main', lambda: pytest.fail('seed package ran'))
    if selected is None:
        assert capture_spawn_commands() == []
        assert 'No intact managed runtime' in capsys.readouterr().err
        with pytest.raises(SystemExit) as refused:
            entry.main()
        assert refused.value.code == 1
    else:
        from unittest.mock import patch

        python = selected / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        assert capture_spawn_commands() == [[str(python), '-I', '-m', 'daecore.cli',
                                                       'serve', '--host', '127.0.0.1', '--port', '1']]
        # Capture dispatch, never execute a retained wrapper in this fixture.
        if os.name == 'nt':
            with patch('subprocess.run', return_value=SimpleNamespace(returncode=23)) as dispatch:
                with pytest.raises(SystemExit) as done:
                    entry.main()
            assert done.value.code == 23
            assert Path(dispatch.call_args.args[0][0]).parent.parent == selected
        else:
            with patch('os.execve') as dispatch:
                entry.main()
            assert Path(dispatch.call_args.args[0]).parent.parent == selected


def test_receipt_outside_runtime_can_resolve_to_a_managed_entry(tmp_path):
    target = make_runtime_target(tmp_path)
    alias = tmp_path / 'recorded-alias'
    _directory_link(alias, target)
    _receipt(tmp_path, alias)
    for owner in (entry, runtime_selection):
        result = owner.select_runtime(tmp_path)
        assert result.managed and result.target == target


@pytest.mark.skipif(os.name != 'nt', reason='Windows junction contract')
def test_escaping_junction_is_not_a_runtime(tmp_path, monkeypatch):
    outside = make_runtime_target(tmp_path / 'outside')
    home = tmp_path / 'home'
    root = home / 'runtime'
    root.mkdir(parents=True)
    link = root / 'daecore-escape'
    _directory_link(link, outside)
    _pointer(home, link)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    for owner in (entry, runtime_selection):
        selection = owner.select_runtime(home)
        assert selection.managed and selection.target is None
        assert 'not an immediate managed runtime child' in selection.refusal()
    assert runtime.health().state is runtime.RuntimeState.BROKEN
    assert not runtime.is_managed_runtime(link)


def test_site_aliases_do_not_duplicate_the_installed_distribution(tmp_path):
    seed = make_runtime_target(tmp_path / 'pipx')
    package = runtime_selection.installed_package_root(seed)
    assert package is not None
    alias = seed / 'lib64/python-alias'
    alias.parent.mkdir()
    _directory_link(alias, package.parent.parent)
    (seed / 'pipx_metadata.json').write_text(json.dumps({'main_package': {'apps': ['daecore']}}), encoding='utf-8')
    home = tmp_path / 'home'
    partial = home / 'runtime/daecore-partial'
    partial.mkdir(parents=True)
    _pointer(home, partial)
    for path in (partial, home / 'runtime', home / 'runtime/current'):
        os.utime(path, (1, 1))
    for owner in (entry, runtime_selection):
        evidence = owner.installed_distribution_evidence(seed)
        assert evidence is not None
        assert evidence[0] == package
    # Test the public entry after installed-site discovery, not its private
    # timestamp helper. A permitted recovery reaches the seed CLI.
    from unittest.mock import patch

    with patch.object(sys, 'prefix', str(seed)), patch.dict(os.environ, DAECORE_HOME=str(home)), \
            patch.object(sys, 'argv', ['daecore']), patch('daecore.cli.main', return_value=23):
        with pytest.raises(SystemExit) as done:
            entry.main()
    assert done.value.code == 23


@pytest.mark.parametrize('shape', ['entries', 'empty-runtime', 'receipt-only'])
@pytest.mark.parametrize('newest', ['directory', 'current', 'receipt', 'entry'])
@pytest.mark.parametrize('installed_at,allowed', [(15, False), (20, False), (30, True)])
def test_seed_recovery_compares_all_surviving_evidence(
    tmp_path, monkeypatch, capsys, shape, newest, installed_at, allowed,
):
    seed = tmp_path / 'seed'
    dist = seed / 'Lib/site-packages/daecore-0.2.0.dist-info'
    dist.mkdir(parents=True)
    (seed / 'pipx_metadata.json').write_text(json.dumps({'main_package': {'apps': ['daecore']}}), encoding='utf-8')
    home = tmp_path / 'home'
    home.mkdir()
    _receipt(home, home / 'runtime/daecore-gone')
    evidence = {'receipt': home / 'update-state.json'}
    if shape != 'receipt-only':
        _pointer(home, home / 'runtime/daecore-gone')
        evidence.update(directory=home / 'runtime', current=home / 'runtime/current')
    if shape == 'entries':
        partial = home / 'runtime/daecore-retired.gc-tmp'
        partial.mkdir()
        evidence['entry'] = partial
    # Every present source matters, even when no runtime entries remain.
    latest = evidence.get(newest, evidence['receipt'])
    for path in evidence.values():
        os.utime(path, (20, 20) if path == latest else (10, 10))
    os.utime(dist, (installed_at, installed_at))
    for owner in (entry, runtime_selection):
        selection = owner.select_runtime(home)
        assert selection.managed and selection.target is None
        assert selection.evidence_mtime == 20_000_000_000
        with pytest.raises(RuntimeError, match='reinstall'):
            selection.require_target()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(sys, 'prefix', str(seed))
    monkeypatch.setattr(sys, 'argv', ['daecore'])
    monkeypatch.setattr('daecore.cli.main', lambda: 23)
    with pytest.raises(SystemExit) as done:
        entry.main()
    assert done.value.code == (23 if allowed else 1)
    if not allowed:
        assert 'newer than all committed managed evidence' in capsys.readouterr().err


def test_seed_recovery_refuses_unreadable_timestamp_evidence(tmp_path, monkeypatch):
    seed = tmp_path / 'seed'
    dist = seed / 'Lib/site-packages/daecore-0.2.0.dist-info'
    dist.mkdir(parents=True)
    (seed / 'pipx_metadata.json').write_text(json.dumps({'main_package': {'apps': ['daecore']}}), encoding='utf-8')
    home = tmp_path / 'home'
    _pointer(home, home / 'runtime/daecore-gone')
    lstat = Path.lstat

    def denied(path, *args, **kwargs):
        if path == home / 'runtime/current':
            raise PermissionError('timestamp denied')
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'lstat', denied)
    for owner in (entry, runtime_selection):
        selected = owner.select_runtime(home)
        assert selected.managed and selected.evidence_mtime is None
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(sys, 'prefix', str(seed))
    monkeypatch.setattr(sys, 'argv', ['daecore'])
    monkeypatch.setattr('daecore.cli.main', lambda: pytest.fail('unproven seed ran'))
    with pytest.raises(SystemExit) as refused:
        entry.main()
    assert refused.value.code == 1
