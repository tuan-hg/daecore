"""A damaged platform installation must never look like an older Python-only release."""
import base64
import hashlib
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import __version__, package_build, relay_payload, release_install, source_build
from daecore.cli.commands.update import plan as update_plan


def _line(name, data):
    key = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
    return f'{name},sha256={key},{len(data)}\n'


def _install(site, program=b'program', notices=b'notices', *, checker=b'checker'):
    files = {relay_payload.PROGRAM_PATH: program, 'daecore/_relay/THIRD-PARTY.txt': notices,
             'daecore/relay.py': b'helper', 'daecore/__init__.py': b''}
    if checker:
        files[relay_payload.CHECKER_PATH] = checker
        files['daecore/workspace/_checker.py'] = b'client'
    for name, data in files.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (site / relay_payload.PROGRAM_PATH).chmod(0o700)
    if checker:
        (site / relay_payload.CHECKER_PATH).chmod(0o700)
    info = site / f'daecore-{__version__}.dist-info'
    info.mkdir()
    (info / 'WHEEL').write_text('Root-Is-Purelib: false\n', encoding='utf-8')
    (info / 'METADATA').write_text(f'Version: {__version__}\n', encoding='utf-8')
    record = ''.join(_line(name, data) for name, data in files.items())
    (info / 'RECORD').write_text(record, encoding='utf-8')
    return site / 'daecore', __version__, record


def test_only_the_exact_record_and_actual_bytes_pass(tmp_path):
    expected = relay_payload.installed(*_install(tmp_path / 'staged'))
    installed = _install(tmp_path / 'managed')
    assert relay_payload.installed(*installed, expected=expected) == expected
    assert relay_payload.from_record('daecore/relay.py,sha256=legacy,1\n') is None
    for name in ('relay.py', '_relay/THIRD-PARTY.txt', f'_relay/{relay_payload.PROGRAM}'):
        file = installed[0] / name
        data = file.read_bytes()
        file.write_bytes(b'x' * len(data))
        with pytest.raises(RuntimeError, match='differs'):
            relay_payload.installed(*installed, expected=expected)
        file.write_bytes(data)
    with pytest.raises(RuntimeError, match='staged release'):
        relay_payload.installed(*_install(tmp_path / 'rewritten', b'altered'), expected=expected)


def test_partial_duplicate_and_unexpected_relay_files_are_refused(tmp_path):
    package, version, record = _install(tmp_path)
    program, notices, helper, _, worker, _ = record.splitlines(keepends=True)
    for bad in (program, program + helper, program + notices, record + program, record + worker,
                record + _line('daecore/_relay/extra', b'other'),
                record.replace('sha256=', 'md5='), record.replace(',7\n', ',0\n')):
        with pytest.raises(RuntimeError):
            relay_payload.from_record(bad)
    (package / '_relay/extra').touch()
    with pytest.raises(RuntimeError, match='unexpected'):
        relay_payload.installed(package, version, record)
    (package / '_relay').rename(package / 'unrelated')
    with pytest.raises(RuntimeError, match='incomplete'):
        relay_payload.installed(package, version, helper)
    (package.parent / f'daecore-{version}.dist-info/WHEEL').unlink()
    (package / 'relay_support').mkdir()
    (package / 'relay_support/broker_entry.py').touch()
    with pytest.raises(RuntimeError, match='incomplete'):
        relay_payload.installed(package, version, helper)


def test_recovery_checks_bytes_before_restoring_the_original_record(tmp_path):
    target = tmp_path / 'target'
    package, _, record = _install(target / 'Lib/site-packages')
    info = f'daecore-{__version__}.dist-info'
    kit = tmp_path / 'kit'
    (kit / info).mkdir(parents=True)
    (kit / info / 'RECORD').write_text(record + 'old-origin,,\n', encoding='utf-8')
    (package / 'relay.py').write_bytes(b'broken')
    with pytest.raises(RuntimeError, match='differs'):
        release_install.restore_install_record(target, kit)
    assert (package.parent / info / 'RECORD').read_text(encoding='utf-8') == record


def test_a_changed_record_at_the_same_version_reaches_the_repair_plan(tmp_path, monkeypatch):
    package, _, _ = _install(tmp_path / 'stage')
    monkeypatch.setattr(release_install, '__file__', str(package / 'release_install.py'))
    first = tmp_path / 'runtime' / f'daecore-{__version__}'
    _install(first / 'Lib/site-packages', program=b'altered')
    repaired = first.with_name(first.name + '.r1')
    _install(repaired / 'Lib/site-packages')
    monkeypatch.setattr(release_install, 'installed_runtime', lambda home: (first, __version__))
    monkeypatch.setattr(release_install, 'published_runtime', lambda request: repaired)
    entries = []
    monkeypatch.setattr(release_install, 'enter_runtime', lambda root, argv: entries.append((root, argv)))
    request = {'home': str(tmp_path), 'artifact': {'kind': 'index'}, 'staging': str(tmp_path), 'argv': ['update']}
    release_install.update(request)
    target, argv = entries.pop()
    assert target == repaired
    plan = update_plan.build_plan(SimpleNamespace(handover=argv[-1]))
    assert plan.runtime_name == f'{__version__}.r1' and plan.repair_relay
    assert Path(argv[-1]).is_file()


def test_ordinary_source_update_cannot_drop_the_active_relay(tmp_path, monkeypatch):
    current = tmp_path / 'runtime' / f'daecore-{__version__}'
    _install(current / 'Lib/site-packages')
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _: (current, __version__))
    tree = tmp_path / 'tree'
    (tree / 'src').mkdir(parents=True)
    (tree / 'pyproject.toml').write_text('[project]\nname = "daecore"\n', encoding='utf-8')
    request = {'home': str(tmp_path), 'artifact': {'tree': str(tree)}, 'staging': str(tmp_path)}
    with pytest.raises(release_install.InstallFailed, match='cannot build the program that connects agents'):
        release_install.update_from_source(request)
    assert not (tmp_path / 'wheels').exists()


@pytest.mark.parametrize('damage', ['program', 'checker', 'notices', 'helper', 'receipt', 'missing', 'link', 'record-and-file'])
def test_only_the_verified_source_installation_can_supply_relay_bytes(tmp_path, damage):
    root = tmp_path / 'runtime'
    package, _, record = evidence = _install(root / 'Lib/site-packages')
    payload = relay_payload.installed(*evidence)
    key = 'a' * 64
    assert source_build.reusable_relay(root, key) is None
    built = source_build.SourceWheels((), '1', None, None, (), payload, key)
    built.record_relay(root)
    original = source_build.reusable_relay(root, key)
    assert original.program == b'program' and original.notices == b'notices'
    assert original.checker == b'checker'
    assert source_build.reusable_relay(root, 'b' * 64) is None
    receipt = root / 'relay-identity.sha256'
    program = package / '_relay' / relay_payload.PROGRAM
    if damage == 'receipt':
        receipt.write_bytes(b'0' * 64)
    elif damage == 'missing':
        receipt.unlink()
    elif damage == 'link':
        separate = program.parent.rename(root / 'other')
        if os.name == 'nt':
            import _winapi

            _winapi.CreateJunction(str(separate), str(program.parent))
        else:
            program.parent.symlink_to(separate, target_is_directory=True)
    elif damage == 'record-and-file':
        program.write_bytes(b'changed')
        manifest = package.parent / f'daecore-{__version__}.dist-info/RECORD'
        manifest.write_text(record.replace(_line(relay_payload.PROGRAM_PATH, b'program'),
                                           _line(relay_payload.PROGRAM_PATH, b'changed')), encoding='utf-8')
    else:
        path = {'program': program, 'checker': program.with_name(relay_payload.CHECKER),
                'notices': program.with_name(relay_payload.NOTICES),
                'helper': package / 'relay.py'}[damage]
        path.write_bytes(b'x' * path.stat().st_size)
    assert source_build.reusable_relay(root, key) is None
    assert original.program == b'program' and original.notices == b'notices'


@pytest.mark.parametrize('checkout', [True, False])
def test_reuse_refreshes_the_app_license_and_keeps_only_checked_dependencies(tmp_path, checkout):
    marker = b'\n\n--- Daecore Relay dependency notices ---\n\n'
    root = tmp_path / 'runtime'
    evidence = _install(root / 'Lib/site-packages', notices=b'old' + marker + b'dependency text')
    payload = relay_payload.installed(*evidence)
    key = 'a' * 64
    source_build.SourceWheels((), '1', None, None, (), payload, key).record_relay(root)
    tree = tmp_path / 'app'
    if checkout:
        (tree / 'scripts').mkdir(parents=True)
        (tree / 'scripts/relay_source.py').touch()
    folder = tree if checkout else tree / 'relay'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'LICENSE').write_bytes(b'license\r\n')
    (folder / 'NOTICE').write_bytes(b'new')
    update = source_build.reusable_relay(root, key, tree=tree)
    assert update.program == b'program'
    assert update.notices == b'license\n\n\nnew' + marker + b'dependency text'
    assert update.payload.notices == (hashlib.sha256(update.notices).hexdigest(), len(update.notices))
    assert update.payload.program == payload.program and update.payload.helper == payload.helper
    (folder / 'NOTICE').write_bytes(marker)
    assert source_build.reusable_relay(root, key, tree=tree) is None
    (folder / 'NOTICE').write_bytes(b'new')
    (evidence[0] / '_relay/THIRD-PARTY.txt').write_bytes(b'old' + marker + b'other text')
    assert source_build.reusable_relay(root, key, tree=tree) is None


def test_accelerator_sibling_carries_only_an_existing_matching_receipt(tmp_path):
    source, sibling, other = (tmp_path / name for name in ('base', 'cpu', 'other'))
    payload = relay_payload.installed(*_install(source / 'Lib/site-packages'))
    _install(sibling / 'Lib/site-packages')
    _install(other / 'Lib/site-packages', program=b'different')
    key = 'a' * 64
    source_build.inherit_relay_receipt(source, sibling)
    assert source_build.reusable_relay(sibling, key) is None
    source_build.SourceWheels((), '1', None, None, (), payload, key).record_relay(source)
    source_build.inherit_relay_receipt(source, sibling)
    assert source_build.reusable_relay(sibling, key).payload == payload
    assert source_build.reusable_relay(sibling, 'b' * 64) is None
    with pytest.raises(RuntimeError, match='differs'):
        source_build.inherit_relay_receipt(source, other)
    assert not (other / 'relay-identity.sha256').exists()


def test_native_archive_tracks_relay_inputs_but_an_unrelated_folder_never_opts_in(tmp_path):
    (tmp_path / 'src').mkdir()
    (tmp_path / 'relay/src').mkdir(parents=True)
    (tmp_path / 'scripts').mkdir()
    project = tmp_path / 'pyproject.toml'
    project.write_text('[project]\nname = "daecore"\n', encoding='utf-8')
    ordinary = package_build.source_tree_hash(str(tmp_path))
    source = tmp_path / 'relay/src/main.rs'
    source.write_text('first', encoding='utf-8')
    assert package_build.source_tree_hash(str(tmp_path)) == ordinary
    project.write_text('[build-system]\nbuild-backend = "relay_build_hook"\n'
                       '[tool.hatch.build.hooks.custom]\nplatform-relay = true\n', encoding='utf-8')
    scripts = [tmp_path / 'scripts' / n for n in ('relay_build_hook.py', 'relay_bundle.py', 'relay_artifact.py')]
    for path in scripts:
        path.touch()
    for path in (source, *scripts):
        before = package_build.source_tree_hash(str(tmp_path))
        path.write_text('changed', encoding='utf-8')
        assert package_build.source_tree_hash(str(tmp_path)) != before
    after = package_build.source_tree_hash(str(tmp_path))
    (tmp_path / 'relay/target').mkdir()
    (tmp_path / 'relay/target/binary').touch()
    assert package_build.source_tree_hash(str(tmp_path)) == after


def test_missing_record_and_program_cannot_make_a_new_app_look_old(tmp_path):
    package, version, record = _install(tmp_path / 'new')
    checker = relay_payload.file_checker(package)
    assert checker.read_bytes() == b'checker'
    checker.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='differs'):
        relay_payload.file_checker(package)
    checker.unlink()
    reduced = record.replace(_line(relay_payload.CHECKER_PATH, b'checker'), '')
    with pytest.raises(RuntimeError, match='file checker'):
        relay_payload.installed(package, version, reduced)
    without_client = reduced.replace(_line('daecore/workspace/_checker.py', b'client'), '')
    with pytest.raises(RuntimeError, match='file checker'):
        relay_payload.installed(package, version, without_client)


def test_rollback_can_read_an_old_relay_but_a_source_update_cannot_reuse_it(tmp_path):
    root = tmp_path / 'previous'
    evidence = _install(root / 'Lib/site-packages', checker=None)
    package, version, record = evidence
    payload = relay_payload.installed(*evidence)
    assert payload.read(package) == (b'program', b'notices', b'helper')
    with pytest.raises(RuntimeError, match='missing bundled file checker'):
        relay_payload.file_checker(package)
    key = 'a' * 64
    previous = key + payload.program[0] + payload.notices[0] + payload.helper[0]
    (root / 'relay-identity.sha256').write_bytes(hashlib.sha256(previous.encode()).hexdigest().encode())
    assert source_build.reusable_relay(root, key) is None
    archive = tmp_path / 'build.whl'
    with zipfile.ZipFile(archive, 'w') as wheel:
        wheel.writestr(f'daecore-{version}.dist-info/RECORD', record)
    with pytest.raises(RuntimeError, match='missing bundled file checker'):
        relay_payload.from_wheel(archive)
