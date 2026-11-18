"""Actual filesystem permissions guard cached tools before any identity probe."""
import json
import os
import sys
from pathlib import Path

import pytest
from installation_verifier import tooling


def test_verifier_receipt_does_not_open_a_precreated_temp_alias(tmp_path):
    from installation_verifier.receipt import Receipt

    target = tmp_path / 'receipt.json'
    receipt = Receipt(path=target, profile='test', run_id='fixed-run', started_at='now', roles={}, path_is_unique=True)
    sentinel = tmp_path / 'unrelated.json'
    sentinel.write_bytes(b'preserve')
    os.link(sentinel, target.with_name(f'.{target.name}.fixed-run.staged'))
    receipt.flush()
    assert sentinel.read_bytes() == b'preserve'
    assert json.loads(target.read_text())['run_id'] == 'fixed-run'


def _grant_write(path):
    if os.name == 'nt':
        import ntsecuritycon
        import win32security

        sd = win32security.GetFileSecurity(str(path), win32security.DACL_SECURITY_INFORMATION)
        acl = sd.GetSecurityDescriptorDacl()
        acl.AddAccessAllowedAceEx(win32security.ACL_REVISION, 0, ntsecuritycon.FILE_GENERIC_WRITE,
                                  win32security.ConvertStringSidToSid('S-1-1-0'))
        win32security.SetNamedSecurityInfo(str(path), win32security.SE_FILE_OBJECT,
            win32security.DACL_SECURITY_INFORMATION, None, None, acl, None)
    else:
        path.chmod(0o777 if path.is_dir() else 0o666)


def test_forged_marker_cannot_adopt_a_writable_tooling_root(tmp_path, monkeypatch):
    root = tmp_path / 'tooling'
    root.mkdir()
    (root / tooling.SENTINEL_NAME).write_text(json.dumps(tooling._sentinel_payload(root)), encoding='utf-8')
    _grant_write(root)
    monkeypatch.setattr(tooling, '_pipx_version', lambda *_: pytest.fail('untrusted interpreter was invoked'))
    with pytest.raises(tooling.ToolingCustodyError, match='private') as refused:
        with tooling.ensure_pipx(root):
            pytest.fail('untrusted runtime was admitted')
    assert refused.value.path == str(root)


@pytest.mark.skipif(os.name != 'nt', reason='short 8.3 names are a Windows path form')
def test_a_tooling_folder_reached_by_its_short_name_is_its_own(tmp_path):
    """A test session's temporary folders can be named in 8.3 form; the
    verifier must still own the tooling folder it creates there."""
    import ctypes

    long_path = tmp_path / 'verifier tooling folder'
    long_path.mkdir()
    buffer = ctypes.create_unicode_buffer(32768)
    if not ctypes.windll.kernel32.GetShortPathNameW(str(long_path), buffer, len(buffer)):
        pytest.skip('this volume gives no short name')
    short = buffer.value
    if os.path.basename(short) == long_path.name:
        pytest.skip('8.3 names are disabled on this volume')
    root = tooling.ensure_root(Path(short) / 'tooling')
    assert tooling.ensure_root(root) == root
    assert tooling.ensure_root(long_path / 'tooling') == long_path / 'tooling'


def test_tooling_directory_alias_is_refused_before_any_probe(tmp_path, monkeypatch):
    actual = tooling.ensure_root(tmp_path / 'actual')
    alias = tmp_path / 'alias'
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(actual), str(alias))
    else:
        alias.symlink_to(actual, target_is_directory=True)
    before = (actual / tooling.SENTINEL_NAME).read_bytes()
    monkeypatch.setattr(tooling, '_pipx_version', lambda *_: pytest.fail('aliased interpreter was invoked'))
    with pytest.raises(tooling.ToolingError, match='directory'):
        with tooling.ensure_pipx(alias):
            pytest.fail('aliased runtime was admitted')
    assert (actual / tooling.SENTINEL_NAME).read_bytes() == before


@pytest.mark.parametrize('damage', ['none', 'writable_module', 'linked_interpreter'])
def test_cached_pipx_checks_the_complete_code_tree_before_execution(tmp_path, monkeypatch, damage):
    root = tooling.ensure_root(tmp_path / 'tooling')
    version = f'{sys.version_info.major}.{sys.version_info.minor}'
    target = root / 'pipx' / f'python-{version}' / tooling.PIPX_VERSION
    python = tooling._python_in(target)
    python.parent.mkdir(parents=True)
    python.write_bytes(b'cached executable')
    module = target / 'cached_module.py'
    module.write_bytes(b'cached code')
    if damage == 'writable_module':
        _grant_write(module)
    elif damage == 'linked_interpreter':
        os.link(python, tmp_path / 'outside_alias')
    probes = []

    def probe(_path):
        probes.append(_path)
        return tooling.PIPX_VERSION

    monkeypatch.setattr(tooling, '_pipx_version', probe)
    monkeypatch.setattr(tooling, '_python_version', lambda _path: version)
    if damage == 'none':
        with tooling.ensure_pipx(root) as runtime:
            assert runtime.python == python
        assert probes == [python]
    else:
        with pytest.raises(tooling.ToolingError, match='custody|writer'):
            with tooling.ensure_pipx(root):
                pytest.fail('untrusted runtime was admitted')
        assert probes == []
        assert python.read_bytes() == b'cached executable'
        assert module.read_bytes() == b'cached code'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX venv producer')
def test_stdlib_venv_internal_lib64_alias_is_supported_but_escape_is_refused(tmp_path):
    import venv

    root = tmp_path / 'venv'
    venv.EnvBuilder(with_pip=False, symlinks=False).create(root)
    tooling._restrict_staged_tree(root)
    tooling._require_executable_tree(root)
    alias = root / 'lib64'
    if alias.is_symlink():
        alias.unlink()
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(tooling.ToolingError, match='custody'):
        tooling._require_executable_tree(root)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX modes')
def test_staged_tree_drops_group_write_before_its_custody_check(tmp_path):
    # The stdlib venv copies template modes; a group-writable Python install
    # or a 002 umask must not leave the verifier's own staged cache untrusted.
    root = tmp_path / 'staged'
    script = root / 'bin' / 'Activate.ps1'
    script.parent.mkdir(parents=True)
    script.write_text('x')
    script.chmod(0o664)
    with pytest.raises(tooling.ToolingError, match='custody'):
        tooling._require_executable_tree(root)
    tooling._restrict_staged_tree(root)
    tooling._require_executable_tree(root)
    assert script.stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize('level', ['pipx', 'python'])
@pytest.mark.parametrize('damage', ['alias', 'writable'])
def test_pipx_parent_custody_is_checked_before_identity_probes(tmp_path, monkeypatch, level, damage):
    root = tooling.ensure_root(tmp_path / 'tooling')
    version = f'python-{sys.version_info.major}.{sys.version_info.minor}'
    parent = root / 'pipx'
    if level == 'python':
        parent.mkdir()
        parent /= version
    if damage == 'alias':
        outside = tooling.ensure_root(tmp_path / 'outside')
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(str(outside), str(parent))
        else:
            parent.symlink_to(outside, target_is_directory=True)
    else:
        parent.mkdir()
        _grant_write(parent)
    monkeypatch.setattr(tooling, '_pipx_version', lambda *_: pytest.fail('untrusted parent reached execution'))
    monkeypatch.setattr(tooling.venv.EnvBuilder, 'create', lambda *_: pytest.fail('untrusted parent reached provisioning'))
    with pytest.raises(tooling.ToolingError, match='directory|custody|writer'):
        with tooling.ensure_pipx(root):
            pytest.fail('untrusted runtime admitted')


@pytest.mark.skipif(os.name != 'nt', reason='Windows namespace retention through executable use')
def test_pipx_parent_holds_last_through_use_and_release_afterward(tmp_path, monkeypatch):
    root = tooling.ensure_root(tmp_path / 'tooling')
    version = f'{sys.version_info.major}.{sys.version_info.minor}'
    target = root / 'pipx' / f'python-{version}' / tooling.PIPX_VERSION
    python = tooling._python_in(target)
    python.parent.mkdir(parents=True)
    python.write_bytes(b'owned fixture interpreter')
    monkeypatch.setattr(tooling, '_pipx_version', lambda *_: tooling.PIPX_VERSION)
    monkeypatch.setattr(tooling, '_python_version', lambda *_: version)
    with tooling.ensure_pipx(root) as runtime:
        assert runtime.python == python
        for directory in (tmp_path, root, target.parent, target, python.parent):
            with pytest.raises(OSError):
                directory.rename(directory.with_name(directory.name + '-moved'))
    moved = root.with_name('released-tooling')
    root.rename(moved)
    assert (moved / python.relative_to(root)).read_bytes() == b'owned fixture interpreter'


@pytest.mark.parametrize('failure', ['probe', 'pipx-version', 'python-version'])
def test_failed_peer_identity_check_preserves_an_in_use_runtime(tmp_path, monkeypatch, failure):
    root = tooling.ensure_root(tmp_path / 'tooling')
    version = f'{sys.version_info.major}.{sys.version_info.minor}'
    target = root / 'pipx' / f'python-{version}' / tooling.PIPX_VERSION
    python = tooling._python_in(target)
    python.parent.mkdir(parents=True)
    content = b'active fixture interpreter'
    python.write_bytes(content)
    monkeypatch.setattr(tooling, '_pipx_version', lambda *_: tooling.PIPX_VERSION)
    monkeypatch.setattr(tooling, '_python_version', lambda *_: version)
    with tooling.ensure_pipx(root) as first:
        if failure == 'probe':
            def fail(*_):
                raise tooling.ToolingError('temporary identity probe failure')
            monkeypatch.setattr(tooling, '_pipx_version', fail)
        elif failure == 'pipx-version':
            monkeypatch.setattr(tooling, '_pipx_version', lambda *_: 'other')
        else:
            monkeypatch.setattr(tooling, '_python_version', lambda *_: '0.0')
        with pytest.raises(tooling.ToolingError):
            with tooling.ensure_pipx(root):
                pytest.fail('a failed identity check was accepted')
        assert first.python.read_bytes() == content


def test_a_shared_tooling_folder_exit_names_the_folder_and_fix(verify_installation, tmp_path, monkeypatch):
    def refuse(_path):
        raise tooling.ToolingCustodyError(tmp_path)

    monkeypatch.setattr(verify_installation.tooling, 'ensure_root', refuse)
    with pytest.raises(SystemExit) as refused:
        verify_installation._tooling_root(None)
    assert str(refused.value).splitlines() == [
        "Other accounts can open the verifier's tooling folder",
        f'  {tmp_path}',
        "  fix: remove other accounts' access to that folder, then run the verifier again",
    ]
