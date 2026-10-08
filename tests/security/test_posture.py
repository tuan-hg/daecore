"""Private filesystem posture: POSIX mode logic everywhere, real ACLs on Windows."""
from __future__ import annotations

import importlib
import os
import stat
import sys
from types import SimpleNamespace

import pytest

from daecore.security import posture

_UID = 1000


def _result(mode: int, *, uid: int = _UID) -> os.stat_result:
    return os.stat_result((mode, 0, 0, 1, uid, uid, 0, 0, 0, 0))


def _stat_table(tmp_path, home_mode, relay_mode, pidfile_mode, *, uid=_UID):
    table = {
        tmp_path: _result(stat.S_IFDIR | home_mode, uid=uid),
        tmp_path / 'relay': _result(stat.S_IFDIR | relay_mode, uid=uid),
        tmp_path / 'daemon.pid': _result(stat.S_IFREG | pidfile_mode, uid=uid),
    }

    def stat_fn(path):
        return table[path]

    return stat_fn


def _inspect(tmp_path, stat_fn, *, enforce=False, chmod_fn=None, uid=_UID):
    recorded: list[tuple[os.PathLike, int]] = []

    def default_chmod(path, mode):
        recorded.append((path, mode))

    report = posture._inspect_posix(
        posture.governed_paths(tmp_path),
        enforce=enforce,
        stat_fn=stat_fn,
        chmod_fn=chmod_fn or default_chmod,
        uid=uid,
    )
    return report, recorded


class TestPosixModes:
    def test_private_modes_report_every_path_private(self, tmp_path):
        report, recorded = _inspect(tmp_path, _stat_table(tmp_path, 0o700, 0o700, 0o600))

        assert report.platform == 'posix'
        assert report.private
        assert [item.state for item in report.items] == ['private'] * 3
        assert recorded == []

    def test_group_or_other_bits_are_exposure_without_enforce(self, tmp_path):
        report, recorded = _inspect(tmp_path, _stat_table(tmp_path, 0o750, 0o700, 0o644))

        assert not report.private
        exposed = {item.label: item.detail for item in report.exposed}
        assert exposed == {
            'home': 'mode 0750 grants group or other access',
            'pidfile': 'mode 0644 grants group or other access',
        }
        assert recorded == []

    def test_enforce_repairs_directories_and_files_to_private_modes(self, tmp_path):
        report, recorded = _inspect(
            tmp_path, _stat_table(tmp_path, 0o755, 0o700, 0o644), enforce=True,
        )

        assert report.private
        assert {item.label: item.state for item in report.items} == {
            'home': 'repaired', 'relay': 'private', 'pidfile': 'repaired',
        }
        assert recorded == [(tmp_path, 0o700), (tmp_path / 'daemon.pid', 0o600)]

    def test_repair_failure_leaves_the_path_exposed(self, tmp_path):
        def failing_chmod(path, mode):
            raise PermissionError('read-only filesystem')

        report, _ = _inspect(
            tmp_path, _stat_table(tmp_path, 0o755, 0o700, 0o600),
            enforce=True, chmod_fn=failing_chmod,
        )

        assert not report.private
        (item,) = report.exposed
        assert item.label == 'home'
        assert 'repair failed: read-only filesystem' in item.detail

    def test_a_foreign_owner_is_exposure_even_with_private_modes(self, tmp_path):
        report, recorded = _inspect(
            tmp_path, _stat_table(tmp_path, 0o700, 0o700, 0o600, uid=_UID + 1),
            enforce=True,
        )

        assert not report.private
        assert all(item.state == 'exposed' for item in report.items)
        assert f'not the daemon user {_UID}' in report.items[0].detail
        assert recorded == [], 'ownership is never repaired by chmod'

    def test_missing_paths_are_reported_but_not_exposure(self, tmp_path):
        def stat_fn(path):
            if path == tmp_path:
                return _result(stat.S_IFDIR | 0o700)
            raise FileNotFoundError(path)

        report, _ = _inspect(tmp_path, stat_fn)

        assert report.private
        assert [item.state for item in report.items] == ['private', 'missing', 'missing']

    def test_an_unreadable_path_is_unverified_not_private(self, tmp_path):
        def stat_fn(path):
            if path == tmp_path:
                raise PermissionError('denied')
            return _result(stat.S_IFDIR | 0o700)

        report, _ = _inspect(tmp_path, stat_fn)

        assert not report.private, 'unverified is not proof of privacy'
        assert not report.exposed
        assert report.items[0].state == 'unverified'
        assert 'PermissionError' in report.items[0].detail

    def test_report_dict_is_content_free(self, tmp_path):
        report, _ = _inspect(tmp_path, _stat_table(tmp_path, 0o700, 0o700, 0o600))

        payload = report.as_dict()
        assert set(payload) == {'platform', 'private', 'items'}
        assert payload['platform'] == 'posix'
        assert payload['private'] is True
        assert {item['label'] for item in payload['items']} == {'home', 'relay', 'pidfile'}
        assert set(payload['items'][0]) == {'label', 'kind', 'state', 'detail'}


try:
    _ACL_MODULES = tuple(importlib.import_module(name) for name in ('win32api', 'win32security', 'ntsecuritycon'))
except ImportError:
    _ACL_MODULES = ()


requires_windows_acl = pytest.mark.skipif(
    os.name != 'nt' or not _ACL_MODULES,
    reason='Windows ACL inspection requires Windows with pywin32',
)


def _grant_everyone_read(path) -> None:
    import ntsecuritycon  # type: ignore
    import win32security  # type: ignore

    descriptor = win32security.GetFileSecurity(
        str(path), win32security.DACL_SECURITY_INFORMATION,
    )
    dacl = descriptor.GetSecurityDescriptorDacl()
    everyone = win32security.ConvertStringSidToSid('S-1-1-0')
    dacl.AddAccessAllowedAce(
        win32security.ACL_REVISION, ntsecuritycon.FILE_GENERIC_READ, everyone,
    )
    descriptor.SetSecurityDescriptorDacl(1, dacl, 0)
    win32security.SetFileSecurity(
        str(path), win32security.DACL_SECURITY_INFORMATION, descriptor,
    )


def _grant_local_group_read(path, group: str) -> bool:
    """Grant a local group read on ``path``; False when this machine has no
    such local group, so a test can skip instead of inventing one."""
    import ntsecuritycon  # type: ignore
    import win32api  # type: ignore
    import win32security  # type: ignore

    try:
        sid, domain, _kind = win32security.LookupAccountName(None, group)
    except Exception:  # noqa: BLE001 - pywintypes.error is not an OSError
        return False
    if domain.lower() != win32api.GetComputerName().lower():
        return False
    descriptor = win32security.GetFileSecurity(
        str(path), win32security.DACL_SECURITY_INFORMATION,
    )
    dacl = descriptor.GetSecurityDescriptorDacl()
    dacl.AddAccessAllowedAce(
        win32security.ACL_REVISION, ntsecuritycon.FILE_GENERIC_READ, sid,
    )
    descriptor.SetSecurityDescriptorDacl(1, dacl, 0)
    win32security.SetFileSecurity(
        str(path), win32security.DACL_SECURITY_INFORMATION, descriptor,
    )
    return True


def _set_private_acl(path) -> None:
    """Test fixture: give ``path`` an owner/SYSTEM/Administrators-only DACL.

    The product observes Windows posture and never rewrites it, so the
    known-private starting point these tests need is built here.
    """
    from pathlib import Path

    win32api, win32security, ntsecuritycon = _ACL_MODULES
    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    try:
        user_sid = win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    finally:
        token.Close()
    target = Path(path)
    trusted = (
        user_sid,
        win32security.ConvertStringSidToSid('S-1-5-18'),
        win32security.ConvertStringSidToSid('S-1-5-32-544'),
    )
    inherit = (
        0 if target.is_file()
        else ntsecuritycon.OBJECT_INHERIT_ACE | ntsecuritycon.CONTAINER_INHERIT_ACE
    )
    dacl = win32security.ACL()
    for sid in trusted:
        dacl.AddAccessAllowedAceEx(
            win32security.ACL_REVISION, inherit, ntsecuritycon.FILE_ALL_ACCESS, sid,
        )
    win32security.SetNamedSecurityInfo(
        str(target),
        win32security.SE_FILE_OBJECT,
        win32security.DACL_SECURITY_INFORMATION
        | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
        None,
        None,
        dacl,
        None,
    )


@requires_windows_acl
class TestWindowsAcl:
    @pytest.fixture
    def private_home(self, tmp_path):
        """A home whose DACL is known-private regardless of the basetemp parent."""
        home = tmp_path / 'home'
        home.mkdir()
        (home / 'relay').mkdir()
        (home / 'daemon.pid').write_text('{}', encoding='utf-8')
        for _label, path, _kind in posture.governed_paths(home):
            _set_private_acl(path)
        return home

    def test_repaired_home_reports_private(self, private_home):
        report = posture.inspect_posture(private_home)

        assert report.platform == 'windows'
        assert report.private, report.as_dict()
        assert [item.state for item in report.items] == ['private'] * 3

    def test_an_everyone_entry_is_exposure_naming_the_trustee(self, private_home):
        _grant_everyone_read(private_home)

        report = posture.inspect_posture(private_home)

        assert not report.private
        (item,) = report.exposed
        assert item.label == 'home'
        assert 'Everyone' in item.detail or 'S-1-1-0' in item.detail

    def test_inspect_never_mutates_on_windows(self, private_home):
        _grant_everyone_read(private_home)

        posture.inspect_posture(private_home, enforce=True)

        assert not posture.inspect_posture(private_home).private, (
            'Windows posture is observe-only; the operator restricts the paths'
        )

    def test_missing_paths_are_reported_not_exposure(self, tmp_path):
        home = tmp_path / 'absent-home'

        report = posture.inspect_posture(home)

        assert report.private
        assert [item.state for item in report.items] == ['missing'] * 3

    @pytest.mark.parametrize('declared', ['S-1-1-0', 'everyone', 'EVERYONE'])
    def test_a_declared_principal_is_private_with_its_grant_named(
        self, private_home, declared,
    ):
        _grant_everyone_read(private_home)

        report = posture.inspect_posture(private_home, trusted_principals=(declared,))

        assert report.private, report.as_dict()
        home_item = next(item for item in report.items if item.label == 'home')
        assert home_item.state == 'private'
        assert 'trusted_principals' in home_item.detail
        assert 'Everyone' in home_item.detail or 'S-1-1-0' in home_item.detail

    def test_a_declared_principal_does_not_cover_another_trustee(self, private_home):
        _grant_everyone_read(private_home)

        report = posture.inspect_posture(
            private_home, trusted_principals=('CodexSandboxUsers',),
        )

        assert not report.private
        (item,) = report.exposed
        assert item.label == 'home'

    def test_a_managed_host_sandbox_grant_is_private_and_named(self, private_home):
        if not _grant_local_group_read(private_home, 'CodexSandboxUsers'):
            pytest.skip('this machine has no local CodexSandboxUsers group')
        codex = (('CodexSandboxUsers', 'Codex sandbox'),)

        unmanaged = posture.inspect_posture(private_home)
        assert not unmanaged.private
        (item,) = unmanaged.exposed
        assert item.label == 'home' and 'CodexSandboxUsers' in item.detail

        report = posture.inspect_posture(private_home, host_sandboxes=codex)
        assert report.private, report.as_dict()
        home_item = next(item for item in report.items if item.label == 'home')
        assert home_item.state == 'private'
        assert 'CodexSandboxUsers (Codex sandbox)' in home_item.detail
        assert 'known host sandbox' in home_item.detail
        assert 'trusted_principals' not in home_item.detail

    def test_a_recognised_sandbox_and_a_declared_grant_are_both_named(self, private_home):
        if not _grant_local_group_read(private_home, 'CodexSandboxUsers'):
            pytest.skip('this machine has no local CodexSandboxUsers group')
        _grant_everyone_read(private_home)

        report = posture.inspect_posture(
            private_home,
            trusted_principals=('Everyone',),
            host_sandboxes=(('CodexSandboxUsers', 'Codex sandbox'),),
        )

        assert report.private, report.as_dict()
        home_item = next(item for item in report.items if item.label == 'home')
        assert 'Codex sandbox' in home_item.detail
        assert 'by [posture] trusted_principals' in home_item.detail
        assert 'Everyone' in home_item.detail or 'S-1-1-0' in home_item.detail


def _windows_trustee(monkeypatch, *, trustee, sid, machine):
    """One foreign ACE, supplied at the pywin32 boundary on every platform."""
    def machine_name():
        if machine is None:
            raise OSError('machine name unavailable')
        return machine

    domain, _, account_name = trustee.rpartition('\\')
    dacl = SimpleNamespace(GetAceCount=lambda: 1, GetAce=lambda _index: ((0, 0), 1, sid))
    descriptor = SimpleNamespace(GetSecurityDescriptorOwner=lambda: 'owner', GetSecurityDescriptorDacl=lambda: dacl)
    api = SimpleNamespace(GetComputerName=machine_name, GetCurrentProcess=lambda: 'process')
    security = SimpleNamespace(
        TOKEN_QUERY=1, TokenUser=2, DACL_SECURITY_INFORMATION=4, OWNER_SECURITY_INFORMATION=8,
        OpenProcessToken=lambda *_args: SimpleNamespace(Close=lambda: None),
        GetTokenInformation=lambda *_args: ('user',), GetFileSecurity=lambda *_args: descriptor,
        ConvertSidToStringSid=lambda value: value, LookupAccountSid=lambda *_args: (account_name, domain, 0),
    )
    monkeypatch.setattr(posture, 'os', SimpleNamespace(name='nt'))
    for name, module in (('win32api', api), ('win32security', security),
                         ('ntsecuritycon', SimpleNamespace(ACCESS_ALLOWED_ACE_TYPE=0))):
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize('trustee,machine,enabled,expected', [
    ('machine\\codexsandboxusers', 'MACHINE', True, True),
    ('MACHINE\\CodexSandboxUsers', 'MACHINE', True, True),
    ('CodexSandboxUsers', 'MACHINE', True, False),
    ('CORP\\CodexSandboxUsers', 'MACHINE', True, False),
    ('BUILTIN\\CodexSandboxUsers', 'MACHINE', True, False),
    ('OTHERPC\\CodexSandboxUsers', 'MACHINE', True, False),
    ('MACHINE\\CodexSandboxUsers', None, True, False),
    ('MACHINE\\Everyone', 'MACHINE', True, False),
    ('MACHINE\\CodexSandboxUsers', 'MACHINE', False, False),
])
def test_host_sandbox_grant_requires_the_local_authority(monkeypatch, tmp_path, trustee, machine, enabled, expected):
    _windows_trustee(monkeypatch, trustee=trustee, sid='S-1-5-21-7-2002', machine=machine)
    sandboxes = ((' CodexSandboxUsers ', 'Codex sandbox'), ('', 'ignored')) if enabled else ()

    report = posture.inspect_posture(tmp_path, host_sandboxes=sandboxes)

    assert report.private is expected
    home = next(item for item in report.items if item.label == 'home')
    if expected:
        assert 'Codex sandbox' in home.detail and 'known host sandbox' in home.detail
    else:
        assert home.state == 'exposed' and trustee in home.detail


@pytest.mark.parametrize('sid,trustee,machine,enabled,expected', [
    ('S-1-5-21-7-2002', 'machine\\codexsandboxusers', 'MACHINE', True, True),
    ('S-1-5-21-7-2002', 'CodexSandboxUsers', 'MACHINE', True, True),
    ('S-1-5-21-7-1001', 'MACHINE\\Other', 'MACHINE', True, True),
    ('S-1-5-21-9-5', 'corp\\build', 'MACHINE', True, True),
    ('S-1-5-21-9-7', 'CORP\\CodexSandboxUsers', 'MACHINE', True, False),
    ('S-1-5-32-9', 'BUILTIN\\CodexSandboxUsers', 'MACHINE', True, False),
    ('S-1-5-21-8-2', 'OTHERPC\\CodexSandboxUsers', 'MACHINE', True, False),
    ('S-1-5-21-7-2002', 'MACHINE\\CodexSandboxUsers', None, True, False),
    ('S-1-1-0', 'Everyone', 'MACHINE', True, False),
    ('S-1-1-0', 'CodexSandboxUsers', 'MACHINE', False, False),
])
def test_declared_principal_grant_matches_its_own_authority(monkeypatch, tmp_path, sid, trustee, machine, enabled, expected):
    _windows_trustee(monkeypatch, trustee=trustee, sid=sid, machine=machine)
    configured = (' CodexSandboxUsers ', 'S-1-5-21-7-1001', 'CORP\\Build') if enabled else ()

    report = posture.inspect_posture(tmp_path, trusted_principals=configured)

    assert report.private is expected
    home = next(item for item in report.items if item.label == 'home')
    if expected:
        assert 'trusted_principals' in home.detail and trustee in home.detail
    else:
        assert home.state == 'exposed' and trustee in home.detail


def test_concerns_name_every_exposed_and_unverified_path():
    report = posture.PostureReport('nt', (
        posture.PostureItem('home', posture.KIND_DIR, posture.STATE_PRIVATE),
        posture.PostureItem('relay', posture.KIND_DIR, posture.STATE_EXPOSED, 'access granted to OtherUsers'),
        posture.PostureItem('pidfile', posture.KIND_FILE, posture.STATE_UNVERIFIED),
    ))
    assert report.concerns == 'relay: access granted to OtherUsers, pidfile: unverified'
    assert posture.PostureReport('nt', ()).concerns == ''


def test_configured_trusted_principals_reads_the_posture_table():
    from types import SimpleNamespace

    config = SimpleNamespace(posture=SimpleNamespace(trusted_principals=('a', 'b')))
    assert posture.configured_trusted_principals(config) == ('a', 'b')
    assert posture.configured_trusted_principals(SimpleNamespace()) == ()
    assert posture.configured_trusted_principals(None) == ()
