"""Control directories Daecore creates are private from their first entry."""
import os

import pytest

from daecore.private_files import ControlCustodyError, control_directory, custody_refusal
from tests._helpers.access import OTHER_ACCOUNT, grant_others_write


@pytest.mark.skipif(os.name != 'nt', reason='Windows inheritance')
def test_created_control_directories_keep_a_hosts_read_grant(tmp_path):
    """A host sandbox granted read on the home must still reach new folders."""
    import ntsecuritycon
    import win32security

    home = tmp_path / 'home'
    home.mkdir()
    acl = win32security.GetFileSecurity(str(home), win32security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
    acl.AddAccessAllowedAceEx(win32security.ACL_REVISION,
                              ntsecuritycon.OBJECT_INHERIT_ACE | ntsecuritycon.CONTAINER_INHERIT_ACE,
                              ntsecuritycon.FILE_GENERIC_READ | ntsecuritycon.FILE_GENERIC_EXECUTE,
                              win32security.ConvertStringSidToSid(OTHER_ACCOUNT))
    win32security.SetNamedSecurityInfo(str(home), win32security.SE_FILE_OBJECT,
                                       win32security.DACL_SECURITY_INFORMATION, None, None, acl, None)

    with control_directory(home / 'relay', create=True):
        pass

    dacl = win32security.GetFileSecurity(str(home / 'relay'),
                                         win32security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
    readers = {win32security.ConvertSidToStringSid(dacl.GetAce(index)[-1]) for index in range(dacl.GetAceCount())}
    assert OTHER_ACCOUNT in readers


@pytest.mark.skipif(os.name != 'nt', reason='POSIX creates control directories 0o700')
def test_created_control_directories_do_not_inherit_others_write_access(tmp_path):
    shared = tmp_path / 'shared'
    shared.mkdir()
    grant_others_write(shared)
    target = shared / 'home' / 'logs'

    with control_directory(target, create=True):
        pass

    for path in (shared / 'home', target):
        with control_directory(path, trusted=True):
            pass
    with pytest.raises(ControlCustodyError):
        with control_directory(shared, trusted=True):
            pass


@pytest.mark.skipif(os.name != 'nt', reason='POSIX creates control directories 0o700')
def test_the_first_log_lock_creates_a_home_other_accounts_cannot_change(tmp_path):
    from daecore import path_lock

    shared = tmp_path / 'shared'
    shared.mkdir()
    grant_others_write(shared)
    home = shared / 'home'

    with path_lock.serialized_path(home / 'daemon_events.jsonl'):
        pass

    with control_directory(home, trusted=True):
        pass


@pytest.mark.skipif(os.name != 'nt', reason='POSIX creates control directories 0o700')
def test_a_directory_that_would_inherit_others_write_access_starts_private(tmp_path, monkeypatch):
    """Other accounts never hold write access to a new control directory, not even briefly."""
    from pathlib import Path

    shared = tmp_path / 'shared'
    shared.mkdir()
    grant_others_write(shared)
    made = []
    mkdir = Path.mkdir
    monkeypatch.setattr(Path, 'mkdir', lambda self, *args, **kwargs: made.append(self) or mkdir(self, *args, **kwargs))

    with control_directory(shared / 'home' / 'logs', create=True):
        pass

    # The exposed level is created with its private descriptor in one call;
    # below it, ordinary inheritance is already private.
    assert shared / 'home' not in made
    assert shared / 'home' / 'logs' in made


@pytest.mark.skipif(os.name != 'nt', reason='Windows access control')
def test_a_directory_without_access_control_is_a_custody_refusal(tmp_path):
    """A null DACL grants every account full access, so status and Doctor report the home as unsafe."""
    import win32security

    home = tmp_path / 'home'
    home.mkdir()
    win32security.SetNamedSecurityInfo(str(home), win32security.SE_FILE_OBJECT,
                                       win32security.DACL_SECURITY_INFORMATION, None, None, None, None)
    with pytest.raises(ControlCustodyError, match='untrusted write access') as refused:
        with control_directory(home, trusted=True):
            pass
    assert (refused.value.kind, refused.value.path, refused.value.directory) == ('write', str(home), True)


@pytest.mark.parametrize('component', ['linked', 'file'])
def test_a_linked_or_non_directory_component_is_a_custody_refusal(tmp_path, component):
    """Control paths accept no directory aliases, so status and Doctor report such a home as unsafe."""
    real, path = tmp_path / 'real', tmp_path / 'component'
    real.mkdir()
    if component == 'file':
        path.write_bytes(b'not a directory')
    elif os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(real), str(path))
    else:
        path.symlink_to(real, target_is_directory=True)
    with pytest.raises(ControlCustodyError, match='linked or not a directory') as refused:
        with control_directory(path / 'child', create=True):
            pass
    assert refused.value.kind == 'linked'


@pytest.mark.parametrize(('kind', 'where', 'directory', 'problem', 'remedy'), [
    ('write', 'models/managed', True, "Another account can change files in Daecore's model folder",
     "remove other accounts' write access to that folder"),
    ('write', 'locks/update.lock', False, "Another account can change files in Daecore's home folder",
     "remove other accounts' write access to that file"),
    ('owner', '', True, "Another account owns Daecore's home folder",
     'make your account the owner of that folder'),
    ('owner', 'models/managed', True, "Another account owns part of Daecore's model folder",
     'make your account the owner of that folder'),
    ('linked', 'models', True, 'Daecore needs a real folder here, not a link or file',
     'replace it with a real folder'),
    ('ancestor', '', True, "Another account can change a folder that holds Daecore's home folder",
     "remove other accounts' write access to the folders above it"),
    ('write', None, True, 'Another account can change files in a folder Daecore uses',
     "remove other accounts' write access to that folder"),
])
def test_a_custody_refusal_names_where_it_is_and_what_clears_it(
        tmp_path, monkeypatch, kind, where, directory, problem, remedy):
    from daecore.paths import home

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    path = tmp_path / 'elsewhere' if where is None else home() / where
    refusal = ControlCustodyError('control path refused', path, kind, directory=directory)
    assert custody_refusal(refusal) == (problem, remedy)


@pytest.mark.parametrize(('owner', 'mode', 'private', 'kind'), [
    (1000, 0o700, True, None),
    (1000, 0o755, False, None),
    # A folder another account owns (left by `sudo`, say) needs ownership back,
    # not a permission change, so it is told apart from shared write access.
    (0, 0o700, True, 'owner'),
    (1000, 0o775, False, 'write'),
    (1000, 0o750, True, 'write'),
])
def test_posix_custody_tells_another_owner_from_shared_write_access(owner, mode, private, kind):
    from daecore.private_files import posix_custody_kind

    info = os.stat_result((0o040000 | mode, 0, 0, 1, owner, owner, 0, 0, 0, 0))
    assert posix_custody_kind(info, 1000, private=private) == kind


@pytest.mark.parametrize(('owner', 'kind'), [(1000, None), (0, 'owner')])
def test_a_lock_another_program_opens_to_everyone_waives_only_shared_write_access(owner, kind):
    """uv makes its cache lock 0o666 on purpose; Daecore still needs to own it."""
    from daecore.private_files import posix_custody_kind

    info = os.stat_result((0o100000 | 0o666, 0, 0, 1, owner, owner, 0, 0, 0, 0))
    assert posix_custody_kind(info, 1000, private=False, others_may_write=True) == kind
    assert posix_custody_kind(info, 1000, private=False) == (kind or 'write'), 'every other file still refuses it'
