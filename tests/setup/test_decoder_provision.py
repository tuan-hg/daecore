"""An enrolled installation owns exactly one profile and the recorded scratch targets."""
from __future__ import annotations

import json
import os
import shutil
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from uuid import uuid4

import pytest

from daecore import decoder_installation as provision
from daecore.decoder_tree import DecoderTree
from daecore.runtime_enrollment import enroll_runtime, prepare_process_names
from daecore.runtime_use import RUNTIME_USE_RECORD
from tests.setup.test_uninstall import fake_home as fake_home

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='Windows decoder provisioning')


def runtime(home, name, version='3.14.10'):
    from _daecore_entry import managed_python_root

    base = managed_python_root() / f'cpython-{version}-windows-x86_64-none'
    assert base.is_relative_to(Path(os.environ['LOCALAPPDATA']))
    base.mkdir(parents=True, exist_ok=True)
    if not (base / 'python.exe').exists():
        shutil.copyfile(Path(sys.base_prefix) / 'python.exe', base / 'python.exe')
    root = home / 'runtime' / ('daecore-' + name)
    site = root / 'Lib' / 'site-packages'
    for package in ('daecore', 'pypdfium2', 'pypdfium2_cfg', 'pypdfium2_raw', 'lxml', 'unrelated'):
        (site / package).mkdir(parents=True)
        (site / package / '__init__.py').write_bytes(b'')
    entry = site / DecoderTree.ENTRY
    entry.parent.mkdir()
    entry.write_bytes(b'# scratch entry\n')
    (root / 'pyvenv.cfg').write_text(f'home = {base}\n', encoding='utf-8')
    enroll_runtime(root)
    return root, base, site


@pytest.fixture
def installs(tmp_path_factory, monkeypatch):
    from daecore.held_lock import hold_file_lock
    from tests._helpers.windows_decoder_profile import ProfilePool

    pool = ProfilePool(tmp_path_factory.getbasetemp())
    pool.sweep()  # Refusal here precedes profile creation.

    @contextmanager
    def installation():
        from daecore.security.key_material import home_identity

        seed = tmp_path_factory.mktemp('installation-id')
        name = pool.prefix + home_identity(home=seed, create=True)
        receipt = pool.receipts / name
        # A concurrent sweep knows the run is live even before first enrollment finishes.
        with pool.serial():
            stream = receipt.open('x+b')
            lease = hold_file_lock(stream)
            lease.__enter__()
        try:
            root = pool.base / name / 'program'
            root.mkdir(parents=True)
            with monkeypatch.context() as patch:
                patch.setattr(provision, 'Installation', partial(provision.Installation, profile_prefix=pool.prefix))
                patch.setenv('LOCALAPPDATA', str(root / 'local'))
                home = root / 'home'
                seed.rename(home)
                patch.setenv('DAECORE_HOME', str(home))
                owner = provision.Installation(home)
                assert owner.pool.is_relative_to(root)
                try:
                    yield owner, name, pool
                finally:
                    owner.uninstall()
        finally:
            with pool.serial():
                try:
                    pool.cleanup(name)
                finally:
                    lease.__exit__(None, None, None)
                    stream.close()
                    receipt.unlink()
    return installation


def state(owner):
    return json.loads(owner.receipt.read_bytes())


def upgrade_windows(owner, *, grant=True):
    """Recreate the profile's folders as a Windows feature update does. The one seen left the profile no access to them;
    ``grant`` opens them to it, as a new profile's folders are."""
    from tests._helpers.windows_decoder_profile import change_entry, has_entry, profile_storage

    sid = state(owner)['sid']
    storage = profile_storage(sid)
    shutil.rmtree(storage.parent)
    storage.mkdir(parents=True)
    assert provision.access.identity(storage) != state(owner)['storage']['identity']
    if grant:
        change_entry(storage, '/grant', f'*{sid}:(OI)(CI)(F)')
    (storage / 'Temp').mkdir()
    assert has_entry(storage / 'Temp', sid) == grant
    return storage


def test_profile_storage_requires_the_exact_profile_under_packages(installs, tmp_path, monkeypatch):
    with installs() as (owner, name, _):
        root, _, _ = runtime(owner.home, 'first')
        for wrong in (tmp_path / 'Packages' / name, tmp_path / name / 'AC',
                      tmp_path / 'Packages' / (name + '-other') / 'AC'):
            # Each folder exists, so only the shape check can refuse it.
            wrong.mkdir(parents=True, exist_ok=True)
            with monkeypatch.context() as patch:
                patch.setattr(provision.access, 'storage_folder', lambda _, wrong=wrong: wrong)
                with pytest.raises(OSError, match='unexpected decoder profile storage path'):
                    owner.select(root, first=True)
            assert state(owner)['storage'] is None
        owner.select(root, first=True)
        before, elsewhere = state(owner), tmp_path / 'Packages' / name / 'AC'
        elsewhere.mkdir()
        with monkeypatch.context() as patch, pytest.raises(OSError, match='profile storage was rebound'):
            patch.setattr(provision.access, 'storage_folder', lambda _: elsewhere)
            owner.select(root)
        assert state(owner) == before


def test_unenrolled_installation_has_no_external_effect(tmp_path, monkeypatch):
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    owner = provision.Installation(tmp_path / 'home')
    assert owner.pool.is_relative_to(tmp_path)
    owner.select(None)
    root = owner.home / 'runtime' / 'daecore-none'
    owner.retiring(root, tmp_path / root.name)
    owner.retire(root, tmp_path / root.name)
    owner.uninstall()
    assert not owner.pool.exists()


def test_repair_restores_the_profiles_registry_write_restriction(installs):
    import winreg

    import ntsecuritycon as nt
    import win32security as security

    with installs() as (owner, name, pool):
        assert pool.owns(name)
        root, _, _ = runtime(owner.home, 'selected')
        owner.select(root, first=True)
        path = r'Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppContainer\Storage'
        sid = security.ConvertStringSidToSid(state(owner)['sid'])
        kind, flag = security.SE_REGISTRY_KEY, security.DACL_SECURITY_INFORMATION
        def check(key):
            acl = security.GetSecurityInfo(int(key), kind, flag).GetSecurityDescriptorDacl()
            grants = [(ace[0][0], ace[1]) for ace in (acl.GetAce(i) for i in range(acl.GetAceCount())) if ace[-1] == sid]
            # Windows's container check ignores a denial there, so the profile may hold only a read-only grant.
            assert grants == [(security.ACCESS_ALLOWED_ACE_TYPE, winreg.KEY_READ)], grants
            return acl
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path + '\\' + name, 0, nt.READ_CONTROL | nt.WRITE_DAC) as key:
            acl = check(key)
            acl.AddAccessAllowedAceEx(security.ACL_REVISION_DS, nt.CONTAINER_INHERIT_ACE, winreg.KEY_ALL_ACCESS, sid)
            security.SetSecurityInfo(int(key), kind, flag, None, None, acl, None)
            owner.select(root, full=False)
            check(key)
        owner.uninstall()
        assert name.lower() not in pool.profiles()
        with pytest.raises(FileNotFoundError), winreg.OpenKey(winreg.HKEY_CURRENT_USER, path + '\\' + name):
            pytest.fail('the removed profile still has registry storage')


def test_selection_repair_rollback_and_retirement(installs):
    from daecore.daemon.runtime_retirement import retire_candidate_runtime
    from tests._helpers.windows_decoder_profile import change_entry, has_entry, profile_storage

    with installs() as (owner, name, pool):
        first, base, site = runtime(owner.home, 'first')
        owner.select(first, first=True)
        private = DecoderTree(first).root
        sid = state(owner)['sid']
        assert name.lower() in pool.profiles()
        assert not has_entry(profile_storage(sid), sid)
        assert has_entry(private / 'lxml' / '__init__.py', sid)
        assert not any(has_entry(p, sid) for p in (site, site / 'lxml', site / 'lxml' / '__init__.py'))
        assert not (private / 'unrelated').exists()
        before = owner.receipt.stat().st_mtime_ns
        owner.select(first)
        assert owner.receipt.stat().st_mtime_ns == before
        second, _, site2 = runtime(owner.home, 'second')
        (first.parent / 'current').write_text(str(second))
        assert owner.select(None, full=False) is not None
        assert has_entry(DecoderTree(second).root / 'lxml', sid) and not has_entry(site2, sid)
        third, new_base, _ = runtime(owner.home, 'third', '3.14.11')
        owner.select(third)
        assert has_entry(new_base / 'python.exe', sid)
        (first.parent / 'current').write_text(str(first))  # Roll back to the retained reader.
        provision.profiles.delete_decoder_profile(name)
        change_entry(private, '/remove:g', '*' + sid)
        assert not has_entry(private, sid)
        assert owner.select(None, full=False) is not None
        assert name.lower() in pool.profiles() and has_entry(private / 'lxml', sid)
        assert not has_entry(profile_storage(sid), sid)
        assert retire_candidate_runtime(second)
        assert not second.exists() and second.name not in state(owner)['runtimes']
        assert has_entry(base / 'python.exe', sid)
        assert retire_candidate_runtime(third)
        assert third.name not in state(owner)['runtimes'] and not third.exists()
        assert not has_entry(new_base, sid)
        owner.uninstall()
        assert not owner.receipt.exists() and name.lower() not in pool.profiles()
        assert not has_entry(base / 'python.exe', sid)


@pytest.mark.parametrize('phase', ['grant', 'retire', 'detached-uninstall', 'uninstall'])
def test_interrupted_change_recovers_from_durable_intent(installs, monkeypatch, phase):
    from daecore.daemon.runtime_retirement import retire_candidate_runtime
    from tests._helpers.windows_decoder_profile import has_entry

    with installs() as (owner, name, pool):
        root, base, _ = runtime(owner.home, 'first')
        if phase != 'grant':
            owner.select(root, first=True)
        detaches = phase in {'retire', 'detached-uninstall'}
        if detaches:
            action = partial(retire_candidate_runtime, root)
        elif phase == 'grant':
            action = partial(owner.select, root, first=True)
        else:
            action = owner.uninstall
        original = provision.access.apply_entry

        def interrupt(path, expected, sid, **kwargs):
            if kwargs.get('fresh'):
                return original(path, expected, sid, **kwargs)
            receipt = state(owner)
            assert receipt['sid'] == sid and root.name in receipt['runtimes']
            assert receipt['access_mask'] == provision.access.READ_EXECUTE
            if detaches:
                assert receipt['runtimes'][root.name]['retiring']
            if phase == 'uninstall':
                assert receipt['phase'] == 'removing'
            if phase != 'detached-uninstall':
                original(path, expected, sid, **kwargs)
            raise KeyboardInterrupt('after external change')

        with monkeypatch.context() as patch:
            patch.setattr(provision.access, 'apply_entry', interrupt)
            with pytest.raises(KeyboardInterrupt, match='after external change'):
                action()
        sid = state(owner)['sid']
        recovered = provision.Installation(owner.home)
        if phase == 'grant':
            recovered.select(root)
        elif detaches:
            destination = Path(state(owner)['runtimes'][root.name]['retiring'])
            assert not root.exists() and DecoderTree(destination).entry.is_file()
            if phase == 'detached-uninstall':
                assert has_entry(DecoderTree(destination).entry, sid)
                recovered.uninstall()
                assert not recovered.receipt.exists()
            else:
                recovered.retire(root, destination)
            assert not has_entry(DecoderTree(destination).entry, sid)
        else:
            recovered.uninstall()
        assert has_entry(base, sid) == (phase == 'grant')
        assert (name.lower() in pool.profiles()) == (phase in {'grant', 'retire'})


def test_unsafe_target_precedes_external_change(tmp_path, monkeypatch):
    from _daecore_entry import managed_python_root

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    owner = provision.Installation(tmp_path / 'home', profile_prefix='DaecoreTest.')
    root, _, _ = runtime(owner.home, 'first')
    (root / 'pyvenv.cfg').write_text(f'home = {managed_python_root()}')
    with pytest.raises(OSError, match='base interpreter'):
        owner.select(root, first=True)
    assert not owner.receipt.exists()


def test_source_cache_link_has_a_private_copy_and_no_grant(installs):
    from tests._helpers.windows_decoder_profile import has_entry

    with installs() as (owner, _, _):
        root, _, site = runtime(owner.home, 'first')
        link = site / 'lxml' / 'linked'
        cached = owner.home / 'wheel-cache-file'
        cached.write_bytes(b'shared wheel bytes')
        os.link(cached, link)
        owner.select(root, first=True)
        private = DecoderTree(root).root / 'lxml' / 'linked'
        sid = state(owner)['sid']
        assert link.samefile(cached) and not private.samefile(cached)
        assert private.read_bytes() == cached.read_bytes() and private.stat().st_nlink == 1
        assert has_entry(private, sid) and not any(has_entry(p, sid) for p in (site, link, cached))


def test_update_reuses_a_granted_base_with_new_worker_links(installs):
    from daecore.daemon.runtime_retirement import retire_candidate_runtime
    from tests._helpers.windows_decoder_profile import has_entry

    with installs() as (owner, _, _):
        first, base, _ = runtime(owner.home, 'before')
        library = base / 'python3.dll'
        library.write_bytes(b'library')
        owner.select(first, first=True)
        sid = state(owner)['sid']
        # Interrupted worker preparation can leave a subset of the role links.
        role = base / 'daecore-check'
        role.mkdir()
        os.link(library, role / library.name)
        second, _, _ = runtime(owner.home, 'after')
        assert owner.select(second, first=True) is not None
        assert owner.select(second, full=False) is not None
        assert retire_candidate_runtime(first)
        assert has_entry(library, sid)
        assert retire_candidate_runtime(second)
        assert not has_entry(library, sid)


@pytest.mark.parametrize('layout', ['outside', 'extra_inside', 'wrong_library', 'missing_original', 'private_tree'])
def test_only_interpreter_aliases_with_every_link_accounted_for_can_inherit_access(tmp_path, layout):
    from tests._helpers.windows_decoder_profile import has_entry

    sid = provision.profiles.decoder_profile_sid('DaecoreTest.' + uuid4().hex)
    root = tmp_path / 'base'
    role = root / 'daecore-check'
    role.mkdir(parents=True)
    original = root / 'python3.dll'
    original.write_bytes(b'library')
    alias = role / ('python314.dll' if layout == 'wrong_library' else original.name)
    os.link(original, alias)
    if layout == 'outside':
        os.link(original, tmp_path / 'outside')
    elif layout == 'extra_inside':
        os.link(original, root / 'unrelated')
    elif layout == 'missing_original':
        original.rename(tmp_path / 'outside')
    with pytest.raises(OSError, match='link'):
        provision.access.apply_entry(root, provision.access.identity(root), sid, interpreter=layout != 'private_tree')
    assert not any(has_entry(path, sid) for path in (root, role, alias))


def test_signed_interpreter_aliases_allow_grant_and_revoke(tmp_path):
    from tests._helpers.windows_decoder_profile import has_entry

    sid = provision.profiles.decoder_profile_sid('DaecoreTest.' + uuid4().hex)
    base = tmp_path / 'base'
    base.mkdir()
    for original, alias in [('python.exe', 'Daecore.exe'), ('pythonw.exe', 'daecore-relay.exe')]:
        (base / original).write_bytes(b'interpreter')
        os.link(base / original, base / alias)
    for remove in (False, True):
        provision.access.apply_entry(base, provision.access.identity(base), sid, interpreter=True, remove=remove)
        assert all(has_entry(path, sid) == (not remove) for path in base.iterdir())


@pytest.mark.parametrize('damage', ['contents', 'missing_tree'])
def test_start_restores_the_selected_private_tree(installs, damage):
    from tests._helpers.windows_decoder_profile import has_entry

    with installs() as (owner, _, _):
        root, _, site = runtime(owner.home, 'first')
        tree = DecoderTree(root)
        owner.select(root, first=True)
        if damage == 'missing_tree':
            assert tree.root.resolve(strict=True) == root.resolve(strict=True) / 'decoder'
            shutil.rmtree(tree.root)
        else:
            stamp = tree.entry.stat()
            tree.entry.write_bytes(b'x' * stamp.st_size)
            os.utime(tree.entry, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            (tree.root / 'unexpected.dll').write_bytes(b'foreign')
        (root.parent / 'current').write_text(str(root))
        assert owner.select(None, full=False) is not None
        assert tree.entry.read_bytes() == (site / DecoderTree.ENTRY).read_bytes()
        assert not (tree.root / 'unexpected.dll').exists()
        sid = state(owner)['sid']
        assert has_entry(tree.entry, sid) and not has_entry(site, sid)


def test_interrupted_tree_publication_rebuilds_from_the_receipt(installs, monkeypatch):
    with installs() as (owner, _, _):
        root, _, site = runtime(owner.home, 'first')
        tree = DecoderTree(root)
        rename = Path.rename

        def interrupt(source, dest):
            if dest == tree.root:
                assert state(owner)['runtimes'][root.name]['tree'] == provision.access.identity(source)
                raise InterruptedError('before publish')
            return rename(source, dest)

        with monkeypatch.context() as patch:
            patch.setattr(Path, 'rename', interrupt)
            with pytest.raises(InterruptedError, match='before publish'):
                owner.select(root, first=True)
        assert not tree.root.exists()
        (root.parent / 'current').write_text(str(root))
        assert owner.select(None, full=False) is not None
        assert tree.entry.read_bytes() == (site / DecoderTree.ENTRY).read_bytes()


@pytest.mark.parametrize('permanent', [False, True])
def test_tree_swap_survives_windows_sharing_errors(installs, monkeypatch, permanent):
    with installs() as (owner, _, _):
        root, _, site = runtime(owner.home, 'first')
        owner.select(root, first=True)
        tree = DecoderTree(root)
        original = tree.entry.read_bytes()
        (site / DecoderTree.ENTRY).write_bytes(b'changed')
        rename = Path.rename
        blocked = set()

        def observed(source, dest):
            if source == tree.root or source.name == 'new':
                if source.name not in blocked or (permanent and source.name == 'new'):
                    blocked.add(source.name)
                    raise PermissionError(13, 'temporarily held')
            return rename(source, dest)

        monkeypatch.setattr(Path, 'rename', observed)
        if permanent:
            with pytest.raises(PermissionError):
                owner.select(root)
            assert tree.entry.read_bytes() == original
            assert state(owner)['runtimes'][root.name]['tree'] == provision.access.identity(tree.root)
        else:
            assert owner.select(root)
            assert tree.entry.read_bytes() == b'changed'
        assert blocked == {'decoder', 'new'}


def test_failed_reader_rollback_survives_until_the_next_repair(installs, monkeypatch):
    with installs() as (owner, _, _):
        root, _, site = runtime(owner.home, 'first')
        owner.select(root, first=True)
        tree = DecoderTree(root)
        original = tree.entry.read_bytes()
        (site / tree.ENTRY).write_bytes(b'new reader')
        rename = Path.rename

        def block_publication(path, destination):
            if destination == tree.root:
                raise InterruptedError('move interrupted')
            return rename(path, destination)

        with monkeypatch.context() as patch:
            patch.setattr(Path, 'rename', block_publication)
            with pytest.raises(InterruptedError):
                owner.select(root)
        assert (root / 'decoder.previous' / tree.ENTRY).read_bytes() == original
        assert owner.select(root) is not None
        assert tree.entry.read_bytes() == b'new reader'
        assert not (root / 'decoder.previous').exists()


def test_refused_replacement_rename_leaves_the_published_grant(installs, monkeypatch):
    from tests._helpers.windows_decoder_profile import has_entry

    with installs() as (owner, _, _):
        root, _, site = runtime(owner.home, 'first')
        owner.select(root, first=True)
        tree = DecoderTree(root)
        sid = state(owner)['sid']
        (site / DecoderTree.ENTRY).write_bytes(b'changed')
        rename = Path.rename
        def interrupt(path, dest):
            if path == tree.root:
                raise InterruptedError('before retiring the published tree')
            return rename(path, dest)
        with monkeypatch.context() as patch:
            patch.setattr(Path, 'rename', interrupt)
            with pytest.raises(InterruptedError):
                owner.select(root)
        assert has_entry(tree.entry, sid)


@pytest.mark.parametrize('moved_by', ['copy', 'rename', 'interrupted'])
def test_relocation_reenrolls_the_surviving_home(installs, monkeypatch, moved_by):
    from daecore.document_extraction import level

    with installs() as (owner, _, _):
        root, _, _ = runtime(owner.home, 'selected')
        owner.select(root, first=True)
        store = level.RuntimeLevel(owner.home, root)
        assert store.check(lambda _: dict.fromkeys(level.protections(sys.platform), 'denied')).state == 'held'
        if moved_by == 'interrupted':
            with monkeypatch.context() as patch:
                patch.setattr(owner, '_manifest_path', lambda *_: (_ for _ in ()).throw(InterruptedError()))
                with pytest.raises(InterruptedError):
                    owner.uninstall(relocating=True)
            new_home = owner.home
        else:
            owner.uninstall(relocating=True)
            new_home = owner.home.with_name('moved')
            if moved_by == 'rename':
                owner.home.rename(new_home)
            else:
                shutil.copytree(owner.home, new_home)
        moved = provision.Installation(new_home)
        selected = new_home / 'runtime' / root.name
        try:
            assert moved.select(selected, first=True, full=False)
            assert state(moved)['home'] == str(new_home)
            assert level.RuntimeLevel(new_home, selected).observed().state == 'moment'
        finally:
            moved.uninstall()
        assert not moved.receipt.exists()


@pytest.mark.parametrize(('then', 'grant'), [('start', True), ('start', False), ('uninstall', False), ('relocate', False)])
def test_a_windows_upgrade_that_recreates_the_profile_folders_needs_no_help(installs, then, grant):
    from daecore.document_extraction import level
    from tests._helpers.windows_decoder_profile import has_entry

    with installs() as (owner, name, pool):
        earlier, _, _ = runtime(owner.home, 'earlier')
        owner.select(earlier, first=True)
        root, _, _ = runtime(owner.home, 'selected')
        owner.select(root)
        store = level.RuntimeLevel(owner.home, root)
        assert store.check(lambda _: dict.fromkeys(level.protections(sys.platform), 'denied')).state == 'held'
        if then == 'start':
            # A kept runtime that can no longer be identified must not hold the selected one back.
            (earlier / RUNTIME_USE_RECORD).write_bytes(b'damaged')
        before = state(owner)
        storage = upgrade_windows(owner, grant=grant)
        assert name.lower() in pool.profiles()
        if then == 'start':
            assert owner.select(root, full=False)
            after = state(owner)
            assert not any(has_entry(path, after['sid']) for path in (storage, storage / 'Temp'))
            assert after['storage'] == dict(path=before['storage']['path'], identity=provision.access.identity(storage),
                                            profile_folder=provision.access.identity(storage.parent))
            # The level was measured on the folder that is gone.
            assert level.RuntimeLevel(owner.home, root).observed().state == 'moment'
            assert owner.program(root)
        else:
            owner.uninstall(relocating=then == 'relocate')
            assert not owner.receipt.exists() and name.lower() not in pool.profiles() and not storage.parent.exists()


@pytest.mark.parametrize('rebound', [False, True])
def test_retry_after_registration_disappears_checks_profile_folder_identity(tmp_path, monkeypatch, rebound):
    from daecore.runtime_use import ensure_runtime_control_pool

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    owner = provision.Installation(tmp_path / 'home', profile_prefix='DaecoreTest.')
    owner.home.mkdir()
    name = 'a' * 32
    sid = 'S-1-15-2-42'
    monkeypatch.setattr(provision.profiles, 'decoder_profile_sid', lambda _: sid)
    monkeypatch.setattr(provision.access, 'profile_exists', lambda *_: False)
    profile = tmp_path / 'Packages' / ('DaecoreTest.' + name)
    storage = profile / 'AC'
    storage.mkdir(parents=True)
    receipt = dict(installation=name, home=str(owner.home), sid=sid, phase='removing', runtimes={}, bases={},
                   access_mask=provision.access.READ_EXECUTE,
                   storage=dict(path=str(storage), identity=provision.access.identity(storage),
                                profile_folder=provision.access.identity(profile)))
    ensure_runtime_control_pool(owner.pool, owner.home)
    owner.receipt.write_bytes(json.dumps(receipt).encode())
    if rebound:
        profile.rename(profile.with_name('original'))
        profile.mkdir()
        with pytest.raises(OSError, match='rebound'):
            owner.uninstall()
        assert owner.receipt.exists() and profile.is_dir()
    else:
        owner.uninstall()
        assert not owner.receipt.exists() and not profile.exists()


@pytest.mark.parametrize('operation', ['create_decoder_profile', 'delete_decoder_profile'])
def test_profile_change_is_recoverable_before_its_call_returns(installs, monkeypatch, operation):
    with installs() as (owner, name, pool):
        root, _, _ = runtime(owner.home, 'first')
        removing = operation.startswith('delete')
        if removing:
            owner.select(root, first=True)
        native = getattr(provision.profiles, operation)

        def interrupt(moniker):
            assert moniker == name and state(owner)['phase'] == ('removing' if removing else 'active')
            assert state(owner)['bases'] and state(owner)['runtimes']
            native(moniker)
            raise InterruptedError('after profile change')

        with monkeypatch.context() as patch:
            patch.setattr(provision.profiles, operation, interrupt)
            with pytest.raises(InterruptedError, match='after profile change'):
                if removing:
                    owner.uninstall()
                else:
                    owner.select(root, first=True)
        assert owner.receipt.exists()
        recovered = provision.Installation(owner.home)
        if removing:
            recovered.uninstall()
            assert not recovered.receipt.exists() and name.lower() not in pool.profiles()
        else:
            recovered.select(root)
            assert state(recovered)['storage'] and name.lower() in pool.profiles()


def test_exact_acl_on_scratch_survives_repeated_repair_and_removal(tmp_path):
    import win32security as security

    from tests._helpers.windows_decoder_profile import has_entry

    # Derivation alone creates no OS profile. This path also exercises ACL handling without registry writes.
    sid = provision.profiles.decoder_profile_sid('DaecoreTest.' + uuid4().hex)
    folder = tmp_path / 'runtime'
    folder.mkdir()
    child = folder / 'reader.py'
    child.write_bytes(b'')
    identity = provision.access.identity(folder)

    def permissions(path):
        descriptor = security.GetNamedSecurityInfo(str(path), security.SE_FILE_OBJECT,
                                                   security.DACL_SECURITY_INFORMATION)
        acl = descriptor.GetSecurityDescriptorDacl()
        return descriptor.GetSecurityDescriptorControl()[0], [acl.GetAce(i) for i in range(acl.GetAceCount())]

    before = [permissions(path) for path in (folder, child)]
    try:
        provision.access.apply_entry(folder, identity, sid, fresh=True)
        for _ in range(2):
            provision.access.apply_entry(folder, identity, sid)
            assert has_entry(child, sid)
        with pytest.raises(OSError, match='pre-existing'):
            provision.access.apply_entry(folder, identity, sid, fresh=True)
        assert has_entry(child, sid)
    finally:
        provision.access.apply_entry(folder, identity, sid, remove=True)
    assert not has_entry(child, sid) and not has_entry(folder, sid)
    for (flags, entries), path in zip(before, (folder, child), strict=True):
        after_flags, after_entries = permissions(path)
        assert after_entries == entries
        # Windows can mark that inheritance was propagated. Every other control bit, including protection, must match.
        assert after_flags in (flags, flags | security.SE_DACL_AUTO_INHERITED)


def test_private_root_inherits_access_without_site_grants(tmp_path, monkeypatch):
    from tests._helpers.windows_decoder_profile import has_entry

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    runtime_root, _, site = runtime(tmp_path / 'home', 'first')
    tree = DecoderTree(runtime_root)
    with tree.replacement(provision.access.identity(runtime_root), None) as staged:
        staged.rename(tree.root)
    sid = provision.profiles.decoder_profile_sid('DaecoreTest.' + uuid4().hex)
    bound = provision.access.identity(tree.root)
    try:
        provision.access.apply_entry(tree.root, bound, sid)
        assert has_entry(tree.entry, sid)
        assert not any(has_entry(p, sid) for p in (site, site / tree.ENTRY, runtime_root))
    finally:
        provision.access.apply_entry(tree.root, bound, sid, remove=True)
    assert not has_entry(tree.entry, sid)


def test_rebound_folder_is_preserved_and_receipt_survives(installs):
    from tests._helpers.windows_decoder_profile import has_entry

    with installs() as (owner, _, _):
        root, _, _ = runtime(owner.home, 'first')
        owner.select(root, first=True)
        original = DecoderTree(root).root
        aside = root / 'aside'
        original.rename(aside)
        original.mkdir()
        try:
            (root.parent / 'current').write_text(str(root))
            with pytest.raises(OSError, match='rebound'):
                owner.select(None, full=False)
            with pytest.raises(OSError, match='replaced|rebound'):
                owner.uninstall()
            assert owner.receipt.exists()
            assert not has_entry(original, state(owner)['sid'])
        finally:
            original.rmdir()
            aside.rename(original)


def test_orphan_sweep_preserves_live_installation(installs):
    import subprocess

    from tests._helpers import windows_decoder_profile

    with installs() as (owner, name, pool):
        root, base, _ = runtime(owner.home, 'live')
        owner.select(root, first=True)
        result = subprocess.run([sys.executable, '-B', windows_decoder_profile.__file__, pool.base],
                                capture_output=True, check=True, timeout=90)
        orphan = result.stdout.decode().strip()
        assert pool.owns(orphan) and orphan.lower() != name.lower()
        pool.sweep()
        assert orphan.lower() not in pool.profiles()
        assert not windows_decoder_profile.has_entry(pool.base / orphan / 'program',
                                                     provision.profiles.decoder_profile_sid(orphan))
        assert name.lower() in pool.profiles() and windows_decoder_profile.has_entry(base, state(owner)['sid'])


def test_two_installations_have_independent_profiles_and_access(installs):
    from tests._helpers.windows_decoder_profile import has_entry

    with installs() as (first, first_name, pool):
        first_runtime, first_base, _ = runtime(first.home, 'same-name')
        first.select(first_runtime, first=True)
        first_sid = state(first)['sid']
        with installs() as (second, second_name, _):
            second_runtime, second_base, _ = runtime(second.home, 'same-name')
            second.select(second_runtime, first=True)
            second_sid = state(second)['sid']
            assert first_sid != second_sid and first_name != second_name
            assert not has_entry(first_base, second_sid) and not has_entry(second_base, first_sid)
            pool.sweep()
            second.uninstall()
            assert second_name.lower() not in pool.profiles()
            assert first_name.lower() in pool.profiles() and has_entry(first_base, first_sid)


@pytest.mark.parametrize(('purge', 'deferred'), [(False, False), (True, False), (False, True), (True, True)])
def test_uninstall_releases_access_before_runtime_disposal(installs, fake_home, monkeypatch, purge, deferred):
    from daecore import exit_codes
    from daecore.cli.commands.uninstall import cmd_uninstall
    from daecore.relay_support.environment import REMOVE_HOME_EXIT, REMOVE_RUNTIME_EXIT
    from daecore.setup import uninstall_execution
    from tests._helpers.windows_decoder_profile import has_entry
    from tests.setup.test_uninstall import _never_stop_daemon, _uninstall_args

    _never_stop_daemon(monkeypatch)
    monkeypatch.setattr(uninstall_execution, 'launcher_removes_runtime', lambda _: deferred)
    # A runtime left for the waiting launcher ends with the code that asks it to finish the removal.
    finished = (REMOVE_HOME_EXIT if purge else REMOVE_RUNTIME_EXIT) if deferred else exit_codes.OK
    with installs() as (owner, name, pool):
        root, base, site = runtime(owner.home, 'first')
        owner.select(root, first=True)
        sid = state(owner)['sid']
        args = _uninstall_args(dry_run=True, purge=purge, confirm_purge='PURGE' if purge else None)
        receipt = owner.receipt.read_bytes()
        assert cmd_uninstall(args) == exit_codes.OK
        assert owner.receipt.read_bytes() == receipt and name.lower() in pool.profiles()
        assert has_entry(base, sid) and has_entry(DecoderTree(root).entry, sid)
        args.dry_run = False
        assert cmd_uninstall(args) == finished
        assert name.lower() not in pool.profiles() and not owner.receipt.exists()
        assert not has_entry(base, sid)
        assert root.exists() == deferred
        if deferred:
            assert not has_entry(site / 'pypdfium2', sid) and not has_entry(DecoderTree(root).entry, sid)


def test_provisioned_reader_grants_decode_and_storage_denies(installs, tmp_path_factory, monkeypatch):
    import time

    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[2] / 'scripts')
    from installation_verifier import document_reader

    from daecore.document_extraction import frames, limits
    from tests._helpers import extracted_documents
    from tests._helpers.windows_decoder_profile import profile_storage
    from tests.indexing.test_windows_decoder_launcher import copy_runtime, running, watched_child

    samples = tmp_path_factory.mktemp('provision-samples')
    documents = {'.' + fmt: getattr(extracted_documents, fmt)(samples / ('guide.' + fmt)).read_bytes()
                 for fmt in ('pdf', 'html', 'docx', 'pptx')}
    with installs() as (owner, name, _):
        root, base, site = runtime(owner.home, 'first')
        source = tmp_path_factory.mktemp('reader-copies')
        copied_exe, copied_entry, copied_site = copy_runtime(source, documents)
        shutil.copytree(copied_exe.parent, base, dirs_exist_ok=True)
        shutil.copytree(copied_site, site, dirs_exist_ok=True)
        shutil.copytree(copied_entry.parents[1], site / 'daecore', dirs_exist_ok=True)
        # Exercise the same order as managed runtime creation, including signed Python's alias.
        prepare_process_names(root)
        service = base / 'Daecore.exe'
        if not service.samefile(base / 'python.exe'):
            assert (base / 'daecore-check' / 'python3.dll').samefile(base / 'python3.dll')
        entry = site / 'daecore' / 'document_extraction' / 'entry.py'
        from daecore.decoder_activation import activate_selected
        from daecore.document_extraction import extract_document
        from daecore.file_hash import sha256_file

        (root.parent / 'current').write_text(str(root))
        assert document_reader.probe(root, vars(extracted_documents))['level'] == 'moment'
        with activate_selected(daemon=False, first=True) as note:
            assert note is None
            for suffix in documents:
                path = samples / ('guide' + suffix)
                assert extract_document(path, suffix=suffix, sha256=sha256_file(path)).disposition == 'parsed'
        spawn = owner.program(root)
        started = time.perf_counter()
        assert owner.select(None, full=False) is not None
        print(f'enrolled_start_repair={time.perf_counter() - started:.3f}s')
        # An installation has neither library.
        for library in ('docx', 'pptx'):
            monkeypatch.setitem(sys.modules, library, None)
        assert document_reader.probe(root, vars(extracted_documents)) == {
            'level': 'held', 'protections': dict.fromkeys(document_reader.PROTECTIONS, 'denied'),
            'formats': dict.fromkeys(('pdf', 'docx', 'pptx', 'html'), True),
        }
        tree = DecoderTree(root)
        layout = name, base / 'python.exe', entry, site
        replies = {}
        for confined in (False, True):
            if confined:
                # Neither program nor package imports can fall back to the installed site.
                site.rename(site.with_name('withheld-site'))
            process = watched_child(spawn(), confined=True) if confined else running(layout, confined=False)
            with process as child:
                frames.receive(child.stdout, frames.READY, 0)
                for number, (suffix, data) in enumerate(documents.items(), 1):
                    frames.send(child.stdin, suffix.encode(), number, data)
                    reply = frames.receive(child.stdout, frames.RESULT, number)
                    assert json.loads(reply)['disposition'] == 'parsed'
                    if confined:
                        assert reply == replies[suffix]
                    else:
                        replies[suffix] = reply
        storage = profile_storage(state(owner)['sid'])
        target = storage / 'reader-write-test'
        assert storage.parent.name.casefold() == name.casefold()
        script = tree.entry.with_name('storage_probe.py')
        probe = (f'from pathlib import Path\ntry:\n    Path({str(target)!r}).write_bytes(b"x")\n'
                 'except PermissionError:\n    print("denied")\nelse:\n    print("allowed")\n')
        script.write_text(probe)

        def storage_is_closed():
            for confined in (False, True):
                with running((name, base / 'python.exe', script, tree.root), confined=confined) as child:
                    assert child.stdout.readline().strip() == (b'denied' if confined else b'allowed')
                    assert child.wait(limits.WORKER_SECONDS) == 0
                if not confined:
                    assert target.read_bytes() == b'x'
                    target.unlink()
            assert not target.exists()

        storage_is_closed()
        upgrade_windows(owner)
        with running((name, base / 'python.exe', script, tree.root), confined=True) as child:
            assert child.stdout.readline().strip() == b'allowed'  # Until the reader is prepared again.
        target.unlink()
        script.unlink()  # The repair measures the private tree as it was published.
        site.with_name('withheld-site').rename(site)
        with activate_selected(daemon=False, first=True) as note:
            assert note is None
        script.write_text(probe)
        storage_is_closed()
