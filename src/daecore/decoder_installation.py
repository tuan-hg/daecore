"""Journal the Windows decoder's installation-owned profile and access entries outside the removable home."""
from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore._atomic_file import publish_bytes
from daecore.decoder_tree import DecoderTree
from daecore.document_extraction import windows_access as access
from daecore.document_extraction import windows_launcher as profiles
from daecore.file_replace import held_by_another_program
from daecore.held_lock import acquire_held_lock
from daecore.private_files import control_directory, read_control_bytes
from daecore.relay_support.runtime_selection import (
    installed_package_root,
    read_runtime_pointer,
    venv_base_python,
)

_RECEIPT = 'decoder-access.json'
_RECEIPT_BYTES = 1 << 20
_MANIFEST_BYTES = 8 << 20


def _move_tree(source, destination, expected):
    """Retry a Windows sharing conflict on the same enrolled tree. Path.rename refuses an occupied destination."""
    delays = iter((0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 2.0))
    while True:
        if access.identity(source) != expected:
            raise OSError(f'decoder tree changed before its move: {source}')
        try:
            return source.rename(destination)
        except OSError as exc:
            delay = next(delays, None)
            if delay is None or not held_by_another_program(exc):
                raise
            time.sleep(delay)


def _sid(name):
    try:
        return profiles.decoder_profile_sid(name)
    except (ImportError, AttributeError) as error:
        raise OSError('the selected core cannot manage Windows decoder profiles') from error


def _check_storage(path, name):
    if (not path.is_absolute() or '..' in path.parts or path.name.casefold() != 'ac'
            or path.parent.name.casefold() != name.casefold() or path.parent.parent.name.casefold() != 'packages'):
        raise OSError('unexpected decoder profile storage path')


def _layout(home, runtime):
    from _daecore_entry import managed_python_root
    from daecore.managed_pythons import versioned_python_folder

    if runtime.parent != home / 'runtime' or not runtime_use.is_managed_runtime_location(runtime):
        raise OSError('decoder requires an immediate managed runtime')
    with control_directory(runtime):
        enrollment = runtime_use.runtime_use_record(runtime)
        if enrollment is None or Path(enrollment['control']) != runtime_use.runtime_control_directory(home):
            raise OSError('decoder runtime is not enrolled by this installation')
        site = runtime / 'Lib' / 'site-packages'
        if installed_package_root(runtime) != site / 'daecore':
            raise OSError('decoder program must be installed in the runtime site directory')
        base_exe = venv_base_python(runtime)
        if (base_exe is None or base_exe.parent.parent != managed_python_root()
                or not versioned_python_folder(base_exe.parent)):
            raise OSError('decoder base interpreter is outside its versioned installation folder')
        return enrollment['id'], access.identity(runtime), base_exe


class Installation:
    """One durable namespace for all retained runtimes of this installation."""

    def __init__(self, home, *, profile_prefix='Daecore.Decoder.'):
        self.home = Path(home).absolute()
        self._profile_prefix = profile_prefix
        self.pool = runtime_use.runtime_control_directory(self.home)
        self.receipt = self.pool / _RECEIPT

    def _profile_name(self, installation):
        return self._profile_prefix + installation

    @contextmanager
    def _locked(self, *, create=False):
        if not create:
            try:
                self.receipt.lstat()
            except FileNotFoundError:
                yield None
                return
        runtime_use.ensure_runtime_control_pool(self.pool, self.home)
        with control_directory(self.pool, private=True):
            lock = acquire_held_lock(self.pool / 'decoder-access.lock', purpose='decoder-provision')
            if lock is None:
                raise OSError('decoder provisioning is already active')
            with lock:
                try:
                    raw = read_control_bytes(self.receipt, max_bytes=_RECEIPT_BYTES)
                except FileNotFoundError:
                    state = None
                else:
                    try:
                        state = json.loads(raw)
                        self._validate(state)
                    except (KeyError, TypeError, ValueError, AttributeError) as error:
                        raise OSError('invalid decoder provisioning receipt') from error
                yield state

    def _validate(self, state):
        from _daecore_entry import managed_python_root
        from daecore.managed_pythons import versioned_python_folder

        if (not isinstance(state, dict) or Path(state['home']) != self.home
                or not re.fullmatch(r'[0-9a-f]{32}', state.get('installation', ''))
                or state.get('sid') != _sid(self._profile_name(state['installation']))
                or state.get('access_mask') != access.READ_EXECUTE
                or state.get('phase') not in {'active', 'removing', 'relocating'}):
            raise OSError('decoder provisioning receipt does not identify this installation')
        if state['storage'] is not None:
            _check_storage(Path(state['storage']['path']), self._profile_name(state['installation']))
        for name, record in state['runtimes'].items():
            root = self.home / 'runtime' / name
            if (root.name != name or not runtime_use.is_managed_runtime_location(root)
                    or not re.fullmatch(r'[0-9a-f]{32}', record['enrollment'])):
                raise OSError('invalid decoder runtime receipt')
            if 'retiring' in record:
                destination = Path(record['retiring'])
                if (not destination.is_absolute() or '..' in destination.parts or destination.name != name
                        or destination.parent.name != 'payload'
                        or not re.fullmatch(r'runtime-prune-[0-9a-f]{32}', destination.parent.parent.name)):
                    raise OSError('invalid decoder retirement destination')
            if record['identity'] is None:
                raise OSError('missing decoder runtime identity')
            for identity in (record['identity'], record['tree'], record.get('previous_tree')):
                if identity is not None and (not isinstance(identity, list) or len(identity) != 2
                                             or not all(type(n) is int for n in identity)):
                    raise OSError('invalid decoder directory identity')
            if record['base'] not in state['bases']:
                raise OSError('decoder receipt lacks its base interpreter')
        for key in state['bases']:
            path = Path(key)
            if path.parent != managed_python_root() or not versioned_python_folder(path):
                raise OSError('decoder receipt names an unexpected base folder')

    def _save(self, state):
        self._validate(state)
        body = json.dumps(state, sort_keys=True).encode()
        if len(body) > _RECEIPT_BYTES:
            raise OSError('decoder provisioning receipt exceeds its read bound')
        publish_bytes(self.receipt, body)

    @contextmanager
    def _storage(self, state):
        storage = access.storage_folder(state['sid'])
        _check_storage(storage, self._profile_name(state['installation']))
        with control_directory(storage):
            binding = {'path': str(storage), 'identity': access.identity(storage),
                       'profile_folder': access.identity(storage.parent)}
            previous = state['storage']
            if previous != binding:
                if previous is not None and previous['path'] != binding['path']:
                    raise OSError('decoder profile storage was rebound')
                # A Windows feature update gives every profile new folders at the same path. Callers have checked that
                # the profile is still registered to this installation, so the folder Windows names for it is its own.
                self._forget_levels(state)
                state['storage'] = binding
                self._save(state)
            yield storage, binding['identity']

    def _forget_levels(self, state):
        """A level counts only for the storage folder it was measured with."""
        from daecore.document_extraction.level import RuntimeLevel

        for name in state['runtimes']:
            try:
                level = RuntimeLevel(self.home, self.home / 'runtime' / name)
            except OSError:
                continue  # Nothing can read a level whose runtime cannot be identified.
            level.discard()

    @staticmethod
    def _revoke(tree, record, sid):
        if tree.present(record['tree']):
            access.apply_entry(tree.root, record['tree'], sid, remove=True)

    def _manifest_path(self, record):
        return self.pool / ('decoder-tree-' + record['enrollment'] + '.json')

    def program(self, runtime):
        """Open a published enrollment for a command without repairing or granting access."""
        with self._locked() as state:
            if state is None or state['phase'] != 'active':
                raise OSError('document reader installation is unavailable')
            enrollment, identity, base = _layout(self.home, runtime)
            record = state['runtimes'].get(runtime.name)
            tree = DecoderTree(runtime)
            if (not record or 'retiring' in record or record['enrollment'] != enrollment or record['identity'] != identity
                    or record['base'] != str(base.parent) or not tree.present(record['tree'])
                    or access.identity(base.parent) != state['bases'][record['base']] or not state['storage']):
                raise OSError('document reader enrollment is unavailable')
            return self._program(base, tree, state, enrollment)

    def _program(self, base, tree, state, enrollment):
        from daecore.document_extraction.level_probe import ProbeProgram

        return ProbeProgram(base, tree.entry, (tree.root,), self._profile_name(state['installation']),
                            Path(state['storage']['path']), enrollment)

    def _finish_tree_swap(self, tree, record, state):
        """Finish or restore an interrupted swap before reusing or retiring this runtime."""
        if 'previous_tree' not in record:
            return
        previous = tree.root.with_name('decoder.previous')
        prior_id = record['previous_tree']
        with control_directory(tree.runtime):
            if access.identity(tree.runtime) != record['identity']:
                raise OSError('decoder runtime was rebound during publication')
            try:
                current = access.identity(tree.root)
            except FileNotFoundError:
                current = None
            if current == record['tree']:
                if tree.present(prior_id, path=previous):
                    access.apply_entry(previous, prior_id, state['sid'], remove=True)
                    with tree.work() as payload:
                        _move_tree(previous, payload / 'previous', prior_id)
            else:
                if current is None:
                    _move_tree(previous, tree.root, prior_id)
                elif current != prior_id:
                    raise OSError('decoder publication target was rebound')
                record['tree'] = prior_id
            del record['previous_tree']
            self._save(state)

    def _publish_tree(self, tree, staged, record, state):
        prior_id = record['tree']
        previous = tree.root.with_name('decoder.previous')
        if tree.present(prior_id):
            # This fixed backup stays outside disposable staging until the new tree is published.
            if file_probe.path_exists(previous, follow_symlinks=False):
                raise OSError(f'decoder rollback folder is occupied: {previous}')
            record['previous_tree'] = prior_id
        record['tree'] = access.identity(staged)
        self._save(state)
        try:
            if 'previous_tree' in record:
                _move_tree(tree.root, previous, prior_id)
            _move_tree(staged, tree.root, record['tree'])
        finally:
            self._finish_tree_swap(tree, record, state)

    def select(self, runtime, *, first=False, full=True):
        """Return the enrolled reader's launcher after repairing its private copy and access."""
        with self._locked(create=first) as state:
            if state is not None and state['phase'] == 'relocating':
                # The move was interrupted before copying. This home still owns the physical targets.
                self._remove(state)
                state = None
            if state is None and not first:
                return
            from daecore.security.key_material import home_identity

            if runtime is None:
                runtime = read_runtime_pointer(self.home / 'runtime' / 'current')
                if runtime is None:
                    raise OSError('decoder installation has no selected runtime')
            runtime = Path(runtime).absolute()
            enrollment, runtime_id, base_exe = _layout(self.home, runtime)
            base = base_exe.parent
            installation = home_identity(home=self.home)
            if installation is None or (state is not None and state['installation'] != installation):
                raise OSError('decoder installation has no matching Daecore home identity')
            if state is None:
                name = self._profile_name(installation)
                sid = _sid(name)
                if access.profile_exists(name, sid):
                    raise OSError('new decoder profile name already exists')
                state = dict(installation=installation, home=str(self.home), sid=sid, phase='active',
                             access_mask=access.READ_EXECUTE, storage=None, runtimes={}, bases={})
            if state['phase'] != 'active':
                raise OSError('decoder profile removal is pending')
            before = json.dumps(state, sort_keys=True)
            name, sid = self._profile_name(state['installation']), state['sid']
            prior = state['runtimes'].get(runtime.name)
            if prior and (prior['enrollment'] != enrollment or prior['identity'] != runtime_id
                          or prior['base'] != str(base)):
                raise OSError('decoder runtime enrollment was rebound')
            tree = DecoderTree(runtime)
            record = prior or dict(enrollment=enrollment, identity=runtime_id, base=str(base), tree=None)
            self._finish_tree_swap(tree, record, state)
            tree.present(record['tree'])
            record.pop('retiring', None)
            state['runtimes'][runtime.name] = record
            base_id = access.identity(base)
            if str(base) not in state['bases']:
                access.apply_entry(base, base_id, sid, fresh=True, interpreter=True)
                state['bases'][str(base)] = base_id
            elif state['bases'][str(base)] != base_id:
                raise OSError('decoder base interpreter was rebound')
            if before != json.dumps(state, sort_keys=True):
                self._save(state)
            manifest_path = self._manifest_path(record)
            manifest = None
            if prior and not full:
                try:
                    manifest = read_control_bytes(manifest_path, max_bytes=_MANIFEST_BYTES)
                except FileNotFoundError:
                    pass  # Publication stopped before the verified manifest became durable.
            with tree.replacement(runtime_id, record['tree'], manifest=manifest) as staged:
                if staged is not None:
                    self._publish_tree(tree, staged, record, state)
                if staged is not None or manifest is None:
                    metadata = tree.manifest()
                    if len(metadata) > _MANIFEST_BYTES:
                        raise OSError('private decoder manifest exceeds its read bound')
                    publish_bytes(manifest_path, metadata)
            if not access.profile_exists(name, sid):
                if state['storage'] is not None:
                    previous = Path(state['storage']['path'])
                    if previous.parent.exists():
                        if access.identity(previous) != state['storage']['identity']:
                            raise OSError('unregistered decoder storage belongs to an unknown generation')
                    else:
                        state['storage'] = None
                        self._save(state)
                # The OS can name the storage directory only after creating the profile.
                profiles.create_decoder_profile(name)
            with self._storage(state) as (storage, object_id):
                access.restrict_storage(storage, object_id, sid)
            access.restrict_registry(name, sid)
            access.apply_entry(base, base_id, sid, interpreter=True)
            access.apply_entry(tree.root, record['tree'], sid)
            return self._program(base_exe, tree, state, enrollment)

    def retiring(self, runtime, destination):
        """Bind the runtime-prune owner's destination before it moves the runtime with its private tree."""
        with self._locked() as state:
            if state is None or runtime.name not in state['runtimes']:
                return
            prior = state['runtimes'][runtime.name]
            if runtime.parent != self.home / 'runtime' or access.identity(runtime) != prior['identity']:
                raise OSError('decoder retirement target changed')
            self._finish_tree_swap(DecoderTree(runtime), prior, state)
            prior['retiring'] = str(destination)
            self._save(state)

    def retire(self, runtime, destination):
        """Finish under the exclusive pin, on either side of a restart after detachment."""
        with self._locked() as state:
            if state is None or runtime.name not in state['runtimes']:
                return
            prior = state['runtimes'][runtime.name]
            if runtime.parent != self.home / 'runtime' or prior.get('retiring') != str(destination):
                raise OSError('decoder retirement lacks its recorded destination')
            self._revoke_runtime(destination, prior, state['sid'])
            self._manifest_path(prior).unlink(missing_ok=True)
            del state['runtimes'][runtime.name]
            if all(item['base'] != prior['base'] for item in state['runtimes'].values()):
                access.apply_entry(Path(prior['base']), state['bases'][prior['base']], state['sid'],
                                   remove=True, interpreter=True)
                del state['bases'][prior['base']]
            self._save(state)

    def _revoke_runtime(self, path, record, sid):
        with control_directory(path):
            if access.identity(path) != record['identity']:
                raise OSError('decoder removal target was rebound')
            self._revoke(DecoderTree(path), record, sid)

    def uninstall(self, *, relocating=False):
        """Revoke access while the control receipt still exists, even when runtime deletion is deferred."""
        with self._locked() as state:
            if state is None:
                return
            if relocating and state['phase'] == 'removing':
                raise OSError('decoder profile removal is pending')
            if state['phase'] == 'active':
                state['phase'] = 'relocating' if relocating else 'removing'
            self._save(state)
            self._remove(state)

    def _remove(self, state):
        from daecore.tree_copy import remove_control_tree

        for name, record in state['runtimes'].items():
            runtime = self.home / 'runtime' / name
            if 'retiring' in record:
                destination = Path(record['retiring'])
                try:
                    destination.lstat()
                except FileNotFoundError:
                    pass  # The runtime-prune rename never happened.
                else:
                    runtime = destination
            self._finish_tree_swap(DecoderTree(runtime), record, state)
            self._revoke_runtime(runtime, record, state['sid'])
            if state['phase'] == 'relocating' and runtime.parent == self.home / 'runtime':
                # Copies get different file identities. The selected home will build and measure its own tree.
                tree = DecoderTree(runtime)
                with control_directory(runtime):
                    if tree.present(record['tree']):
                        remove_control_tree(tree.root)
                    from daecore.document_extraction.level import RuntimeLevel

                    RuntimeLevel(self.home, runtime).discard()
            self._manifest_path(record).unlink(missing_ok=True)
        for base, identity in state['bases'].items():
            access.apply_entry(Path(base), identity, state['sid'], remove=True, interpreter=True)
        name, sid = self._profile_name(state['installation']), state['sid']
        if access.profile_exists(name, sid):
            try:
                with self._storage(state):
                    pass  # Release directory handles before Windows deletes the profile.
            except FileNotFoundError:
                if not state['storage'] or not state['storage'].get('profile_folder'):
                    raise
                folder = Path(state['storage']['path']).parent
                if folder.exists() and access.identity(folder) != state['storage']['profile_folder']:
                    raise OSError('decoder profile folder was rebound') from None
            profiles.delete_decoder_profile(name)
        if access.profile_exists(name, sid):
            raise OSError('decoder profile removal is incomplete')
        if state['storage'] is not None:
            folder = Path(state['storage']['path']).parent
            try:
                folder.lstat()
            except FileNotFoundError:
                pass
            else:
                with control_directory(folder.parent):
                    if access.identity(folder) != state['storage'].get('profile_folder'):
                        raise OSError('unregistered decoder profile folder was rebound')
                    remove_control_tree(folder)
        self.receipt.unlink()
