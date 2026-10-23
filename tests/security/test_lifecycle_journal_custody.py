"""A journal's directory is trusted before its first published byte."""
import os
from contextlib import nullcontext
from pathlib import Path

import pytest

from daecore.daemon.maintenance.intent import (
    MaintenanceIntentError,
    begin_maintenance_intent,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import (
    MaintenanceManifestError,
    begin_maintenance_manifest,
    maintenance_manifest_path,
)
from daecore.daemon.uninstall_transaction import (
    UninstallTransactionError,
    begin_uninstall_transaction,
    uninstall_journal_path,
)
from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.operations.registry import policy_binding_for
from tests.daemon.test_maintenance_intent import isolated_control  # noqa: F401 - fixture
from tests.daemon.test_uninstall_transaction import _intent


@pytest.mark.usefixtures('isolated_control')
@pytest.mark.parametrize('kind', ['maintenance', 'manifest', 'uninstall'])
def test_writable_parent_discovered_during_preparation_cannot_receive_a_journal(tmp_path, monkeypatch, kind):
    journal = {'maintenance': maintenance_intent_path, 'manifest': maintenance_manifest_path,
               'uninstall': uninstall_journal_path}[kind]()
    plan = _intent(tmp_path) if kind == 'uninstall' else None
    operation = 'daecore.cli.store.restore'
    lease = (acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation=operation).lease
             if kind != 'uninstall' else None)
    journal.parent.mkdir(parents=True, exist_ok=True)
    mkdir, stat_path = os.mkdir, Path.stat
    changed = False
    if os.name == 'nt':
        import ntsecuritycon
        import win32security
        old = win32security.GetFileSecurity(str(journal.parent), win32security.DACL_SECURITY_INFORMATION)
    else:
        old = journal.parent.stat().st_mode

    def broaden(path, *args, **kwargs):
        nonlocal changed
        directory = kwargs.get('dir_fd')
        watched = (Path(path) == journal.parent or (
            directory is not None and Path(path).name == journal.parent.name
            and os.fstat(directory).st_ino == journal.parent.parent.stat().st_ino
        ))
        if watched and not changed:
            changed = True
            if os.name == 'nt':
                dacl = win32security.GetFileSecurity(
                    str(journal.parent), win32security.DACL_SECURITY_INFORMATION,
                ).GetSecurityDescriptorDacl()
                dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, 0, ntsecuritycon.FILE_DELETE_CHILD,
                                          win32security.ConvertStringSidToSid('S-1-1-0'))
                win32security.SetNamedSecurityInfo(str(journal.parent), win32security.SE_FILE_OBJECT,
                    win32security.DACL_SECURITY_INFORMATION, None, None, dacl, None)
            else:
                journal.parent.chmod(0o777)
        return mkdir(path, *args, **kwargs)

    def missing_until_broadened(path, *args, **kwargs):
        # Windows skips mkdir for a directory that already exists; until the
        # parent is broadened, report it missing so the race precedes the check.
        if not changed and path == journal.parent and kwargs.get('follow_symlinks', True) is False:
            raise FileNotFoundError(str(path))
        return stat_path(path, *args, **kwargs)

    with lease if lease is not None else nullcontext():
        intent = begin_maintenance_intent(lease=lease) if kind == 'manifest' else None
        try:
            monkeypatch.setattr(os, 'mkdir', broaden)
            monkeypatch.setattr(Path, 'stat', missing_until_broadened)
            with pytest.raises((OSError, MaintenanceIntentError, MaintenanceManifestError, UninstallTransactionError)):
                if kind == 'maintenance':
                    begin_maintenance_intent(lease=lease)
                elif kind == 'manifest':
                    begin_maintenance_manifest(
                        lease=lease, intent=intent, operation_journal_kind='store-restore-v1',
                        operation_journal_id='a' * 32, daemon_was_running=True,
                        operation_binding=policy_binding_for(operation),
                    )
                else:
                    begin_uninstall_transaction(plan)
            assert changed
            assert not journal.exists(), 'untrusted storage received recovery authority before refusal'
        finally:
            if os.name == 'nt':
                win32security.SetNamedSecurityInfo(str(journal.parent), win32security.SE_FILE_OBJECT,
                    win32security.DACL_SECURITY_INFORMATION, None, None, old.GetSecurityDescriptorDacl(), None)
            else:
                journal.parent.chmod(old)
