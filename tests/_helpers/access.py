"""Give another account write access, as a shared parent would by inheritance."""
from __future__ import annotations

import os
from pathlib import Path

OTHER_ACCOUNT = 'S-1-5-21-111-222-333-1005'


def grant_others_write(path: Path) -> None:
    if os.name != 'nt':
        path.chmod(0o777)
        return
    import ntsecuritycon
    import win32security

    acl = win32security.GetFileSecurity(str(path), win32security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
    acl.AddAccessAllowedAceEx(win32security.ACL_REVISION,
                              ntsecuritycon.OBJECT_INHERIT_ACE | ntsecuritycon.CONTAINER_INHERIT_ACE,
                              ntsecuritycon.FILE_GENERIC_WRITE, win32security.ConvertStringSidToSid(OTHER_ACCOUNT))
    win32security.SetNamedSecurityInfo(str(path), win32security.SE_FILE_OBJECT,
                                       win32security.DACL_SECURITY_INFORMATION, None, None, acl, None)
