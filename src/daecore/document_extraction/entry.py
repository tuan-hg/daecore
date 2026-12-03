"""Standalone interpreter entry for native readers, without application or site startup hooks."""
from __future__ import annotations

import os
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path


class ReaderPackages:
    """Let Python import the two canonical reader packages as namespaces in this interpreter."""

    def __init__(self, directory):
        self.roots = {'daecore': directory.parent, 'daecore.document_extraction': directory}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.roots:
            spec = ModuleSpec(fullname, loader=None, is_package=True)
            spec.submodule_search_locations.append(str(self.roots[fullname]))
            return spec
        return None


def _windows_confined():
    """Check the running interpreter's own token and job before importing any document reader."""
    import ctypes
    from ctypes import wintypes

    process = wintypes.HANDLE(-1)  # GetCurrentProcess pseudo-handle
    token = wintypes.HANDLE()
    inside = wintypes.BOOL()
    container = wintypes.DWORD()
    length = wintypes.DWORD()
    kernel, security = ctypes.windll.kernel32, ctypes.windll.advapi32
    if not kernel.IsProcessInJob(process, None, ctypes.byref(inside)) or not inside:
        return False
    if not security.OpenProcessToken(process, 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
        return False
    try:
        return bool(security.GetTokenInformation(token, 29, ctypes.byref(container),  # TokenIsAppContainer
                                                 ctypes.sizeof(container), ctypes.byref(length))
                    and length.value == ctypes.sizeof(container) and container.value)
    finally:
        kernel.CloseHandle(token)


def main(handler=None, *, before_policy=None):
    # The parent supplies the selected interpreter's package directories. Site startup can execute .pth
    # hooks that acquire runtime pins in the user's home. The parent already holds the runtime for this child.
    arguments = sys.argv[1:]
    parent_job = os.name == 'nt' and arguments[:1] == ['--parent-job']
    confined_posix = os.name == 'posix' and arguments[:1] == ['--confined-posix']
    control = handler is not None and arguments[:1] == ['--probe-control']
    if not (parent_job or confined_posix or control) or (parent_job and handler is None and not _windows_confined()):
        raise SystemExit('document reader requires its platform launcher')
    sys.path.extend(arguments[2:] if confined_posix else arguments[1:])

    # The readers share source modules with the parent. Expose those two package directories as namespaces
    # so a reader import skips both application initializers.
    packages = ReaderPackages(Path(__file__).resolve().parent)
    sys.meta_path.insert(0, packages)
    try:
        before_ready = None
        if before_policy is not None:
            before_policy()
        if confined_posix:
            from daecore.document_extraction.posix_policy import prepare

            try:
                before_ready = prepare(int(arguments[1]), packages.roots['daecore'])
            except (ImportError, AttributeError, OSError) as error:
                raise SystemExit(os.EX_UNAVAILABLE) from error
        from daecore.document_extraction.worker import main as serve
    finally:
        sys.meta_path.remove(packages)

    (handler or serve)(before_ready=before_ready)


if __name__ == '__main__':
    main()
