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


def main(handler=None, *, before_policy=None):
    # The parent supplies the selected interpreter's package directories. Site startup can execute .pth
    # hooks that acquire runtime pins in the user's home. The parent already holds the runtime for this child.
    arguments = sys.argv[1:]
    parent_job = os.name == 'nt' and arguments[:1] == ['--parent-job']
    confined_posix = os.name == 'posix' and arguments[:1] == ['--confined-posix']
    libraries = arguments[2:] if confined_posix else arguments[1:] if parent_job else arguments
    sys.path.extend(libraries)
    if os.name == 'nt' and not parent_job:
        for library in libraries:
            sys.path.extend([str(Path(library, 'win32')), str(Path(library, 'win32', 'lib'))])
        import pywin32_bootstrap  # noqa: F401 - initialize the DLL search path without running .pth hooks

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

    (handler or serve)(parent_job=parent_job, before_ready=before_ready)


if __name__ == '__main__':
    main()
