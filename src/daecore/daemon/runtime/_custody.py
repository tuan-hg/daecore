"""What the custody of a runtime's outside artifacts shares: its one failure, and where a runtime keeps its
installed files.

Two files outside the selected runtime have to agree with the runtime pointer's selection or hosts silently
run old code: the connection program (``_relay``) and the tool seed's launcher module (``_seed_launcher``);
``_currency`` reports whether both still agree. Every custody step raises :class:`RuntimeCustodyError`; a
caller that must not raise turns it into its own refusal.

A managed runtime's artifacts are located from its root by path arithmetic, never by import: the publishing
process may still have an older runtime's modules loaded, so importing the relay could resolve to the wrong
copy, and the generated relay must stay import-free of ``daecore`` regardless of who copies it.
"""
from __future__ import annotations

from pathlib import Path

from daecore import file_probe


class RuntimeCustodyError(RuntimeError):
    """A runtime artifact could not be resolved, published, or verified."""


def site_package_dirs(root: Path) -> list[Path]:
    """Installed-package directories a venv root may carry.

    Windows venvs use ``Lib/site-packages``; POSIX venvs ``lib/pythonX.Y/
    site-packages`` and, on some distributions, ``lib64``.
    """
    candidates = [root / 'Lib' / 'site-packages']
    try:
        for base in ('lib', 'lib64'):
            candidates.extend(
                path / 'site-packages'
                for path in sorted(file_probe.path_glob(root / base, 'python*'))
                if file_probe.path_is_dir(path)
            )
    except OSError:
        pass
    return candidates
