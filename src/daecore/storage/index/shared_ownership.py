"""The folder of lease files beside a shared payload catalog, which shows who still uses the catalog."""
from __future__ import annotations

from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import publish_bytes
from daecore.storage.index.errors import SchemaMismatchError

_REPARSE_POINT = 0x400


class OwnershipFolder:
    """One catalog's folder: a lease file for the catalog itself and one for each root."""

    def __init__(self, catalog: Path):
        self._catalog = catalog
        self.path = catalog.with_name(catalog.name + '.roots')
        self.control = self.path / 'catalog.lock'

    def create(self) -> None:
        self.path.mkdir()
        publish_bytes(self.control, self._witness(), overwrite=False, owner_home=self._catalog.parent)

    def require_safe_control(self) -> None:
        if file_probe.path_is_symlink(self.path) or file_probe.path_is_symlink(self.control):
            raise SchemaMismatchError('Shared retrieval catalog ownership is unsafe.')

    def require_safe_folder(self) -> None:
        if (file_probe.path_is_symlink(self.path) or not file_probe.path_is_dir(self.path)
                or getattr(self.path.lstat(), 'st_file_attributes', 0) & _REPARSE_POINT):
            raise SchemaMismatchError('Shared retrieval root ownership is missing or unsafe.')

    def proves(self, held) -> bool:
        """Whether the leased file names this catalog at this location."""
        return held.read() == self._witness()

    def _witness(self) -> bytes:
        return f'shared retrieval catalog:{self._catalog.name}\n'.encode()
