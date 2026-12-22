"""How a project's folders spell a path, whatever letter case it was written in."""
from __future__ import annotations

import os
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath


def _folded(name: str) -> str:
    # A Mac also keeps an accented letter in two forms and treats them as one name.
    return unicodedata.normalize('NFC', name).casefold()


def listed_names(folder: Path) -> Mapping[str, Sequence[str]]:
    """The names a folder lists, by each name without its case."""
    names: dict[str, list[str]] = {}
    with os.scandir(folder) as entries:
        for entry in entries:
            names.setdefault(_folded(entry.name), []).append(entry.name)
    return names


def stored_spelling(path: str, root: Path, *,
                    listed: Callable[[Path], Mapping[str, Sequence[str]]] = listed_names) -> str:
    """A path that exists below ``root``, as the folders there spell it.

    Only Windows resolves a path to its stored spelling. On a volume that ignores case, a Mac resolves it to whatever was
    written, so an ignore rule or an index that knows ``private`` would not recognize ``PRIVATE``. ``listed`` may keep the
    listings of folders a caller asks about again.
    """
    folder, spelled = root, []
    for name in PurePosixPath(path).parts:
        # A volume that tells the two spellings apart opened this name as written.
        if name != name.swapcase() and os.path.lexists(folder / name.swapcase()):
            names = listed(folder).get(_folded(name), ())
            name = name if name in names or not names else names[0]
        spelled.append(name)
        folder /= name
    return '/'.join(spelled)


__all__ = ['listed_names', 'stored_spelling']
