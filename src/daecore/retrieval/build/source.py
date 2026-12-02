"""Source paths as the index stores them."""
from __future__ import annotations

from pathlib import Path

from daecore.config import Config
from daecore.file_read import lexical_path


def source_path_to_abs(config: Config, source_path: str) -> Path:
    stored = Path(source_path)
    if stored.is_absolute():
        return stored
    return Path(config.repo_root) / stored


def normalize_source_path(abs_path: Path | str, repo_root: Path) -> str:
    """POSIX repo-relative path matching the form stored in `chunks.source_path`.

    The watcher receives absolute OS-native paths from watchdog; chunks
    are stored in POSIX forward-slash form relative to the root. Round-tripping watchdog → DB requires applying
    the same transform here. Mismatch silently produces "all chunks new"
    on every event (the DELETE finds nothing to delete and the INSERT
    succeeds against a fresh chunk_id), so this helper is load-bearing.
    """
    try:
        return lexical_path(Path(abs_path)).relative_to(lexical_path(Path(repo_root))).as_posix()
    except (OSError, ValueError):
        # A path on another drive than the root has no relative form; it keeps its absolute one.
        return lexical_path(Path(abs_path)).as_posix()


__all__ = [
    "normalize_source_path",
    "source_path_to_abs",
]
