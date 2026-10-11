"""Single owner of the mutable master/project-key cache."""
from __future__ import annotations

from daecore.security.key_material import derive_project_key


class _ProjectKeyCache:
    """Thread-safe lazy cache of derived project keys for daemon lifetime.

    Cache is in-process only; the keys never persist to disk. Held in
    a module-level singleton so the daemon hot path (recall, remember)
    can derive once per process-life per project.
    """

    def __init__(self) -> None:
        self._master_key: bytes | None = None
        self._cache: dict[str, bytes] = {}
        self._lock = __import__('threading').RLock()

    def set_master(self, master_key: bytes | None) -> None:
        with self._lock:
            self._master_key = master_key
            # Master rotation MUST invalidate per-project derivations.
            self._cache.clear()

    def get_project_key(self, project_id: str) -> bytes:
        with self._lock:
            if self._master_key is None:
                raise RuntimeError(
                    'project key requested before master key bootstrap; '
                    'call bootstrap_master(config=...) first.'
                )
            cached = self._cache.get(project_id)
            if cached is not None:
                return cached
            derived = derive_project_key(self._master_key, project_id)
            self._cache[project_id] = derived
            return derived

    def has_master(self) -> bool:
        with self._lock:
            return self._master_key is not None

    def clear(self) -> None:
        with self._lock:
            self._master_key = None
            self._cache.clear()


# Module-level singleton — accessed by the daemon hot path; tests rely
# on the explicit clear() handle.
_PROJECT_KEY_CACHE = _ProjectKeyCache()
