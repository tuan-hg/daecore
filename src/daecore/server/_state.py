"""Mutable singleton state shared between server/__init__.py and server/lifecycle.py.

Both modules import from here. Neither imports from the other, so there is no
circular dependency. Every variable here is module-level; mutations go through
``_singleton_lock`` (acquired by the caller — this file is intentionally stateless
about locking to avoid introducing a threading dependency at the state level).
"""
from __future__ import annotations

import threading

from daecore.config import Config
from daecore.retrieval.searcher import SemanticSearcher

# ---------------------------------------------------------------------------
# Singleton state variables
# ---------------------------------------------------------------------------

_config: Config | None = None
_model = None
_searcher: SemanticSearcher | None = None
_stale_check_done: bool = False

# Pointer-file change token captured when `_searcher` was published (see
# storage.index_generations.generation_token). None means "no token recorded"
# — e.g. a test injected a searcher directly — and disables the reopen check
# rather than forcing a spurious reopen. Guarded by _singleton_lock.
_searcher_generation_token: tuple[int, float, int] | None = None

# True while the initial cold index build runs in the background (no prior
# snapshot existed). An empty placeholder index is served meanwhile so queries
# return empty + a 'building' status instead of blocking on the full embed.
# Set by _start_background_first_build, cleared in _background_first_build's
# finally. Guarded by _singleton_lock; surfaced by health().
_first_build_in_progress: bool = False

# True while an existing index is being rebuilt into a temp DB for atomic swap.
# Unlike first-build, a prior snapshot exists and continues serving reads.
# Guarded by _singleton_lock; prevents repeated stale recalls from spawning
# redundant background rebuild threads.
_background_rebuild_in_progress: bool = False

# Salience firing engine singleton; built lazily by
# _get_salience_engine() and shared by the /salience route + the reconciler.
_salience_engine = None

# Single-start guard so a `daemon_cold` skip starts at most one background
# warmup thread per process.
_salience_warm_start_started: bool = False

# RLock: allows the same thread to reacquire (needed when _get_config is called
# from within a block that already holds _singleton_lock).
_singleton_lock: threading.RLock = threading.RLock()

# Canonical generated-memory store + encrypted projection drainer. The store is
# the acknowledgement boundary; the drainer only publishes a derived index.
_memory_store = None
_outbox_drainer = None

# Serialises every index-write path. Held by _background_rebuild_and_swap for
# the full build + swap window and by active-index backup restore.
# A refresh_archive call landing mid-background-rebuild would otherwise race
# the file replace and clobber its update.
# Lock ordering: always acquire _rebuild_lock before _singleton_lock.
_rebuild_lock: threading.Lock = threading.Lock()

# Serialises embedder construction so two threads racing a cold model do not
# each build an ONNX session. DELIBERATELY separate from _singleton_lock:
# construction re-enters model staging, and a first-run download held under
# _singleton_lock stalls every reader of it — including the warm-admission
# gate, which then blocks in the very check meant to refuse fast.
# Lock ordering: _rebuild_lock -> _model_build_lock -> _singleton_lock.
_model_build_lock: threading.Lock = threading.Lock()

# ---------------------------------------------------------------------------
# Watcher state variables
# ---------------------------------------------------------------------------

# Per-file debounce state. Both dicts are protected by _pending_events_lock.
# `_pending_events` maps abs_path -> the monotonic timestamp at which the path
# was FIRST seen since its last drain (anchors the max-wait cap).
# `_pending_timers` maps abs_path -> its live quiet-window timer; the watchdog
# handler (re)schedules per path, the per-path drain pops both on fire.
_pending_events: dict[str, float] = {}
_pending_timers: dict[str, threading.Timer] = {}
_pending_events_lock: threading.Lock = threading.Lock()

# watchdog.observers.Observer instance; None until watcher boots.
_watcher_observer = None

# True once the Observer has started successfully this process lifetime.
_watcher_started: bool = False
_watcher_started_lock: threading.Lock = threading.Lock()

# Periodic native-memory reconciliation loop; started by the live watcher so
# source health and confirmed absence are rechecked even without later events.
_native_memory_sync_thread_started: bool = False
_native_memory_sync_thread_started_lock: threading.Lock = threading.Lock()

# Global multi-workspace watcher: cached {workspace_id: Config} resolved once at
# watcher start (each Config pinned to the SHARED global index_path + tagged
# workspace_id). A live file event resolves its workspace via the registry
# (containment) and runs the per-chunk delta against that workspace's config so
# the edit touches only the right workspace's rows. None in single-repo mode.
# Reused rather than per-event-resolved (per-event would re-run git/autodetect on
# every keystroke). A newly-absorbed workspace needs a daemon reload to be
# watched — absorb already disrupts the daemon, so this boundary is acceptable.
_watcher_workspace_configs: dict[str, object] | None = None
