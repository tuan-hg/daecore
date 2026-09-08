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

# Daemon-resident document-embedding session for watched-file deltas, keyed by
# the corpus-embedding placement it was built for. Distinct from `_model` (the
# CPU query-path embedder): incremental file changes embed on the profile's
# corpus placement, and rebuilding this session per changed file was the
# repeated multi-second cold load the residency exists to remove. Guarded by
# _singleton_lock; invalidated when the placement changes or the corpus
# embedding role trips the shared circuit breaker.
_delta_embedder = None
_delta_embedder_key: tuple | None = None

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

# Single-start guard so a cold-path refusal starts at most one background
# recall warm-up thread per process.
_recall_warm_start_started: bool = False

# RLock: allows the same thread to reacquire (needed when _get_config is called
# from within a block that already holds _singleton_lock).
_singleton_lock: threading.RLock = threading.RLock()

# Canonical generated-memory store + encrypted projection drainer. The store is
# the canonical write boundary; the drainer only publishes a derived index.
_memory_store = None
_outbox_drainer = None

# Serialises every index-write path. Held by _background_rebuild_and_swap for
# the full build + swap window and by active-index backup restore.
# An explicit refresh landing mid-background-rebuild would otherwise race the
# file replace and clobber its update.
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

# Corpus and native-memory changes have separate bounded queues, workers, and
# operation authorities.  Constructed lazily after config resolution and
# closed when the HTTP transport unwinds.
_change_queues_lock: threading.Lock = threading.Lock()
_corpus_change_queue = None
_native_change_queue = None

# Index identity captured when a corpus scope exhausted its recovery attempts.
# A later event whose current identity differs proves an authoritative refresh
# published since the block, so the scope re-arms for one fresh bounded
# recovery. Keyed by queue scope; guarded by _change_queues_lock.
_corpus_blocked_identities: dict = {}

# watchdog.observers.Observer instance; None until watcher boots.
_watcher_observer = None

# True once the Observer has started successfully this process lifetime.
_watcher_started: bool = False
_watcher_started_lock: threading.Lock = threading.Lock()
_watcher_watch_count: int = 0
_watcher_requested_watch_count: int = 0

# Live re-arm state for registry availability reconciliation: the boot-time
# event handler, the normalized paths already scheduled on the observer, and
# the daemon config watch specs are resolved against. Lets the lifecycle
# poller schedule a newly re-enabled workspace's watch without a restart.
_watcher_handler = None
_watcher_scheduled_paths: set[str] | None = None
_watcher_root_config = None

# Paths the startup change sweep enqueued this boot, in normcase form, each
# mapped to the corpus scope it was routed under. The delta worker consumes a
# path's claim on the first attempt that reaches it and marks that delta event
# as a replay, so cold-start telemetry can separate sweep work from live edits.
# A claim whose path never reaches the worker is released where its routing
# ends, and a scope that absorbs its paths into one authoritative recovery, or
# blocks, releases every claim it holds. Each sweep publishes a new mapping in
# one attribute assignment; every consume and release takes the lock, so a
# scope-wide release never iterates a mapping the worker is popping.
_startup_replay_pending: dict[str, str] = {}
_startup_replay_lock: threading.Lock = threading.Lock()

# Native-memory filesystem observation is independent of corpus live reindex.
# Startup/periodic native reconciliation remains useful even when this observer
# cannot start, so it has its own lifecycle and health state. Watch handles are
# kept by normalized root so disconnect can unschedule obsolete roots in place.
_native_watcher_observer = None
_native_watcher_handler = None
_native_watcher_watches: dict[str, object] | None = None
_native_watcher_root_config = None
_native_watcher_started: bool = False
_native_watcher_started_lock: threading.Lock = threading.Lock()
_native_watcher_watch_count: int = 0
_native_watcher_requested_watch_count: int = 0

# Set before HTTP transport shutdown tears down background services.  The boot
# thread consults it before and after constructing observers, closing the race
# where the main transport unwinds while background startup is still running.
_lifecycle_stopping: threading.Event = threading.Event()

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
