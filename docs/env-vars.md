# DAECORE_* environment variables

Generated from `daecore.envconf.REGISTRY` by `scripts/gen_env_vars_doc.py`.
Do not edit by hand — re-run the generator after changing the registry.

Empty-string env values are treated as unset; the registry default
applies.

## config

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_ALLOW_EMPTY_REBUILD` | bool | `False` | Allow `daecore refresh` to produce an empty index |

## daemon

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_ARTIFACT_PRUNE_DISABLED` | bool | `False` | Emergency override that disables the daily artifact-hygiene task; normal policy is `[maintenance] artifact_prune_enabled` |
| `DAECORE_CLI` | Path | _(unset)_ | Absolute path to the stable `daecore` console script. Rendered into the MCP host env as the native-free relay's cold-start fallback when neither the sandboxed runtime/current interpreter nor a prior pidfile interpreter is available |
| `DAECORE_DAEMON_MODE` | str | `auto` | Daemon mode: auto \| off \| force |
| `DAECORE_DAEMON_PORT` | int | `7424` | Daemon HTTP port |
| `DAECORE_DAEMON_URL` | str | _(unset)_ | Connect to an explicit daemon URL; never authorises local auto-spawn |
| `DAECORE_INSTALL_TRANSACTION_ID` | str | _(unset)_ | Exact completed full-uninstall transaction temporarily passed by an approved install to its readiness daemon child; consumed before the daemon enters its long-lived environment (process plumbing, not an operator knob) |
| `DAECORE_LAUNCHER_SPAWN_BUDGET_SEC` | float | `30.0` | Overall daemon auto-spawn budget before a host connector gives up |
| `DAECORE_SEED_VENV` | Path | _(unset)_ | Set by the entry stub on the redirected child: the pipx seed venv this invocation came through, read by seed-drift detection (process plumbing, not an operator knob) |
| `DAECORE_SERVE_HANDOFF` | str | _(unset)_ | Set by an outdated installation on the serve successor it spawned from runtime/current, so a successor that still diverges refuses instead of hopping again (loop breaker; process plumbing, not an operator knob) |
| `DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH` | str | _(unset)_ | Developer escape hatch for deliberately serving an old installation; a stale daemon can read/write retired artifact formats. Also set to 1 by product launchers when selection uses the committed update target or newest intact runtime instead of runtime/current: retained serve guards must serve that validated fallback without handing back to the rejected pointer. Current guards still select and refuse broken managed state before consulting this marker |
| `DAECORE_SPAWN_TIMEOUT` | float | `60.0` | Daemon spawn /health probe timeout (sec); ONNX cold start can take 30-60s on first daemon spawn, so 15s was insufficient |
| `DAECORE_UPDATE_CHECK` | bool | `True` | Allow passive stable-release checks and notices; set to 0 to disable. Explicit daecore update always checks live. |
| `DAECORE_UPDATE_CONVERGENCE` | str | _(unset)_ | Set only on candidate-runtime children launched by a live update. The disabled-command gate also requires a live update-lock owner, so this marker alone grants nothing (process plumbing, not an operator knob) |

## observability

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_DISABLE_PROFILE_FILE` | bool | `False` | Suppress profile.log writes |
| `DAECORE_LIVE_REINDEX_DEBUG` | bool | `False` | Verbose live-reindex tracing |
| `DAECORE_PROFILE_BUILD` | bool | `False` | Emit index-build stage profile events |
| `DAECORE_PROFILE_LOG_PATH` | Path | _(unset)_ | Override profile.log path |
| `DAECORE_PROFILE_RECALL` | bool | `False` | Emit per-recall profile events |
| `DAECORE_PROFILE_WARMUP` | bool | `False` | Emit warmup profile events |
| `DAECORE_QUERY_LOG` | bool | `True` | Enable query log writes |
| `DAECORE_QUERY_LOG_PATH` | Path | _(unset)_ | Override queries.jsonl path |
| `DAECORE_REINDEX_LOG_PATH` | Path | _(unset)_ | Override reindex.jsonl path |

## paths

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_HOME` | Path | _(unset)_ | Override for ~/.daecore |
| `DAECORE_MODELS_HOME` | Path | _(unset)_ | Override for the model-asset directory |
| `DAECORE_MODELS_READ_ONLY` | bool | `False` | Refuse to stage or modify model bundles |

## search

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_EMBED_BATCH_SIZE` | int | `64` | Embedder batch size |
| `DAECORE_INGEST_MAX_RAM_PCT` | int | `95` | System-RAM percent at/above which ingest slows down — a last-resort guard against a 100%-RAM freeze, NOT a comfort margin. Below it the build runs at full batch (GPU fully utilized); at/above it the embed batch shrinks to claw back headroom. 0 or 100+ disables (also a no-op without psutil). |
| `DAECORE_ORT_INTRA_OP_THREADS` | int | `0` | Intra-op thread cap for resident ONNX sessions; 0 = auto (min(4, cpu_count)) |
| `DAECORE_RAM_RESERVE_MB` | int | `0` | Additional host RAM headroom (MiB) beyond measured external use and its 60-second peak, for all model admission. 0 adds no fixed reserve. |
| `DAECORE_REFRESH_PRIORITY_WAIT_SEC` | int | `180` | How long a manual refresh waits for an automatic build to yield the generation lifecycle. The manual run holds a priority fence: the in-flight automatic build cancels at its next durable batch boundary (its candidate work is preserved) and the daemon defers new automatic index mutation until the manual run finishes. 0 = fail fast on a held lease (the pre-fence behavior). |
| `DAECORE_RERANK_MODE` | str | `replace` | Rerank mode: replace (default; cross-encoder reorder) \| off (disable) |
| `DAECORE_RESIDENCY` | str | `auto` | Force the build residency mode: auto (default; decide from probed memory) \| coresident \| sequential \| cpu \| offline. This overrides planning; every native batch still passes live admission. |
| `DAECORE_RESIDENCY_PROBE` | str | `auto` | Memory probes for model admission and build planning: auto (default; probe VRAM/RAM) \| off (no memory probes; attempt one row on the selected device). |
| `DAECORE_SEARCH_CACHE_MB` | int | `0` | Search cache envelope in MiB; 0 = derive from host memory with a 1,536 MiB floor |
| `DAECORE_SEARCH_PRELOAD` | bool | `True` | Warm sign codes, the keyword reader and resident vector rows in the background after the daemon starts, so the first recall does not pay their load |
| `DAECORE_SEARCH_THREADS` | int | `0` | Worker threads for the native sign-code sweep; 0 = auto (half the physical cores, at least one) |
| `DAECORE_VRAM_RESERVE_MB` | int | `0` | Additional VRAM headroom (MiB) beyond measured external use and its 60-second peak, for all model admission. 0 adds no fixed reserve. |
| `DAECORE_WARMUP_SKIP_REBUILD` | bool | `False` | Skip rebuild during warmup (debug) |

## security

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK` | bool | `False` | Explicitly allow machine-derived encryption key fallback for development only. |

## server

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_AUTO_REFRESH_ON_STALE` | bool | `False` | Auto-trigger refresh when a read path detects a stale index |
| `DAECORE_MCP_RATE_LIMIT_PER_MIN` | int | `60` | Per-client per-tool MCP call cap over a rolling minute |
| `DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC` | float | `5.0` | Grace period after a tool timeout before Daecore terminates a worker process that is still running; 0 exits immediately, and a value above 999985 is capped there |
| `DAECORE_MCP_TOOL_TIMEOUT_SEC` | float | `30.0` | Native per-tool MCP execution timeout in seconds, from 0 (no deadline) to 999985; any other value keeps the 30-second default and leaves one note in the daemon log |

## setup

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME` | bool | `False` | Allow setup to render MCP host configs from an editable/source runtime |

## ui

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_DEBUG` | bool | `False` | Print the full traceback for an unexpected CLI failure; equivalent to `--debug` |
| `DAECORE_SHOW_DEV` | bool | `False` | Include supported advanced commands in CLI help; internal routes remain hidden |
