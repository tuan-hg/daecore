# Environment variables

Generated from `daecore.envconf.REGISTRY` by `scripts/gen_env_vars_doc.py`.
Do not edit by hand — re-run the generator after changing the registry.

Use [the settings file](../configuring.md) for persistent configuration. Set
troubleshooting variables temporarily for the process you are diagnosing;
internal and test variables are not part of this reference.

Booleans accept only `1`, `0`, `true` and `false`, ignoring case and surrounding
whitespace. Any other supplied value, including an empty value, refuses the
read with an error naming the variable; no default is substituted. Unset a
boolean to use its default. Empty values of other types are treated as unset.

## Everyday

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_HOME` | Path | _(unset)_ | Temporary override of Daecore's folder for tests, development or a one-off `daecore setup`, which records the folder as the lasting location |
| `DAECORE_MODELS_HOME` | Path | _(unset)_ | Override for the model-asset directory |

## Troubleshooting

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_ALLOW_EMPTY_REBUILD` | bool | `false` | Allow `daecore refresh` to produce an empty index |
| `DAECORE_ARTIFACT_PRUNE_DISABLED` | bool | `false` | Emergency override that disables scheduled artifact hygiene, released-work retries and incremental database cleanup |
| `DAECORE_CLIENT_NAME` | str | _(unset)_ | Name the relay records for its agent app in place of the client's own; setup sets it where a client sends only its library name |
| `DAECORE_DAEMON_MODE` | str | `auto` | Service mode: auto \| off \| force |
| `DAECORE_DAEMON_PORT` | int | `7424` | Service HTTP port |
| `DAECORE_DAEMON_URL` | str | _(unset)_ | Connect to an explicit service URL; never authorises local auto-spawn |
| `DAECORE_DISABLE_PROFILE_FILE` | bool | `false` | Suppress profile.log writes |
| `DAECORE_EMBED_BATCH_SIZE` | int | `64` | Embedder batch size |
| `DAECORE_INGEST_MAX_RAM_PCT` | int | `95` | System-RAM percent at/above which ingest slows down — a last-resort guard against a 100%-RAM freeze, NOT a comfort margin. Below it the build runs at full batch (GPU fully utilized); at/above it the embed batch shrinks to claw back headroom. 0 or 100+ disables (also a no-op without psutil). |
| `DAECORE_LAUNCHER_SPAWN_BUDGET_SEC` | float | `30.0` | Budget for auto-spawn by an agent connection and CLI search preparation (start, identity and attachment) |
| `DAECORE_LIVE_REINDEX_DEBUG` | bool | `false` | Verbose live-reindex tracing |
| `DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC` | float | _(unset)_ | Grace after an MCP tool or CLI retrieval deadline before the service exits if its worker is still running; unset gives a read 60 seconds and a write 5, a value applies to both, 0 exits immediately, and a value above 999985 is capped there |
| `DAECORE_MODELS_READ_ONLY` | bool | `false` | Refuse to stage or modify model bundles |
| `DAECORE_ORT_INTRA_OP_THREADS` | int | `0` | Intra-op thread cap for resident ONNX sessions; 0 = auto (min(4, cpu_count)) |
| `DAECORE_PROFILE_BUILD` | bool | `false` | Emit index-build stage profile events |
| `DAECORE_PROFILE_LOG_PATH` | Path | _(unset)_ | Override profile.log path |
| `DAECORE_PROFILE_RECALL` | bool | `false` | Emit per-recall profile events |
| `DAECORE_PROFILE_WARMUP` | bool | `false` | Emit warmup profile events |
| `DAECORE_PROGRAM` | bool | `false` | Marks a connection that a program opened, as the connection file for programs does: it waits for Daecore to start, or fails with the reason. An agent app connects without tools and gets them later |
| `DAECORE_QUERY_LOG_PATH` | Path | _(unset)_ | Override queries.jsonl path |
| `DAECORE_RAM_RESERVE_MB` | int | `0` | Additional RAM headroom (MiB) beyond measured external use and its 60-second peak, for all model admission. 0 adds no fixed reserve. |
| `DAECORE_REFRESH_PRIORITY_WAIT_SEC` | int | `180` | How long a manual refresh or sync waits for an automatic build to release the index build lease. The manual run holds a priority fence: the in-flight automatic build cancels at its next durable batch boundary (its candidate work is preserved) and the service defers new automatic index mutation until the manual run finishes. 0 = fail fast on a held lease (the pre-fence behavior). |
| `DAECORE_REINDEX_LOG_PATH` | Path | _(unset)_ | Override reindex_events.jsonl path |
| `DAECORE_RERANK_MODE` | str | `replace` | Rerank mode: replace (default; cross-encoder reorder) \| off (disable) |
| `DAECORE_RESIDENCY` | str | `auto` | Force the build residency mode: auto (default; decide from probed memory) \| sequential \| offline. This overrides planning; every native batch still passes live admission. |
| `DAECORE_RESIDENCY_PROBE` | str | `auto` | Memory probes for model admission and build planning: auto (default; probe VRAM/RAM) \| off (no memory probes; attempt one row on the selected device). |
| `DAECORE_SEARCH_CACHE_MB` | int | `0` | Search cache envelope in MiB; 0 = derive from system memory with a 1,536 MiB floor |
| `DAECORE_SEARCH_PRELOAD` | bool | `true` | Load sign codes, the keyword reader and resident vector rows in the background after the service starts and after the index changes, so the next search does not wait for them |
| `DAECORE_SEARCH_THREADS` | int | `0` | Worker threads for the native sign-code sweep; 0 = auto (half the physical cores, at least one) |
| `DAECORE_SPAWN_TIMEOUT` | float | `60.0` | Seconds a spawner waits for a new service to answer /health, and the service waits for its own listener before publishing its pidfile; an ONNX cold start can take 30-60s on the first service start |
| `DAECORE_WARMUP_SKIP_REBUILD` | bool | `false` | Skip rebuild during warmup (debug) |
