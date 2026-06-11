# DAECORE_* environment variables

Generated from `daecore.envconf.REGISTRY` by `scripts/gen_env_vars_doc.py`.
Do not edit by hand — re-run the generator after changing the registry.

Empty-string env values are treated as unset; the registry default
applies. Deprecated entries are kept until a future release and emit a
`DeprecationWarning` at first read.


## config

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_ALLOW_EMPTY_REBUILD` | bool | `False` | Allow `daecore refresh` to produce an empty index |
| `DAECORE_ALLOW_OUTSIDE_REPO` | bool | `False` | Allow daecore.toml sources outside the repo root |
| `DAECORE_CONFIG` | Path | _(unset)_ | Path to daecore.toml (overrides repo-walk search) |
| `DAECORE_INDEX` | Path | _(unset)_ | SQLite index path (overrides [storage] path) |
| `DAECORE_MEMORY_HOME` | Path | _(unset)_ | Override for memory store root |

## daemon

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_AUTO_UPDATE` | bool | `False` | Opt in to auto-update polling |
| `DAECORE_DAEMON_MODE` | str | `auto` | Daemon mode: auto \| off \| force |
| `DAECORE_DAEMON_PORT` | int | `7424` | Daemon HTTP port |
| `DAECORE_DAEMON_URL` | str | _(unset)_ | Override daemon URL for client connections |
| `DAECORE_IDLE_TIMEOUT_SEC` | int | `1800` | Idle-timeout before auto-shutdown |
| `DAECORE_LAUNCHER_SPAWN_BUDGET_SEC` | float | `30.0` | Overall daemon auto-spawn budget before the launcher gives up |
| `DAECORE_SPAWN_TIMEOUT` | int | `60` | Daemon spawn /health probe timeout (sec); ONNX cold start can take 30-60s on first daemon spawn, so 15s was insufficient |

## memory

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_DISABLE_MIGRATION` | bool | `False` | Skip auto-migration on store open (debug) |

## observability

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_DISABLE_PROFILE_FILE` | bool | `False` | Suppress profile.log writes |
| `DAECORE_EVAL_CANDIDATES` | bool | `True` | Enable eval-candidate mining |
| `DAECORE_EVAL_CANDIDATES_PATH` | Path | _(unset)_ | Override eval_candidates.jsonl path |
| `DAECORE_EVAL_CANDIDATE_AMBIGUITY_CEILING` | float | `0.05` | Max top-2 score delta to flag as ambiguous result |
| `DAECORE_EVAL_CANDIDATE_AMBIGUITY_DELTA` | float | `0.02` | Min absolute score required between top-1 and top-2 to mark non-ambiguous |
| `DAECORE_EVAL_CANDIDATE_LOW_SCORE` | float | `0.45` | Score below which a candidate is flagged as weak-recall |
| `DAECORE_EVAL_CANDIDATE_UNDERFILLED_FLOOR` | int | `3` | Minimum chunk count below which the response is flagged underfilled |
| `DAECORE_LIVE_REINDEX_DEBUG` | bool | `False` | Verbose live-reindex tracing |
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
| `DAECORE_ROOT` _(deprecated)_ | Path | _(unset)_ | Alias for DAECORE_HOME used by some legacy scripts — deprecated since 2026-05-09 |

## search

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_ADAPTIVE_TOPK` | str | `on` | Adaptive retrieval expansion: on \| off |
| `DAECORE_ALLOW_ARBITRARY_BUNDLES` | bool | `False` | Disable bundle namespace allow-list (UNSAFE) |
| `DAECORE_ALLOW_ARBITRARY_MODELS` | bool | `False` | Allow non-fastembed, non-LoRA model IDs |
| `DAECORE_ALLOW_EMBEDDER_MISMATCH` | bool | `False` | Allow embedder mismatch vs index signature |
| `DAECORE_BUNDLE_CACHE` | Path | _(unset)_ | Override bundle download cache dir |
| `DAECORE_BUNDLE_REGISTRY_OWNER` | str | `tuan-hg` | GitHub namespace for bundle distribution |
| `DAECORE_BUNDLE_REGISTRY_REPO` | str | `daecore` | GitHub repo name for bundle distribution |
| `DAECORE_DISABLE_RERANKER` | bool | `False` | Hard-disable reranker entirely |
| `DAECORE_EAGER_LOAD` | bool | `False` | Pre-load models at startup instead of lazy |
| `DAECORE_EMBED_BATCH_SIZE` | int | `64` | Embedder batch size |
| `DAECORE_EMBED_MODEL` | str | _(unset)_ | Embedder model ID (env overrides daecore.toml when set) |
| `DAECORE_LORA_ONNX_DIR` | Path | _(unset)_ | Local LoRA embedder bundle directory (opt-in) |
| `DAECORE_LORA_RERANKER_DIR` | Path | _(unset)_ | Local LoRA reranker bundle directory (opt-in) |
| `DAECORE_PARAPHRASE_ROUTE` | bool | `True` | Enable paraphrase router (default ON) |
| `DAECORE_RERANKER` | str | _(unset)_ | Reranker model ID (env overrides daecore.toml when set) |
| `DAECORE_RERANK_CAP` | int | `20` | Max docs to rerank per query (0 = no cap); evaluated operating point |
| `DAECORE_RERANK_DECISION_CACHE_SEC` | int | `60` | GPU/CPU decision cache TTL |
| `DAECORE_RERANK_FUNCWORD_THRESHOLD` | float | `0.20` | Function-word ratio at/above which a query classifies as question-shape |
| `DAECORE_RERANK_GPU_THRESHOLD` | int | `5` | Min docs to trigger GPU rerank |
| `DAECORE_RERANK_KEYWORD_CAP` | int | `10` | Max keyword-shape rerank docs (0 = no cap); evaluated operating point |
| `DAECORE_RERANK_KEYWORD_MODE` | str | `cap` | Keyword-shape rerank gate: skip \| cap \| off |
| `DAECORE_RERANK_MODE` | str | `''` | Rerank mode: "" (unset / inherit) \| off \| cross-encoder |
| `DAECORE_RERANK_STICKY_CPU_SECONDS` | int | `300` | Sticky-CPU window after GPU failure |
| `DAECORE_RESULT_CACHE` | bool | `True` | Enable in-memory recall result cache |
| `DAECORE_SPREADING_ACTIVATION` | str | `off` | Opt-in 1-hop generated-memory spreading activation: on \| off |
| `DAECORE_USE_GPU` | str | `''` | Provider override: "" (auto) \| cuda \| dml \| directml \| cpu \| off |
| `DAECORE_WARMUP_SKIP_REBUILD` | bool | `False` | Skip rebuild during warmup (debug) |

## security

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_ENCRYPT_AT_REST` | str | `''` | Override SQLCipher encryption for the active process (loaded configs default on for fresh homes). Truthy values: 1/true/yes/on; falsey values force plaintext/legacy mode. |
| `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK` | bool | `False` | Explicitly allow machine-derived encryption key fallback for development only. |

## server

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_AUTO_REFRESH_ON_STALE` | bool | `False` | Auto-trigger refresh when index is stale on capture-context |
| `DAECORE_MCP_ALLOW_REFRESH` | bool | `False` | Allow the MCP refresh_archive tool to mutate |
| `DAECORE_MCP_RATE_LIMIT_PER_MIN` | int | `60` | Per-client per-tool MCP call cap over a rolling minute |
| `DAECORE_MCP_TOOL_TIMEOUT_SEC` | float | `25.0` | Native per-tool MCP execution timeout in seconds; 0 disables |

## setup

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME` | bool | `False` | Allow setup to render MCP host configs from an editable/source runtime |

## ui

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_BANNER` | bool | `True` | Show CLI banner on subcommand boot |
| `DAECORE_BANNER_STYLE` | str | `minimal` | Banner style: minimal \| classic \| none |

