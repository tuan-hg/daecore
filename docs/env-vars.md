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
| `DAECORE_ARTIFACT_PRUNE_DISABLED` | bool | `False` | Disable the daily artifact-hygiene prune scheduler task |
| `DAECORE_CLI` | Path | _(unset)_ | Absolute path to the venv `daecore` console script. Rendered into the MCP host env so the native-free relay (which imports no daecore and cannot resolve the venv interpreter) can cold-start the daemon via `daecore serve` without importing the package |
| `DAECORE_DAEMON_MODE` | str | `auto` | Daemon mode: auto \| off \| force |
| `DAECORE_DAEMON_PORT` | int | `7424` | Daemon HTTP port |
| `DAECORE_DAEMON_URL` | str | _(unset)_ | Override daemon URL for client connections |
| `DAECORE_IDLE_TIMEOUT_SEC` | int | `28800` | Idle seconds before daemon auto-shutdown (default 28800 = 8h, matching the CLI/hook default); 0 disables |
| `DAECORE_INSTALL_TRANSACTION_ID` | str | _(unset)_ | Exact completed full-uninstall transaction temporarily passed by an approved install to its readiness daemon child; consumed before the daemon enters its long-lived environment (process plumbing, not an operator knob) |
| `DAECORE_LAUNCHER_SPAWN_BUDGET_SEC` | float | `30.0` | Overall daemon auto-spawn budget before the launcher gives up |
| `DAECORE_REEXEC` | str | _(unset)_ | Set by the entry stub on the redirected child so it runs the CLI directly instead of redirecting again (loop breaker; process plumbing, not an operator knob) |
| `DAECORE_SEED_VENV` | Path | _(unset)_ | Set by the entry stub on the redirected child: the pipx seed venv this invocation came through, read by seed-drift detection (process plumbing, not an operator knob) |
| `DAECORE_SERVE_HANDOFF` | str | _(unset)_ | Set by an outdated installation on the serve successor it spawned from runtime/current, so a successor that still diverges refuses instead of hopping again (loop breaker; process plumbing, not an operator knob) |
| `DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH` | str | _(unset)_ | Escape hatch: let `daecore serve` bind even when this installation is not the promoted runtime (the gate otherwise hands the port to runtime/current). For deliberate testing of an old install only — a stale daemon can read/write retired artifact formats |
| `DAECORE_SPAWN_TIMEOUT` | int | `60` | Daemon spawn /health probe timeout (sec); ONNX cold start can take 30-60s on first daemon spawn, so 15s was insufficient |
| `DAECORE_UPDATE_CHECK` | bool | `True` | Allow passive stable-release checks and notices; set to 0 to disable. Explicit daecore update always checks live. |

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
| `DAECORE_NEAR_DUP_SHADOW` | str | `metadata` | Shadow capture of write-time near-duplicate gate decisions: "off"/"0" disables, "metadata" (default) records content-free evidence rows so the suppression rate accrues, "full" additionally captures the suppressed candidate wording verbatim for a labeling campaign — an explicit opt-in because the sink is plaintext outside the encrypted store. Unrecognized values read as "metadata". Capture is observation only and never changes what the gate does |
| `DAECORE_NEAR_DUP_SHADOW_MAX_BYTES` | int | `67108864` | Byte cap for near_dup_shadow.jsonl. At the cap capture saturates (new rows drop, surfaced on stderr and in the report) rather than rotating away old evidence. <= 0 removes the bound |
| `DAECORE_NEAR_DUP_SHADOW_PATH` | Path | _(unset)_ | Override near_dup_shadow.jsonl path |
| `DAECORE_PROFILE_BUILD` | bool | `False` | Emit index-build stage profile events |
| `DAECORE_PROFILE_LOG_PATH` | Path | _(unset)_ | Override profile.log path |
| `DAECORE_PROFILE_RECALL` | bool | `False` | Emit per-recall profile events |
| `DAECORE_PROFILE_WARMUP` | bool | `False` | Emit warmup profile events |
| `DAECORE_QUERY_LOG` | bool | `True` | Enable query log writes |
| `DAECORE_QUERY_LOG_PATH` | Path | _(unset)_ | Override queries.jsonl path |
| `DAECORE_REINDEX_LOG_PATH` | Path | _(unset)_ | Override reindex.jsonl path |
| `DAECORE_SALIENCE_LOG` | bool | `True` | Enable Salience fire/nudge/skip decision-audit log writes |
| `DAECORE_SALIENCE_LOG_PATH` | Path | _(unset)_ | Override salience_decisions.jsonl path |

## paths

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_HOME` | Path | _(unset)_ | Override for ~/.daecore |
| `DAECORE_MODELS_HOME` | Path | _(unset)_ | Override for the model-asset directory |
| `DAECORE_MODELS_READ_ONLY` | bool | `False` | Refuse to stage or modify model bundles |

## salience

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_ADVISORY_TOKEN_BUDGET` | int | `15000` | Per-session advisory token budget for pre-attentive Salience reminders |
| `DAECORE_NUDGE_COOLDOWN_SECONDS` | int | `0` | Frequency cap (seconds) on the generic "utilize Daecore" adoption nudge; 0 disables nudging |
| `DAECORE_SALIENCE_ENABLED` | bool | `True` | Enable the Salience efferent firing engine + /salience/evaluate route |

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
| `DAECORE_CLASSIFIER_DIR` | Path | _(unset)_ | Classifier model directory (opt-in). When unset or missing, facet stamping is deterministic-only (frontmatter/override seeds) and free-form remember() stamps observation |
| `DAECORE_DENSE_EXACT_MAX_ROWS` | int | `50000` | Largest corpus the dense lane will scan exactly when a caller asks for a pool wider than sqlite-vec's 4096 KNN cap (0 = no bound; negative or invalid values read as this default, never as no-bound). The scan is linear in corpus size (~13us/row) and one query can run up to 4 scans (2 query variants x 2 lanes), so the default bounds worst-case dense time to ~2.6s; past it the lane truncates to the cap and reports a dense_pool_truncated degradation instead of stalling every recall |
| `DAECORE_DISABLE_RERANKER` | bool | `False` | Hard-disable reranker entirely |
| `DAECORE_DML_EMBED_BATCH` | int | `0` | Max embed batch on DirectML, where the gte-modernbert seq-512 attention (batch x seq x seq) OOMs a small GPU with no recovery — a DML OOM kills the session, so this caps to AVOID the OOM, never retries it. 0 (default) = auto: derive the cap from detected VRAM (8GB-class -> 16, the measured-safe max where batch 24 already spills ~7x slower; larger GPUs scale up conservatively). >0 = pin the cap explicitly (per-machine tuning). <0 = disable the cap (advanced/non-OOM hardware). CPU/CUDA ignore it. |
| `DAECORE_EAGER_LOAD` | bool | `True` | Initialize and prime recall models during background daemon startup instead of charging first use; sessions remain warm for the daemon lifetime. Set to false to use lazy loading |
| `DAECORE_EMBED_BATCH_SIZE` | int | `64` | Embedder batch size |
| `DAECORE_INGEST_MAX_RAM_PCT` | int | `95` | System-RAM percent at/above which ingest slows down — a last-resort guard against a 100%-RAM freeze, NOT a comfort margin. Below it the build runs at full batch (GPU fully utilized); at/above it the embed batch shrinks to claw back headroom. 0 or 100+ disables (also a no-op without psutil). |
| `DAECORE_OCI_RANK_MODE` | str | `''` | Coordinate-conditioned ranking over the fused pool: "" (unset / on) \| off \| shadow \| on; shadow computes per-row feature layers for telemetry without reordering |
| `DAECORE_ORT_INTRA_OP_THREADS` | int | `0` | Intra-op thread cap for resident ONNX sessions; 0 = auto (min(4, cpu_count)) |
| `DAECORE_PARAPHRASE_ROUTE` | bool | `True` | Enable paraphrase router (default ON) |
| `DAECORE_RAM_RESERVE_MB` | int | `0` | Host RAM (MiB) held back from residency fit checks. 0 (default) = auto (2048). >0 pins the reserve explicitly. |
| `DAECORE_RECALL_FOREIGN_FLOOR` | float | `-1.0` | Dense-cosine floor a FOREIGN-workspace row must clear to be admitted under the "global" posture; local rows are floor-exempt. -1.0 (default) means "use the embedder-calibrated early-exit floor" (_dense_thresholds_for). Any value in [0,1] overrides with an explicit floor. Eval-tuned. |
| `DAECORE_RECALL_LOCAL_BOOST` | float | `0.5` | Additive rank-pseudo-score boost applied to active-workspace (local) rows under the "global" cross-workspace posture, in normalized rank space (each row scores (len-index)/len in (0,1]); 0.5 lifts a local row by half the full rank span. Conservative entry value; eval-tuned. 0 disables the boost (pure relevance). |
| `DAECORE_REFRESH_PRIORITY_WAIT_SEC` | int | `180` | How long a manual refresh waits for an automatic build to yield the generation lifecycle. The manual run holds a priority fence: the in-flight automatic build cancels at its next durable batch boundary (its candidate work is preserved) and the daemon defers new automatic index mutation until the manual run finishes. 0 = fail fast on a held lease (the pre-fence behavior). |
| `DAECORE_RERANK_CAP` | int | `0` | Cross-encoder score-depth override (eval / escape hatch), clamped to the hard 50-pair production ceiling. Positive values lower the depth; 0 (default) selects the ceiling. No value can exceed 50 |
| `DAECORE_RERANK_DECISION_CACHE_SEC` | int | `10` | Seconds a custom adaptive reranker caches its GPU/CPU route decision |
| `DAECORE_RERANK_FUNCWORD_THRESHOLD` | float | `0.2` | Function-word ratio at/above which a query classifies as question-shape; 0.20 sits between keyword extracts (~6%) and full questions (~30%) measured on internal keyword vs question query samples |
| `DAECORE_RERANK_GPU_THRESHOLD` | int | `85` | GPU utilization percentage that sends custom adaptive rerankers to CPU; 0 disables adaptive routing |
| `DAECORE_RERANK_KEYWORD_CAP` | int | `10` | Max keyword-shape rerank docs, clamped to the hard 50-pair ceiling (0 selects the ceiling); evaluated operating point |
| `DAECORE_RERANK_KEYWORD_MODE` | str | `cap` | Keyword-shape rerank gate: skip \| cap \| off; cap preserves the rerank lane keyword MRR lift while bounding fused-order disruption |
| `DAECORE_RERANK_MODE` | str | `replace` | Rerank mode: replace (default; cross-encoder reorder) \| off (disable) |
| `DAECORE_RERANK_STICKY_CPU_SECONDS` | int | `60` | Seconds a custom adaptive reranker remains on CPU after GPU saturation |
| `DAECORE_RESIDENCY` | str | `auto` | Force the build residency mode: auto (default; decide from probed memory) \| coresident \| sequential \| cpu \| offline. A forced mode is honored verbatim and may overcommit available memory. |
| `DAECORE_RESIDENCY_PROBE` | str | `auto` | Memory probe for the residency decision: auto (default; probe VRAM/RAM) \| off (kill switch — force an all-unknown snapshot, no GPU/psutil probe). |
| `DAECORE_RESULT_CACHE` | bool | `True` | Enable in-memory recall result cache |
| `DAECORE_USE_GPU` | str | `''` | Provider override: "" (auto) \| cuda \| dml \| directml \| cpu \| off |
| `DAECORE_VRAM_RESERVE_MB` | int | `0` | VRAM (MiB) held back from residency fit checks. 0 (default) = auto: max(1024, 10% of total). >0 pins the reserve explicitly and wins even below the auto floor. |
| `DAECORE_WARMUP_SKIP_REBUILD` | bool | `False` | Skip rebuild during warmup (debug) |

## security

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK` | bool | `False` | Explicitly allow machine-derived encryption key fallback for development only. |

## server

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_AUTO_REFRESH_ON_STALE` | bool | `False` | Auto-trigger refresh when a read path detects a stale index |
| `DAECORE_MCP_ALLOW_REFRESH` | bool | `False` | Allow the MCP refresh_archive tool to mutate |
| `DAECORE_MCP_RATE_LIMIT_PER_MIN` | int | `60` | Per-client per-tool MCP call cap over a rolling minute |
| `DAECORE_MCP_TOOL_TIMEOUT_SEC` | float | `30.0` | Native per-tool MCP execution timeout in seconds; 0 disables |

## setup

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_INSTALL_CONFIG_FINGERPRINT` | str | `''` | Restrict an install-spawned cold warm/refresh process to the exact approved model and source configuration (process plumbing, not an operator knob) |
| `DAECORE_REFRESH_WORKSPACE_ID` | str | `''` | Restrict an install-spawned cold refresh to its approved workspace id (process plumbing, not an operator knob) |
| `DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME` | bool | `False` | Allow setup to render MCP host configs from an editable/source runtime |

## ui

| Name | Type | Default | Description |
|---|---|---|---|
| `DAECORE_BANNER` | bool | `True` | Show CLI banner on subcommand boot |
| `DAECORE_BANNER_STYLE` | str | `minimal` | Banner style: minimal \| classic \| none |

