# Limitations and non-goals

Daecore is a local-first retrieval and memory workbench for coding agents. It is not a hosted knowledge platform, a multi-user service, or a general model registry.

## Security and privacy

- **Single-user local UI.** `daecore ui` is designed for `127.0.0.1` / `localhost`. Binding to any other host now requires `--allow-remote`; no authentication or CSRF layer is provided.
- **Local query persistence is intentional.** Recalls and `prepare_*` calls are logged to `~/.daecore/queries.jsonl` by default so Console can render recent activity and coverage. Disable with `DAECORE_QUERY_LOG=0` or override with `DAECORE_QUERY_LOG_PATH`.
- **No hosted telemetry.** Daecore does not phone home or send usage data to a hosted service. Local query logs, adoption ledgers, and Claude Reflex traces are workstation-local files for operator diagnostics.
- **At-rest SQLCipher encryption — implementation scope.** The compatibility spike (`scripts/sqlcipher_spike.py`) passes locally with `sqlcipher3==0.6.2`, proving the `sqlite-vec + WAL + SQLCipher` stack works. The remaining work is wiring: encrypted per-project canonical stores, keychain enforcement, page-checksum breach handling, and an authenticated `daecore export --format portable` decrypt path. Until that ships, canonical JSONL remains plaintext and operator full-disk encryption is the at-rest defense for memory content.
- **Local files are the trust boundary.** If a user points Daecore at sensitive docs, those chunks are indexed locally and can be displayed by local CLI, MCP, and Console surfaces.
- **Local periodic-feedback telemetry is default ON.** When Daecore ships its periodic-feedback feature, AI agents emit a short structured self-assessment of how Daecore is helping during a session — at most three times per session, ≤1500 tokens total. All data stays on the operator's machine; nothing is sent anywhere. The reason it ships ON: the structured list of records the agent actually used vs. ignored vs. contradicted is a much cleaner signal than Daecore guessing from the agent's prose, and recall quality improves with that signal. Disable any time with `[periodic_feedback].enabled = false` in `daecore.toml` or `DAECORE_PERIODIC_FEEDBACK=0` in the environment. Review what's been captured with `daecore inspect archon --filter periodic-feedback`.

## Retrieval and evaluation

- **Golden-set scoring is only as honest as the golden set.** `daecore eval` supports unresolved-entry handling and bootstrap confidence intervals, but biased or stale expected substrings still produce biased metrics.
- **Hybrid retrieval is not magic.** BM25 + dense + fusion + rerank helps common coding-memory queries, but a poorly structured corpus will still produce poor recall.
- **English-focused default models.** The default embedder (`BAAI/bge-base-en-v1.5`) and reranker (`jinaai/jina-reranker-v1-turbo-en`) are English-focused. Non-English corpora can be indexed, but quality is not a supported baseline until a multilingual configuration is evaluated.
- **LoRA is optional.** `daecore train` can help on a curated in-domain corpus, but it can also underperform the base model. Treat held-out eval lift as the gate, not the fact that training completed.
- **Substring resolution is brittle.** Golden-set entries use source substrings to resolve expected chunks. Large doc rewrites can invalidate entries even when the intent still exists.

## Scope filtering — coverage gap

Daecore's strict-scope mode (set via `[scope].mode = "strict"` in
`daecore.toml`) filters generated memory recall but does NOT filter
per-source canonical-corpus `recall_*` tools.

That means a multi-project deployment with strict scope:

- `recall_memory(query, scope="projectA")` correctly filters to
  `projectA`'s generated memory only.
- `recall_lessons(query)` (and every other `recall_<source>` tool)
  returns matches from EVERY indexed source regardless of current
  scope.

If you operate multi-project with sensitive cross-project isolation
requirements, deploy one Daecore instance per project until this gap
is closed. Closing it would require per-source scope metadata on every
chunk, which is tracked as future work.

## Operations

- **Two backup modes, different scopes.** `daecore export --format portable FILE` is the cross-machine generated-memory path. `daecore backup DIR` is the same-host full backup path for the SQLite index, memory JSONL, and pending App-WAL state. Do not treat `cp -r ~/.daecore/` as an equivalent backup while Daecore may be running.
- **No hosted synchronization.** Cross-machine sharing is outside the current product scope.
- **No multi-tenant guarantees.** Console, query logs, bundle cache, and local indexes assume a trusted single-user workstation.
- **No mirror workflow.** The OSS checkout is the source tree. Consumer projects should refresh their installed Daecore runtime and run consumer-side drills after implementation batches.
- **Agentic maintenance does not edit source docs.** `daecore maintain --apply-safe` may write generated reports and golden-set candidates, but canonical memory/source docs still require explicit human-approved edits.

## Bundle distribution

- **Manifest hashes authenticate bundle files, not the whole release channel.** `daecore pull` verifies every installed file against the fetched manifest. For stronger provenance, prefer immutable tags, signed manifests, and pinned corpus / golden-set digests.
- **`latest` is mutable.** Omit the tag only when you accept the registry's current latest release. Use explicit tags for reproducible installs.
