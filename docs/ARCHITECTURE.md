# Daecore — architecture


Long-term memory for MCP-aware agents: hybrid BM25 + dense retrieval over
local corpora, adaptive generated memory under a portable user-home store,
optional cross-encoder rerank, served via MCP, configured by the installation
authority at `~/.daecore/daecore.toml`.

This doc describes the durable shape of the system. For the user-facing
walkthrough see [`quickstart.md`](quickstart.md); for the full config
surface see [`configuring.md`](configuring.md); for what daecore does
NOT do see [`../LIMITATIONS.md`](../LIMITATIONS.md).

## Pipeline

```
markdown corpus (per authority workspace stanza)
       │
       ├─ universal parser — auto-dispatches Markdown variants,
       │                     JSONL records, and plain text blocks
       ▼
   retrieval.indexer.build_index()  ← bounded, checkpointed candidate build;
       │                              exact-contract resume + content-hash reuse
       ▼
   SQLCipher + sqlite-vec + FTS5 encrypted generation
       │  logical base: ~/.daecore/index.db; immutable generations selected by pointer
       │  schema owner: storage.schema.SCHEMA_VERSION
       │  (distinct from config.authority.AUTHORITY_SCHEMA_VERSION)
       ▼
   retrieval.searcher.hybrid_search()  → BM25 + dense → RRF/TM2C2 fusion
       │                                 → optional cross-encoder rerank
       ▼
   server.py  → MCPServer stdio
                + fixed, hand-built recall tools (facet + recency); NO per-source tools
                + generated-memory write/recall tools
                + generic brief / health
                + read-only inventory resources
```

## Package layering

The dependency structure is an enforced invariant, not a convention:
`tests/core/test_architecture_layering.py` walks every module-level import
and fails on any package edge outside its `ALLOWED` table — in both
directions, so the table can neither drift behind reality nor accumulate
aspirational entries. Function-scoped (lazy) imports are exempt by design:
they are the sanctioned pattern for startup latency and optional heavy
dependencies.

```
root leaves   paths · envconf · document_formats · filesystem_walk · json_records
              · sqlite_identity · time_utils · term · _version · _branding
              · subprocesses · _atomic_file · _exclusive_lock · _integrity
              (import zero daecore code; freely importable by anyone)

control       operations               (operation registry, admission,
                                        authority contexts, recovery adapters)
              daemon · memory · security · setup · storage ─→ operations
                                        (guarded writers bind admitted
                                        operation authority)
              operations ─→ inference   (resource_posture reads the memory
                                        probe + residency decision to classify
                                        a refresh's residency — see exceptions)

assurance     assurance ─→ operations  (durable health contracts, ledger,
                                        monitoring, and admitted repair)
              config · daemon · inference · memory · observability · retrieval
              · setup · storage ─→ assurance
                                        (each feature owns and publishes its
                                        bounded health provider)
              backup ─→ assurance, storage, daemon
                                        (canonical checkpoints include health
                                        state; restore owns the offline fence)

domain        memory ⇄ inference       (documented pair — see exceptions)
              memory ─→ storage, observability

retrieval     retrieval ─→ memory, inference, storage, config, parsers,
                           observability
              parsers  ─→ chunking     (structural atoms feed the passage
                                        geometry)
              chunking ─→ storage      (geometry identity anchors to
                                        storage.schema hash primitives)

policy        agent_use  (versioned agent-use policy + conversation receipts)
              salience ─→ memory, retrieval, config
              agentic  ─→ retrieval, observability

serving       server ─→ retrieval, memory, storage, agentic, workspace,
                        daemon, mcp, config, observability

operator      doctor ─→ assurance, backup, config, daemon, storage
                                        (standard reads bounded evidence;
                                        Deep creates a coherent proof session;
                                        feature probes stay lazy)
              cli ─→ doctor, assurance and the subsystems it fronts
              setup                     (host wiring and template ownership)

evaluation    eval ─→ memory, retrieval, salience

test support  testing                  (crash-injection boundaries for recovery
                                        drills; inert unless a drill arms
                                        DAECORE_CRASHPOINT; imports root leaves
                                        only, and production call sites import
                                        it lazily)
```

Placement rules:

- A generic helper becomes a **root leaf module** only if it imports zero
  daecore code; otherwise it belongs to the package that owns its domain.
- When one domain grows multiple same-prefix modules, place them in a named
  subpackage and use responsibility names inside it (for example,
  `retrieval/build/contract.py` and `retrieval/build/state.py`, not sibling
  `build_contract.py` and `build_state.py` files). Apply this when the domain is
  introduced or materially changed; mirror the boundary in its tests, and do
  not perform unrelated mechanical moves.
- New health checks are feature-owned assurance providers. Standard Doctor
  reads their persisted bounded evidence; Deep Doctor invokes explicit proof
  providers. New CLI verbs live in their own `cli/<name>_commands.py` module.
- A new module-level edge between packages is an **architecture change**:
  update the `ALLOWED` table and this section in the same commit,
  deliberately.

Documented exceptions:

- `memory ⇄ inference` is a deliberate two-package pair —
  `memory/native_import/` warms the write classifier while
  `inference/classifier.py` reads `CLASSIFIER_FACETS` from
  memory's coordinate schema. Breaking the cycle requires extracting the
  facet constants; until then both halves are pinned in the table.
- `operations → inference` is the sole downward edge out of the control layer:
  `operations/resource_posture.py` consults the inference memory probe and the
  pure residency decision to classify whether a refresh fits the live lane or
  must escalate to the offline fence. It introduces no real import cycle —
  `inference` never imports `operations`.
- `daecore.memory` never imports `daecore.eval` at module level (enforced;
  the eval helpers live at `daecore.eval.memory` and are not re-exported).

## Configuration

`~/.daecore/daecore.toml` is the only live operator configuration file. It
contains installation-wide settings and exactly one stable-ID stanza for each
registered workspace. The full schema lives in
[`configuring.md`](configuring.md); a minimum workspace example is:

```toml
schema_version = 2

[[workspace."ws-example".sources]]
name = "docs"
path = "docs"
recursive = true
glob = "*.md"
```

`daecore absorb` transactionally creates the registry entry and authority
stanza. On first intake it may import a repository `daecore.toml` and
`.daecoreignore`; those files are inert afterward. A stanza without declared
sources uses convention discovery.

## Universal parser

The parser is fully automatic — there is no `parser =` field for users to configure. At index time, each file is classified by shape and chunked by the appropriate internal handler. Each immutable index generation stores a content-free ingestion report alongside the chunks. `daecore doctor` verifies its aggregate integrity, while `daecore reports ingestion` can show the stored discovery, admission, and parser disposition for a workspace or path.

The internal detected shapes are:

| Detected shape | Recognised structure | Emits |
|---|---|---|
| `dated_entries` | `- TYPE (YYYY-MM-DD): body` bullet lists | one chunk per bullet |
| `dated_incidents` | `## YYYY-MM-DD - Title` headings + `- **Label:**` sub-bullets | one chunk per bullet; `reconstitute = true` merges siblings at retrieval |
| `titled_sections` | H1 doc-title + H2 sections + optional YAML frontmatter | one chunk per section, all carrying the doc title and frontmatter date |
| `sections` | Generic `## H2` markdown | one chunk per section + preamble |
| `jsonl_records` | `.jsonl` files | one chunk per record |
| `plaintext_blocks` | `.txt` and unrecognised formats | paragraph-split blocks |

These shape identifiers are informational — they surface in diagnostics and parser traces, not in `daecore.toml`. Custom shape handlers can be added via `@register("name")` in `daecore/parsers/`.

## MCP tool surface

The recall surface is **fixed and hand-built** — every recall tool is designed deliberately (listed below). There are **no per-source `recall_<source>` tools**: a source discovered by convention or declared in an authority workspace stanza feeds ingestion only. Its content reaches agents through the fixed facet/recency tools and `recall_memory`, never a dedicated `recall_<name>` tool. Per-call K contract: `max_results=K` caps a single tool invocation, not the agent's per-question budget; default `max_results=20` matches the eval framework's hit@K target.

Always present:

- `recall_risks(query, threshold, max_results, ...)`, `recall_decisions(...)`, `recall_constraints(...)`, `recall_mechanism(...)`, and `recall_procedure(...)` — fixed facet-aware recalls that use stamps to route the question, never as a membership filter and never as a ranking coefficient — results are ordered by query/content relevance alone. Lessons and resolved errors use `recall_risks`; decision, rule, and design sources use their matching facet tools instead of source-specific duplicates. Their generated-memory channel includes candidate memories by default; pass `include_candidates=false` for an established-only view.
- `recall_timeline(query, since?, until?, ...)` — a topic's date-ordered evolution: corpus `corpus_date` hits merged with generated-memory's bi-temporal chain (`valid_at`), windowed and sorted by date rather than relevance. Candidate memories are included by default and remain visibly labeled.
- `recall_history()` — fixed recency browse answering "what was just worked on": the most-recently-modified items across corpus + written + imported memory (**derived excluded**), newest first. Ordered by last-modified — `updated_at` for memory records, `corpus_date` for corpus docs. Candidate memories are included by default; pass `include_candidates=false` to exclude them. Non-mutating (does not activate the records it lists). Complements `recall_timeline` (topic evolution) and `recall_memory` (semantic relevance) with the recency axis.
- `recall_memory(query, max_results, include_superseded?, as_of?)` — peer recall over the generated adaptive memory channel. Same per-call K shape as the facet recall tools. Candidate memories are included, relevance-ranked, and labeled by default; pass `include_candidates=false` for an established-only result. Candidate attention and overload are durability labels, not hard filters or ranking coefficients. Generated and imported memory is installation-global under every corpus workspace selection; `workspace_id` is provenance only, and no memory workspace selector exists. Recall is read-only and bypasses the result cache because the canonical store can change independently of the corpus index. Two supersession-aware reads layer on top: `include_superseded=true` attaches a retired original's content under `correction.original` on any winner that corrected another record, and `as_of=<ISO-8601>` is a bi-temporal read returning each memory at the version current at that timestamp (walking the supersession chain backward, dropping a thread that did not yet exist) — the same `as_of` axis is accepted by the facet recalls and `recall_timeline`. Omit both for current state.
- `remember(content)` — generated-memory write path for reusable traps, decisions, constraints, observations, and handoff state. Confidence and tags are system-derived (classifier posterior + provenance), not agent-set. Content is free-form; a classifier stamps the facet set (trap / decision / constraint / mechanism / procedure; observation residual) from the content. Stamps describe what a passage does; they never set importance or durability, which stay on the conservative short derivation unless an operator pins a tier explicitly. Records are attributed to the MCP producer, stamped with the workspace_id resolved from the caller's working directory (unattributed if it falls outside every registered workspace), stored under the portable memory home, and inserted as lower-trust candidates until lifecycle gates promote them. A success response is a confirmed persistence acknowledgement; lock, disk, or fsync failures return an explicit unpersisted-write error instead of silently dropping the memory.
- `daecore store export --format portable FILE` / `daecore store import archive FILE [--force]` — cross-machine generated-memory backup path. Current encrypted homes use an inspectable tar.gz archive with the installation-global store's records, events, edges, bindings, and conversations, and export requires TTY confirmation plus fresh keychain re-authentication. Import refuses to overwrite the global memory store without `--force`, refuses to run while a live daemon holds the lifecycle lock, validates the archive manifest schema, path containment, and per-file checksums, preserves unrelated project-scoped audit stores, commits replacement as one crash-safe unit, restores the exact destination snapshot on failure or interruption, and runs a full `daecore refresh`.
- `daecore store backup DIR [--force]` / `daecore store restore DIR [--force]` — one same-installation canonical checkpoint path. The checkpoint contains encrypted canonical memory, assurance state, declared key envelopes, and minimal identity; it excludes corpus, derived index generations, models, logs, and scratch. Restore verifies the checkpoint before mutation, holds the offline maintenance fence across canonical replacement and a cold derived-index rebuild, and rolls both canonical and index state back together on failure. A failed automatic rollback preserves its journal-bound recovery snapshot. Retired full-index archives are never deleted automatically and have no runtime reader.
- `daecore reports inspect REFERENCE [--format json]` — the operator mirror of the `inspect_evidence` MCP tool; both surfaces share one read-only core. Pass any `memory_id` or `chunk_id` a recall returned. Owned memory resolves to exact revision lineage, full classifier posteriors with their producing identities, tier pin/derivation, attention state, and the events retained on that revision; corpus references resolve to the exact current occurrence plus its surrounding source context. A reference the current serving state no longer carries fails explicitly and asks for a fresh recall — similar text is never substituted. The CLI additionally appends an `inspect_invoked` audit event under the Daecore home.
- `daecore store forget --workspace WORKSPACE | --before DATE | --all` / `daecore store recover --from SNAPSHOT` — operator-only recoverable deletion path for generated memory. Forget records the selected memory ids, requires exact typed confirmation, waits 24 hours before execution, writes `forget_*` audit events under the Daecore home, journals `executing` with the recovery snapshot before deleting records and related graph edges, and resumes interrupted executions idempotently from that journal. `daecore store forget --status` lists pending/in-flight operations; `--cancel ID` aborts during the delay window before execution begins.
- `daecore verify events [--home PATH] [--format markdown|json]` (hidden from default help; `DAECORE_SHOW_DEV=1` reveals the `verify` group) — operator/CI lint for local event logs. It checks Daecore's semantic event-name registry and payload schemas for MCP, daemon, reindex, query, and audit logs without sending logs anywhere. Conversation receipts use their own bounded materialized-state owner.
- `brief(task, max_results=20, source_profile=None, format='markdown')` — composed context packet that combines corpus retrieval with eligible generated memory, including visibly labeled candidates, in one budget-aware bundle. It groups the channels for reading and prints each result's evidence-posture labels without manufacturing a cross-channel score. `max_results` is **one shared budget across both channels**, not a cap each: the cut runs on the shared relevance order, so no channel is owed a slot it did not earn. Corpus side pools all `[[sources]]` with no per-source quota. Rows for an acknowledged write the index has not projected yet keep a bounded reserved slot, so a memory just written stays visible in the very next brief. Corpus defaults to the request workspace and fails closed when no workspace resolves; memory remains installation-global. Automatic injectors may pass `source_profile="reflex_actionable"` to search learnings only, or `source_profile="reflex_planning"` to prefer decisions/rules/docs plus a small trap budget; handoffs are excluded from both profiles unless the caller requests handoff-specific recall directly.
- `supersede_memory(target_memory_id, correction_reason, new_content?, evidence_refs?)` / `revert_correction(correction_id)` — hard-correction path for generated memory: retire a wrong record (omit `new_content`) or replace it with corrected content. Reversible at any time.
- `merge_memories(target_memory_ids, new_content, correction_reason, evidence_refs?)` — N→1 consolidation: supersede ≥2 duplicate or fragment memories in favour of one corrected record, as a single reversible correction (one `revert_correction` restores them all).
- `annotate_memory(target_memory_id, annotation_class, content, evidence_refs?)` — non-mutating signal attached to a generated memory without retiring it. Use class `conflicts_with` (with the canonical chunk id in `evidence_refs`) to record a memory↔canonical-corpus disagreement when certainty is insufficient to supersede. Other classes: `stale`, `confirmed`, `rejected`, `corrected`, `grounded`, `custom`.
- `refresh_archive()` — rebuild the index in-process (cache-hot)
- `health()` — diagnostic: chunk_count, embedder, schema_version, fusion mode, per-source breakdown

Every MCP tool is wrapped by the server-side runtime guard. The default
deadline is 30 seconds (`[mcp].tool_timeout_sec` or
`DAECORE_MCP_TOOL_TIMEOUT_SEC`), with `0` reserved for explicit local
debugging. Timeout and saturated-worker events are written to
`~/.daecore/mcp_events.jsonl`.

### K-contract and evidence posture

Per-call K means: each tool invocation returns up to its own `max_results`. An agent calling three `recall_*` tools for one question receives up to 3K chunks total — the cumulative budget is the agent's responsibility. Hit@K eval metrics are measured per tool call.

Recall results carry provenance and governance coordinates, not an `authority`
field or authority score. Corpus results expose `origin`, `origin_subtype`,
`standing`, `governance`, and `zone`; generated-memory results expose the same
evidence posture plus their lifecycle labels. `brief` keeps the two channels
separate and renders corpus first so conflicts remain inspectable, but it does
not manufacture a numeric cross-channel ranking. Corpus evidence has higher
default trust; generated memory can be fresher. Agents must compare provenance,
time, standing, and direct proof instead of treating either channel as an
automatic winner.

## Storage layer

The shared retrieval index is a sequence of immutable SQLCipher/sqlite-vec
generations selected by an atomic pointer. Every generation uses the
installation-global index key; the encryption marker permanently forbids
plaintext fallback. Generated memory
is canonical in one installation-global SQLCipher `store.enc` database and is projected
into the shared index for retrieval.

Each index generation contains these coordinated tables:

| Table | Role |
|---|---|
| `chunks` | canonical chunk content + provenance (source, source_path, section_path, date, type, title) |
| `chunks_fts` | FTS5 virtual table over `chunks.content` for BM25 lookup |
| `vec_chunks` | sqlite-vec virtual table holding the dense embeddings |
| `ingestion_reports` | completed per-workspace report headers, source/configuration fingerprints, aggregate dispositions, and report hashes |
| `ingestion_report_entries` | bounded per-file walker, admission, and parser evidence without source bodies |
| `daecore_meta` | versioned metadata: schema_version, embedder_model, embedder_dim, indexed_at, config_hash |

`storage.init_schema` creates only the current empty schema. A populated
non-current layout is never modified in place. A schema-token mismatch,
missing current column, or retired column refuses both retrieval lanes.
Within the current layout, an unavailable FTS or vector component can visibly
degrade to the remaining healthy lane. `daecore refresh --all` builds a new
encrypted current-schema generation and atomically flips the serving pointer.
Ingestion-report finalization verifies that admitted source bytes match parser
input bytes, every admitted source occurrence has a parser disposition, and
the stored aggregate and report hashes match the normalized entry rows.

The cache layer in `retrieval.indexer.build_index` keys embedding and facet
reuse on the content-addressed chunk id
(`content + source_path + section_path`), so default `daecore refresh`
re-embeds only chunks whose cache identity changed. The explicit
`daecore refresh --all --cold` path retires any unserved candidate and bypasses
facet, corpus-vector, and memory-vector reuse while retaining read-only access
to the serving generation for identity and data-loss guards. This is not the
durable paid-label identity: retrieval judgments bind to `qrel_target_id` and
its source/revision/atom coordinates. The default-on automatic source watcher
applies observed corpus and consented native-memory changes and replays edits
or deletions that landed during a daemon replacement. `daecore sync` is the
complete catch-up/control surface; `refresh` remains the explicit generation
rebuild and repair surface. A plain refresh detects staged hard geometry and
automatically selects the required all-workspace cold build; explicit
`refresh --all --cold` is the clean-room repair that disables reuse even when
geometry did not require it.

`remember` commits the canonical record and a payload-free projection outbox
entry in one FULL-synchronous SQLCipher transaction. The success response is
therefore independent of projection timing: an interrupted projector retries
the durable obligation, and the read-your-writes overlay covers the short lag.
There is no plaintext application backend or write queue. If the master key is
missing or rejects an existing encrypted artifact, the daemon starts a locked
health/control plane and refuses all content-bearing tools and resources.

## Operation control and maintenance

Every mutating CLI command enters through a validated operation registry. Its
descriptor states which installation authorities it may change and whether it
can run alongside normal use. Live operations share an admission lane. An
offline operation waits for admitted work to finish, acquires the exclusive
lane, pauses daemon mutation, and publishes a durable maintenance barrier before
it changes canonical state. Conflicting CLI commands, daemon workers, MCP
content requests, and daemon spawn paths then refuse with a maintenance status
instead of racing the operation.

The barrier records identity and ownership, not a generic promise that any
recovery is safe. Each dangerous operation owns the evidence needed to continue
or roll back: a verified snapshot, a replayable journal, or an idempotent
continuation. After a crash, Daecore keeps the installation closed until that
evidence proves one disposition. Doctor and structured refusals report the
current state and supply the exact internal recovery action when one is
required. There is no force-clear path, and maintenance coordination is not
advertised as an ordinary command family.

Ordinary index refresh remains live. It builds an immutable generation beside
the served one and publishes it with an atomic pointer change, so readers keep
using the previous generation and canonical memory writes continue through the
projection outbox. The outer offline fence is reserved for operations that
replace canonical state or its serving contract — plus one automatic exception:
a whole-index rebuild whose residency decision finds that no live execution
shape fits the host's memory is admitted under the offline fence instead,
stopping the daemon for the window. The daemon's own background rebuild never
takes that fence; it records a durable skip and defers to an operator refresh.

Home relocation uses that fence with a sealed sibling staging directory.
Cross-filesystem moves copy and compare the complete path/type/content
identity; same-filesystem moves mark the source inert and rename it into staging
to avoid a second payload copy. The verified staging directory is renamed into
place and activated only after a sealed final receipt is durable. A repeat
refuses a missing source and removes only an exact owned residual or an empty
pre-marker staging shell. Recovery compares target-side content with the sealed
backup: redundant subsets are removed, while unmatched or unreadable state is
moved intact to a journal-bound preserved path before the source is restored.

## CLI surface

| Command | Purpose |
|---|---|
| `daecore install (--host NAME ... \| --host detected \| --plan FILE) [--yes] [--confirm-detected]` | Bootstrap config, model warm, host setup, workspace intake (`absorb`), refresh, and doctor; prove daemon + MCP readiness before the final state |
| `daecore runtime warm` | Stage and execute the configured embedder and reranker serving profiles |
| `daecore setup` | Wire Daecore into agent hosts (.claude/, .codex/, .cursor/, AGENTS.md) |
| `daecore sync [--auto \| --off \| --status]` | Catch up registered corpus sources and consented native-memory mirrors, or control and inspect automatic synchronization |
| `daecore refresh [--all [--cold]]` | Explicitly rebuild or repair an index generation; plain refresh automatically selects an all-workspace cold build for staged hard geometry, while explicit `--all --cold` forces clean-room recomputation |
| `daecore store export --format portable FILE` | Export a portable generated-memory archive |
| `daecore store import archive FILE [--force]` | Restore a portable generated-memory archive and refresh the index |
| `daecore store import list` | Inspect native-memory import families, consent, and source availability |
| `daecore store import detach FAMILY [--dry-run] [--yes]` | Revoke consent and remove one reviewed native-memory family |
| `daecore store backup DIR [--force]` | Create an encrypted canonical-state checkpoint |
| `daecore store restore DIR [--force]` | Restore canonical state and rebuild the derived index |
| `daecore reports inspect REFERENCE [--format json]` | Inspect the retained evidence behind one exact recall reference — owned-memory lineage, posteriors, tier/attention derivation and revision events, or a corpus occurrence with its surrounding source context |
| `daecore store forget --workspace WORKSPACE \| --before DATE \| --all` | Schedule generated-memory deletion after exact typed confirmation and a 24-hour delay |
| `daecore store forget --status [ID]` / `daecore store forget --cancel ID` | List or cancel pending forget operations |
| `daecore store recover --from SNAPSHOT` | Restore an executed pre-forget snapshot within the recovery window |
| `daecore search QUERY` | Ad-hoc retrieval against the index |
| `daecore reports [stats]` | Index health snapshot; `stats` is the default when omitted |
| `daecore reports ingestion [--workspace ID] [--path PATH \| --all] [--json]` | Verify the current generation's stored ingestion report; the default file list is bounded to attention rows and `--all` requests full evidence |
| `daecore doctor` | Health checks for Python, deps, config, filesystem placement, models, GPU runtime, schema, ingestion-report integrity, index generation, host wiring, and memory-store state |
| `daecore memory maintain --format json` | Dev-only memory maintenance report; hidden from default `--help` but callable by name |

Set `DAECORE_SHOW_DEV=1` to include hidden developer/diagnostic verbs in
top-level help and hidden eval/curation verbs in `daecore memory --help`.

## Performance and scale status

The shipped indexer is single-process and batched. It reuses unchanged
inference by content identity, while dense retrieval is an exact linear
sqlite-vec scan. Classification, embedding, query encoding, exact scan,
hybrid merge, and optional reranking are distinct costs and are measured
separately; a small-corpus timing is not extrapolated into a supported scale
claim.

There is not yet decision-grade 100k-corpus evidence. The scale gate must bank
current-corpus and deterministic synthetic-100k cold, warm, delta, and
reclassification runs. Evidence includes per-stage p50/p95, total throughput,
peak process-tree RSS, available/peak VRAM, encrypted bytes per row, and work
reused versus repeated after injected interruption. Full-path recall p95 is
measured against a 3-second target, while machine resource and restart-waste
budgets are recorded by the operator before the run. The latency target is not
an index-build-kernel release blocker: a miss opens the scheduled retrieval
redesign before the next schema-shadow stage.

`strategy.select_index_strategy()` therefore reports the only implementation
that exists instead of enforcing an unmeasured chunk threshold. Approximate
search, partitioning, parallel inference, or another successor opens only if
the measured exact path misses its registered latency target or resource budget.
Checkpoint/resume and bounded-memory generation writes have shipped; the
interrupted-build benchmark itself has not yet run, so recoverability at scale
remains an unbanked claim.

## Trust boundaries

- **Retrieved content.** Daecore performs structural admission and format validation, not semantic content-safety classification of operator-owned local files or generated memory. Retrieved text is provenance-bearing evidence: it cannot mint consent, permission, repair authority, command authority, or mutation authority. Consequential operations stay behind typed operation admission and the mutation-boundary checks, and export, network egress, host consent, encryption, and integrity remain independently enforced.
- **Source paths.** All declared source paths must resolve inside their registered workspace root. There is no containment override; anything indexed becomes recallable via MCP.
- **Model identifiers.** Embedder + reranker model names go through an allow-list (`storage.ALLOWED_EMBEDDER_MODELS` / `ALLOWED_RERANKER_MODELS`). Override with `DAECORE_ALLOW_ARBITRARY_MODELS=1` if you trust the source.
- **MCP inputs.** `query` capped at 4000 chars, `threshold` clamped to `[0, 1]` (NaN/Inf rejected), `max_results` clamped to `[1, 100]`.
- **MCP runtime.** Tool execution has a native server-side deadline so hosts without their own timeout do not hang indefinitely. Launcher proxy sessions append open/close/failure records to `mcp_events.jsonl`; `mcp_connections.json` is best-effort active/recent state. Daemon pidfiles and `/health` include a runtime fingerprint derived from the installed package metadata; auto-mode launchers reject stale fingerprints and replace the daemon after same-version reinstalls or side-by-side runtime flips. `daecore status --live` consumes `/health`, connection state, and recent event summaries for the operator view.
- **Event logs.** Known Daecore log files use `observability.semconv` for event-name registration and lightweight payload validation. Runtime writers drop unknown event names before appending; `daecore verify events` (hidden from default help) scans existing local logs and exits non-zero on unknown names, malformed JSON, or missing required schema fields.
## Storage paths

| Path | Purpose | Override |
|---|---|---|
| `~/.daecore/index.db` | Logical global-index base; active immutable generation is selected by its pointer | `[index] path = ...` in `~/.daecore/daecore.toml` |
| `~/.cache/huggingface/hub/` | Default HF model cache | `HF_HOME` / `HUGGINGFACE_HUB_CACHE` env |

## What Daecore is NOT

- A hosted vector database. The current exact sqlite-vec path remains until measured scale evidence justifies and selects a replacement.
- Multilingual quality guarantees (the default embedder/reranker are English-focused).
- A cloud service (single-machine, single-file storage; no multi-tenant story).
- An LLM (optional cross-encoder rerankers are classifiers, not generative models, in the retrieval path).

See [`../LIMITATIONS.md`](../LIMITATIONS.md) for the explicit non-goals list.
