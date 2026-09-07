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
                + fixed, hand-built recall tools (relevance + chronology +
                  recency + inspection); NO per-source tools
                + generated-memory write/lifecycle tools
                + diagnostic health
                + read-only inventory resources
```

## Execution profiles

`daecore.inference.profile` is the one authority for where the three
release-fixed model roles execute. Each installation runs exactly one
release-registered profile — CPU, DirectML, or the CUDA hybrid — recorded in
a content-free `~/.daecore/execution-profile.json` written atomically by
install/update. Product code never infers placement from
`onnxruntime.get_available_providers()` or install order: the record is the
authority, and a missing or unreadable record serves a deterministic CPU
floor with the corruption and its repair command visible in status, health,
and Doctor.

A profile places five roles separately: corpus/document embedding, query
embedding, reranking, bulk-ingest classification, and asynchronous write
classification. Under DirectML, corpus documents (including watched-file
delta chunks) embed on DirectML while the query vector stays on CPU — an
explicit release-owned embedding-compatibility contract, recorded in the
build contract and served generation and re-verified on the query and delta
paths, so no future provider or graph pairing inherits compatibility merely
by sharing a model name. Under the CUDA hybrid, reranking (FP16) and both
classifier placements run on CUDA while corpus embedding stays on CPU: the
embedder graph has no qualified CUDA realization in this release. The write
classifier runs on CUDA only there — DirectML's worker is thread-affine, so
the DirectML and CPU profiles keep it on CPU — and no CPU rerank
realization exists: the CPU profile serves fusion order and reports it.

DirectML's native sessions run in one serialized child process owned by the
calling daemon or CLI. The child is a fault boundary, not another service: it
has no durable authority or listener, opens only published model bundles, and
exits with its parent. If ONNX Runtime terminates that process, the caller sees
a typed failure. Background embedding and bulk classification recreate one
pure-inference operation; interactive reranking instead has a fixed native
operation ceiling and immediately returns the already-computed fusion order,
so worker recovery cannot consume the MCP tool deadline. CPU and CUDA sessions
remain in-process.

Profile transitions separate staging from activation: the candidate runtime
is built side-by-side, provider-verified with a real execution check, and
its models prepared and probed before any pointer moves; one activation
transaction then owns the rest — a durable transition journal written before
the first authoritative change, a proven daemon stop, the runtime flip and
profile record (plus an index generation when required) moving with the stable
relay and installed-source provenance as one recoverable set, immediate
verification — the restarted daemon's
exact install fingerprint and profile, or the pointer-and-record
readback when no daemon restart was requested — and a commit that alone
makes the new pair durable. Any
failure or interruption before commit restores and verifies the exact
predecessor pair; a restoration that cannot complete is reported distinctly
with its journal preserved for the next attempt to resume. A transition that
changes corpus embedding execution stays pending — protected from garbage
collection — until `daecore refresh` re-embeds the served chunks through the
candidate and activates the runtime/index pair together under the same
transaction. The staged candidate has a separate pending-provenance record;
commit promotes it to the active update record, while restoration puts back
the exact prior active and pending records. The update lock remains held until
host-template and required data convergence finish. A committed update clears
the transition's predecessor marker but keeps
its immediate predecessor directory through one later successful commit so a
just-exiting process is never deleted under POSIX rename semantics. Steady-state
accelerator
failures retire the session, continue through the safe retrieval stages,
mark the response and health degraded, and retry under one bounded shared
circuit breaker; they never change profiles or rebuild automatically.

## Package layering

The dependency structure is an enforced invariant, not a convention:
`tests/core/test_architecture_layering.py` walks every module-level import
and fails on any package edge outside its `ALLOWED` table — in both
directions, so the table can neither drift behind reality nor accumulate
aspirational entries. Function-scoped (lazy) imports are exempt by design:
they are the sanctioned pattern for startup latency and optional heavy
dependencies.

```
root leaves   relay · paths · envconf · document_formats · filesystem_walk
              · json_records · evidence_identity · health_readiness
              · sqlite_identity · time_utils · term · _version · _branding
              · schema_versions · subprocesses · _atomic_file · _exclusive_lock
              (import zero daecore code; freely importable by anyone.
              `relay` is the stdlib-only owner of the relay/daemon wire
              contract; `paths` and `time_utils` import it so the published
              relay copy and the package share one definition)

control       operations               (operation registry, admission,
                                        authority contexts, recovery adapters)
              daemon · memory · setup · storage ─→ operations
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
              backup ─→ assurance, daemon, memory, operations, security, storage
                                        (canonical checkpoints include health
                                        state; restore owns the offline fence;
                                        checkpoint inspection derives keys)
              transfer ─→ memory, operations
                                       (continuity transfer between two
                                        installations; publication runs
                                        through the offline fence on the
                                        journal-bound rollback primitives and
                                        validates memory's canonical records)

domain        memory ⇄ inference       (documented pair — see exceptions)
              memory ─→ assurance, inference, operations, storage, workspace

retrieval     retrieval ─→ memory, inference, storage, config, parsers,
                           observability
              parsers  ─→ chunking     (structural atoms feed the passage
                                        geometry)
              chunking ─→ storage      (geometry identity anchors to
                                        storage.schema hash primitives)

policy        agent_use  (continuity constitution + stable policy + compiled
                           feature-owned capability guidance)
serving       server ─→ retrieval, memory, storage, workspace,
                        daemon, mcp, config, observability

operator      doctor ─→ assurance, backup
                                        (standard reads bounded evidence;
                                        Deep creates a coherent proof session;
                                        feature probes stay lazy)
              reconcile                (read-only package-data rule,
                                        fingerprint, and planning authority;
                                        execution stays with update and the
                                        owner commands each rule names)
              cli ─→ doctor, assurance, status and the subsystems it fronts
              setup                     (host wiring and template ownership)

evaluation    eval ─→ memory, retrieval

test support  testing                  (crash-injection boundaries for recovery
                                        drills; inert unless a drill arms
                                        DAECORE_CRASHPOINT; imports root leaves
                                        only, and production call sites import
                                        it lazily)
```

Placement rules:

- A generic helper becomes a **root leaf module** only if it imports zero
  daecore code; otherwise it belongs to the package that owns its domain.
- `health_readiness` is the user-content-free wire contract shared by the
  health producer and install consumer; it imports no server or setup code.
- When one domain grows multiple same-prefix modules, place them in a named
  subpackage and use responsibility names inside it (for example,
  `retrieval/build/contract.py` and `retrieval/build/state.py`, not sibling
  `build_contract.py` and `build_state.py` files). Apply this when the domain is
  introduced or materially changed; mirror the boundary in its tests, and do
  not perform unrelated mechanical moves.
- New health checks are feature-owned assurance providers. Standard Doctor
  reads each feature's latest bounded evidence; assurance reports verify the
  complete ledger and rebuild its projections in memory; Deep Doctor invokes
  explicit proof providers and adds event semantics, signed checkpoints,
  Merkle-boundary, and inclusion proof. One `AssuranceIntegrityOwner` owns all
  three proof depths and is the only component allowed to publish breach
  state. Only a trusted clean checkpoint restore may clear that state, after
  full proof confirms the restored ledger has no active breach projection. New
  CLI verbs live in their own `cli/<name>_commands.py` module.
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
stanza. A first intake refuses a repository `daecore.toml` or
`.daecoreignore`; the installation authority is the only live configuration.
A stanza without declared sources uses convention discovery.

## Universal parser

The parser is fully automatic — there is no `parser =` field for users to configure. At index time, each file is classified by shape and chunked by the appropriate internal handler. Each immutable index generation stores a content-free source report alongside the chunks. `daecore doctor` verifies its aggregate integrity, while `daecore reports sources` shows the stored discovery, admission, and parser disposition for one workspace or path.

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

The recall surface is **fixed and hand-built** — every recall tool is designed deliberately (listed below). There are **no per-source `recall_<source>` tools**: a source discovered by convention or declared in an authority workspace stanza feeds ingestion only. Its content reaches agents through the fixed tools, never a dedicated `recall_<name>` tool. Per-call K contract: `max_results=K` caps one invocation, not the agent's per-question budget; the default is 10 and the maximum is 50.

Always present:

Evidence references carry their authority in one typed full-width grammar:
`mem_` (owned memory), `imp_` (imported source-owned memory), `corp_` (corpus
evidence), plus typed event, correction, and retained-edge namespaces. Human
CLI output abbreviates the body to 128 bits; machine output and persistence
keep the full reference. A short lookup is bounded and ambiguity-refusing.
Ordinary `remember` can mint only `mem_`; native import and corpus indexing are
the only writers for their respective namespaces.

- `recall(query, focus='general', max_results=10, as_of?)` — the one relevance operation. Eligible source projections and Daecore-owned or consented imported memory are ranked together in a single pass on one shared relevance order and returned as one flat packet; neither channel is owed a slot it did not earn. `focus` is **presentation intent, not a filter**: it selects headings and cue emphasis and never changes the query sent to retrieval, the candidates, the scores, the order, the delivered identities, or the excerpts — the same query returns the same evidence under every focus. Values: `general`, `rationale`, `requirements`, `behavior`, `steps`, `failures`. Dormant owned memory is always eligible; dormancy means outside the active working set, never erased or unsearchable, and surfacing it grants no lifecycle credit. Corpus defaults to the request workspace; when no workspace resolves, the corpus lane is explicitly empty while installation-global memory may still answer. Recall is read-only and bypasses the result cache because the canonical store can change independently of the corpus index. `as_of=<ISO-8601>` is a bi-temporal read of owned-memory correction history, returning each memory at the version current at that timestamp; it does not reconstruct retired source bytes, and the packet carries an explicit coverage caveat instead. Omit for current state.
- `recall_timeline(query, since?, until?, ...)` — a topic's date-ordered evolution: corpus `corpus_date` hits merged with generated-memory's bi-temporal chain (`valid_at`), windowed and sorted by date rather than relevance.
- `recall_history()` — fixed recency browse answering "what was just worked on": the most-recently-written items across corpus + written + imported memory (**derived excluded**), newest first. Ordered by write time — the revision's `created_at` for owned memory (a delivery credit only bumps `updated_at` and must not make an old memory look recent), the import refresh stamp for mirrored memory, `corpus_date` for corpus docs. Chunks of one imported file collapse onto their newest chunk with a section count. Non-mutating. Complements `recall_timeline` (topic evolution) and `recall` (relevance) with the recency axis.
- `inspect_memory(memory_id)` — resolve one exact reference a recall returned into its retained evidence. Owned memory resolves to exact revision lineage, full classifier posteriors with their producing identities, the derived lifecycle state **with the exact qualifying event its deadline runs from**, the retained delivered-query occurrences, and the typed events on that revision; a source-projection reference resolves to the exact current occurrence plus its surrounding source context. A reference the current serving state no longer carries fails explicitly and asks for a fresh recall — similar text is never substituted. Event pagination is a continuation token this surface issued, never caller-supplied offsets.
- `remember(content)` — generated-memory write path for reusable traps, decisions, constraints, observations, and handoff state. Confidence and tags are system-derived (classifier posterior + provenance), not agent-set. Content is free-form; a classifier stamps the facet set (trap / decision / constraint / mechanism / procedure; observation residual) from the content. Stamps describe what a passage does; they never set importance or durability. Every new revision starts in automatic tier mode — effectively short and active — and lifecycle policy alone may promote it: credited top-five returns on three distinct UTC days inside one unbroken active period make it long, thirty days without a qualifying event make it dormant and clear that count, and a revived memory starts again as short. Records are attributed to the MCP producer, stamped with the workspace_id resolved from the caller's working directory (unattributed if it falls outside every registered workspace), and stored under the portable memory home. A success response reports one typed disposition and confirms that the canonical record and projection obligation committed; lock, disk, or fsync failures return an explicit unpersisted-write error instead of silently dropping the memory.
- `daecore store import RECEIVE_FILE --listen HOST[:PORT]` / `daecore store export RECEIVE_FILE` — direct continuity transfer between two installations (`daecore.transfer`). The empty destination publishes a single-use, content-free receive file and listens on the operator-named address; the source validates the file, has its operator confirm the recipient fingerprint before reading memory, and streams one coherent snapshot of its memory with its history over TLS 1.3 pinned to the request certificate. Owned references remain exact. Native `imp_` records are converted into owned `mem_` records before the manifest is hashed — identity re-derived from the exact body, lifecycle materialized from one owned creation event at first sight, and one bounded provenance field describing where the wording came from — because the new machine has no source behind them. Content-derived duplicates collapse deterministically through the existing bounded note and alternate-wording FIFOs, and the whole reference graph is re-keyed. The source proves the conversion counts from request-bound events before it sends the manifest; the destination repeats the proof before publication. The destination's own native sources stay independent and its consent ledger is never written. The destination confirms a transfer fingerprint, stages the payload encrypted, publishes under the offline fence as the internal `continuity.transfer.publication` operation with a journal-bound rollback snapshot, honors permanent erasures, rebuilds the index, verifies from a fresh process, then consumes the request and deletes its private key. Nothing is decrypted to disk on either machine; a non-empty destination is refused, not merged.
- `daecore store backup DIR` / `daecore store restore DIR` — one same-installation canonical checkpoint path. A checkpoint is immutable: backup refuses a destination that already holds one rather than replacing it, and restore states the checkpoint’s contents before asking for approval. The checkpoint contains encrypted canonical memory, assurance state, declared key envelopes, and minimal identity; it excludes corpus, derived index generations, models, logs, and scratch. Restore verifies the checkpoint before mutation, holds the offline maintenance fence across canonical replacement and a cold derived-index rebuild, and rolls both canonical and index state back together on failure. A failed automatic rollback preserves its journal-bound recovery snapshot. Retired full-index archives are never deleted automatically and have no runtime reader.
- `daecore search QUERY` — the operator route into the daemon's same fused relevance authority. It supports a 1–50 result limit, request-workspace or all-workspace corpus scope, memory/corpus type restriction, and a verbose ranking identity; it carries no local embedder, reranker, or direct-index fallback.
- `daecore search --inspect REFERENCE` — the operator mirror of `inspect_memory`; both surfaces share one exact read-only core over `mem_`, `imp_`, and `corp_` references. Neither records delivery or changes lifecycle state; the MCP assurance entrypoint appends one bounded content-free read-audit event.
- `daecore forget MEM_REF | --workspace WORKSPACE | --all` — the terminal-only final-erasure path for owned memory. Planning resolves the exact record incarnations (an exact reference includes its superseded revision history); scheduling requires the exact typed confirmation or explicit `--yes`, then writes the targets, fixed 24-hour deadline, state, and eventual bounded completion receipt into encrypted `<home>/erasure.enc`. `daecore forget undo REQUEST` removes a pending target set; status is read-only and both remain available while Daecore is disabled. At the next content activation after the deadline, execution synchronously commits permanent keyed incarnation markers and advances a monotonic generation before canonical deletion. The canonical transaction deletes only the approved incarnations, uses the reverse reference index to scrub affected records and events, removes final query links and orphaned occurrences, and queues projection deletion. Restore, import, canonical adoption, and index rebuild all enforce the same incarnation markers before publication. A deliberate later re-creation gets a new incarnation and survives; interrupted retries cannot delete it.
- `supersede_memory(target_memory_id, correction_reason, new_content?, evidence_refs?)` / `revert_correction(correction_id)` — hard-correction path for generated memory: retire a wrong record (omit `new_content`) or replace it with corrected content. Reversible at any time.
- `merge_memories(target_memory_ids, new_content, correction_reason, evidence_refs?)` — N→1 consolidation: supersede ≥2 duplicate or fragment memories in favour of one corrected record, as a single reversible correction (one `revert_correction` restores them all).
- `annotate_memory(target_memory_id, content, evidence_refs?)` — append attributed context when the original memory remains coherent. One authoritative event backs the denormalized note; no annotation changes content, lifecycle, tier, or ranking.
- `health()` — diagnostic: chunk_count, embedder, schema_version, fusion mode, per-source breakdown

Index rebuild is operator-owned through `daecore refresh`; the MCP surface cannot request one.

Every MCP tool is wrapped by the server-side runtime guard. The default
deadline is 30 seconds (`[mcp].tool_timeout_sec` or
`DAECORE_MCP_TOOL_TIMEOUT_SEC`), with `0` reserved for explicit local
debugging. Timeout and saturated-worker events are written to
`~/.daecore/mcp_events.jsonl`.

### K-contract and evidence posture

Per-call K means: each tool invocation returns up to its own `max_results`. `max_results` is **one shared budget across both channels**, not a cap each, and it is the item cap only — the packet's evidence budget is a separate internal character bound, which shortens excerpts down a deterministic ladder before it omits any higher-ranked distinct item. Every omission is recorded with its reason. Hit@K eval metrics are measured per tool call.

Recall results carry provenance and governance coordinates, not an `authority`
field or authority score. Source projections expose `origin`, `origin_subtype`,
`governance`, and `zone`; generated-memory results expose the same evidence
posture plus their lifecycle labels and one plain-language usage line (tier,
attention, creation or revision date, how often the memory was credited and
when it was last credited). The reference prefix (`mem_`, `imp_`, `corp_`)
already names the owner, so no separate canonical-versus-provisional label is
printed. The packet is **flat**: the two channels share one relevance order,
and no channel grouping obscures it — conflicts stay inspectable because both
readings appear at their earned rank rather than in separate sections. Corpus
evidence has higher default trust; generated memory can be fresher. Agents
must compare provenance, time, and direct proof instead of treating either
channel as an automatic winner.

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
or deletions that landed during a daemon replacement. Native-memory support is
a closed provider catalog (currently Claude Code and Codex), not a generic home
scan. Startup refreshes only consented roots; bare `daecore sync` and the daily
automatic pass run the complete catalog discovery. Discovery publishes new
sources as unconsented evidence and never grants permission. Claude physical
project directories are grouped by their deepest registered Daecore workspace,
so one workspace is one logical Claude consent unit. `daecore sync` is the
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
content requests, and daemon spawn paths then return a structured maintenance refusal
instead of racing the operation.

The barrier records identity and ownership, not a generic promise that any
recovery is safe. Each dangerous operation owns the evidence needed to continue
or roll back: a verified snapshot, a replayable journal, or an idempotent
continuation. After a crash, Daecore keeps the installation closed until that
evidence proves one disposition. The next admitted mutation or daemon/MCP
demand start applies that disposition automatically. Ambiguous or invalid
evidence remains closed; status, Doctor, and structured refusals name the
owning command and action. There is no generic recovery or force-clear path,
and maintenance coordination is not advertised as a command family.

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
| `daecore install (--host NAME ... \| --host detected \| --plan FILE) [--yes] [--confirm-detected]` | Bootstrap config, model preparation, host setup, workspace intake (`absorb`), refresh, and doctor; prove daemon + MCP readiness before the final state |
| `daecore setup` | Connect or repair Daecore in supported agent hosts (Claude Code, Cursor, Codex CLI, GitHub Copilot CLI); user-scoped continuity rendering plus MCP registration |
| `daecore sync [--auto \| --off]` / `daecore sync status` / `daecore sync connect SOURCE` / `daecore sync disconnect SOURCE` | Catch up registered corpus sources and consented native-memory mirrors, inspect source state, or control automatic synchronization and later consent |
| `daecore store import RECEIVE_FILE --listen HOST[:PORT]` | Wait for another installation's memory on an empty destination |
| `daecore store export RECEIVE_FILE` | Send this installation's memory to the waiting destination |
| `daecore store backup DIR` | Create an encrypted canonical-state checkpoint at an unoccupied destination |
| `daecore store restore DIR` | Restore canonical state from a checkpoint and rebuild the derived index |
| `daecore forget MEM_REF \| --workspace WORKSPACE \| --all [--yes]` | Permanently erase owned memory after exact typed confirmation and a fixed 24-hour delay |
| `daecore forget status [REQUEST]` / `daecore forget undo REQUEST` | Inspect open erasure requests, or cancel one completely while still pending |
| `daecore search QUERY [-n N] [-w WORKSPACE \| --all] [--type memory\|corpus] [-v] [--json]` | Search corpus and memory through the daemon's one fused relevance authority |
| `daecore search --inspect REFERENCE [--include-bodies] [--cursor TOKEN] [--json]` | Expand one exact typed result without rerunning relevance or mutating state |
| `daecore reports stats [-w WORKSPACE \| --all] [--json]` | Read corpus-generation truth for one or all workspaces |
| `daecore reports sources [-w WORKSPACE] [--path PATH \| --all] [--json]` | Verify stored source discovery, admission, and parser decisions |
| `daecore reports memory [--json]` | Read content-free memory, corpus projection, history, relationship, activity, and storage arithmetic |
| `daecore reports audit` | Read assurance and governance history |
| `daecore doctor` | Health checks for Python, deps, config, filesystem placement, models, the execution profile and its GPU runtime route, schema, ingestion-report integrity, index generation, host wiring, and memory-store state |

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
- **Model identities.** The embedder, reranker, and classifier are fixed by the Daecore release and checksum-bound to immutable manifests. Configuration can choose supported execution posture, never substitute model bytes.
- **MCP inputs.** `query` capped at 4000 chars, `threshold` clamped to `[0, 1]` (NaN/Inf rejected), `max_results` clamped to `[1, 100]`.
- **MCP runtime.** Tool execution has a native server-side deadline so hosts without their own timeout do not hang indefinitely. Launcher proxy sessions append open/close/failure records to `mcp_events.jsonl`; `mcp_connections.json` is best-effort active/recent state. Daemon pidfiles and `/health` include a runtime fingerprint derived from the installed package metadata; auto-mode launchers reject stale fingerprints and replace the daemon after same-version reinstalls or side-by-side runtime flips. One-shot `daecore status` reads only bounded owner snapshots and at most one bounded one-second loopback health probe; it never starts the daemon, scans retained event history, waits for another operation, or writes state.
- **Transport authentication.** Every daemon HTTP route except the public health tier and the credential challenge requires a per-request ticket derived from the current run's attach secret, which is published only in the pidfile and never crosses the socket. Before each request the client sends a nonce to `/attach/challenge`; the daemon answers with a keyed digest over that nonce and its current 30-second bucket, which proves it holds the secret without storing anything, and the client then presents `Bearer v1.<client nonce>.<answer>.<authenticator>`. The daemon recomputes the answer for its current or previous bucket and remembers each accepted authenticator until that window closes, so a captured ticket cannot be replayed, an unauthenticated flood of challenges has nothing to evict, and a listener that fails the challenge receives no content at all. One ASGI gate outside the drain gate resolves the credential to a principal and refuses before any request span, drain accounting, or demand exists; the refusal is HTTP 401 with a typed JSON-RPC error on the MCP route so a relay started before the gate forwards a readable reconnect instruction. The stdio relay sends nothing to the default endpoint without a proved secret; an unproven challenge or a typed refusal makes it re-read the pidfile once and retry once with a fresh ticket, so a respawned daemon is picked up without restarting the relay. An operator-explicit endpoint that no local pidfile describes is treated as the operator's decision and receives bare frames, which a gated daemon answers with its typed refusal. Unauthenticated `/health` serves exactly the identity fields (`pid`, `version`, `protocol_version`, `runtime_fingerprint`, `started_at`, `drain.state`); the credential unlocks the rest. The daemon repairs POSIX mode bits on its home, relay directory, and pidfile at boot and reports Windows access-control exposure through Doctor.
- **Event logs.** Known Daecore log files use `observability.semconv` for event-name registration and lightweight payload validation. Runtime writers reject unknown event names before appending. The event provider supplies bounded persisted evidence to standard Doctor and complete retained-log proof to Deep Doctor.
## Storage paths

| Path | Purpose | Override |
|---|---|---|
| `~/.daecore/index.db` | Logical global-index base; active immutable generation is selected by its pointer | `[index] path = ...` in `~/.daecore/daecore.toml` |
| `~/.daecore/models/managed/` | Complete revision-addressed model bundles used for serving | `DAECORE_MODELS_HOME` |
| `~/.daecore/models/blobs/sha256/` | Hard-linked content-addressed payload reuse across bundle revisions | `DAECORE_MODELS_HOME` |
| `~/.daecore/models/leases/` | Exact bundle references for the current runtime, a staged pending candidate, and any other installed runtimes sharing this model store | `DAECORE_MODELS_HOME` |

## What Daecore is NOT

- A hosted vector database. The current exact sqlite-vec path remains until measured scale evidence justifies and selects a replacement.
- Multilingual quality guarantees (the default embedder/reranker are English-focused).
- A cloud service (single-machine, single-file storage; no multi-tenant story).
- An LLM (optional cross-encoder rerankers are classifiers, not generative models, in the retrieval path).

See [`../LIMITATIONS.md`](../LIMITATIONS.md) for the explicit non-goals list.
