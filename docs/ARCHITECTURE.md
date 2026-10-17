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
   retrieval.build.global_build.build_global_index()  ← bounded, checkpointed candidate build;
       │                                                exact-contract resume + content-hash reuse
       ▼
   SQLCipher generation metadata + shared encrypted text, vectors and keyword pages
       │  logical base: ~/.daecore/index.db; immutable generations selected by pointer
       │  schema owner: storage.index.schema.SCHEMA_VERSION
       │  (distinct from config.authority.AUTHORITY_SCHEMA_VERSION)
       ▼
   retrieval.searcher.hybrid_search()  → BM25 + dense → RRF fusion → optional rerank → selected prefix
       ▼
   server.application → MCPServer HTTP and stdio
                + fixed, hand-built recall tools (relevance + chronology +
                  recency + inspection); NO per-source tools
                + generated-memory write/lifecycle tools
                + diagnostic health
                + read-only inventory resources
```

`server.lifecycle.ServingContext` owns each daemon's models, index readers,
memory store, watchers, and background work. Shutdown stops new work and waits
for accepted work before closing its resources. A missed deadline keeps those
resources available for a later close attempt. First-run search reports that
the index is building until a valid generation is ready; health stays available.

## Execution profiles

`daecore.inference.profile` is the one authority for where the three
release-fixed model roles execute. Each installation runs exactly one
release-registered profile — CPU, Vulkan, or CUDA — recorded in
a content-free `~/.daecore/execution-profile.json` written atomically by
install/update. Product code never infers placement from
`onnxruntime.get_available_providers()` or install order: the record is the
authority, and a missing or unreadable record serves a deterministic CPU
floor with the corruption and its repair command visible in status, health,
and Doctor.

A profile places five roles separately: corpus embedding, query embedding,
reranking, bulk classification, and asynchronous write classification. CUDA
serves all five roles on the GPU, with CPU limited to qualified shape/control
work and the classifier's explicit fault fallback. Vulkan accelerates bulk
Gemma embedding, classification, and Ettin reranking; query embedding and write
classification use CPU. Ettin shares one weight file between its fast CUDA
FP16 graph and its Vulkan FP32 graph. The CPU profile preserves fusion order
and exposes that state in the result packet.

The managed embedding, classifier and reranking adapters consume one live
memory budget for VRAM and host RAM (`inference.memory_budget`). Capacity is
total minus the larger of current external use and its sampled 60-second peak,
minus any explicit operator reserve. All live Daecore allocations remain
charged. Model residency comes from executor measurements or, before a measured
load, the artifact bytes including external tensors. Geometry retains its
per-token workspace coefficients and row ceilings, adding no separate reserve
or fixed resident allowance. Build planning uses the same evidence and preserves
stage release. Unknown evidence keeps placement and attempts one row; it does
not prove that offline maintenance or CPU placement is needed.

One user-wide scheduler admits CPU and accelerator work at each native batch
boundary. Callers register before dispatch; the executing process holds the OS
lease until native work ends. A caller's timeout or a parent's death cannot
release a worker's lease. The user control namespace contains three fixed files:
two held locks and a bounded queue mapping. A fourth fixed file holds memory
observations in checksummed publication slots and the last 128 admission receipts.
That bounded receipt ring also covers background and detached calls; active
requests additionally carry their admission sequence numbers in profiles. Executor footprints carry the
adapter, provider, artifact identity, PID and process start time. Access prunes
dead owners; writes expire peak history in place. A bounded monotone peak queue
reports unknown if it cannot retain the exact window. Aggregate-only probes
supply conservative capacity without inventing per-process attribution. CPU
accounting uses private resident memory to avoid crediting shared pages twice.
Finalizers defer release to the next native lease without acquiring locks or
waking an idle process; explicit stage release remains synchronous.
Dead tickets are pruned by process
identity and start time on access, without any idle sampling or wakeups.
Interactive requests share a two-second allowance across inference locks, device
queueing and capacity rechecks, inside their overall deadline. Queues preserve
arrival order within each class; at most four interactive operations precede
waiting background work. A running batch completes before another begins.
Waiting for an in-progress model build uses the remaining tool deadline and
does not spend the GPU availability allowance.
Reranker warmup owns a separate transition lock, leaving state updates and
completion of concurrent calls free of native waits. Resident classifier
batch contention spends the GPU allowance; cold construction does not.
CUDA returns unused arena regions on the final real batch of a model call,
or on every batch admitted under pressure or unknown capacity. Streaming
embedding keeps its existing bounded windows and releases at each window's
end without reading ahead. Cancellation before the final batch triggers no
extra run, and there is no idle cleanup. Retained allocations remain charged
against the live budget; they do not create assumed reuse credit. Timings used to detect paging
exclude queue wait and belong to the calling thread. Request profiles record
each batch's scheduler wait separately, along with admission inputs, attribution
quality, unknown-capacity and pressure flags. Input order is restored after grouping, and a failed window cannot
publish duplicated partial results.

CUDA and Vulkan sessions use one shared child-process mechanism. Each process
owns one worker for its selected GPU provider; CPU sessions stay local. The
worker has no durable authority or public listener and exits with its parent.
Immediately before model allocation and each native batch, it checks current
device/process capacity against the registered memory geometry. Missing or
incomplete readings permit one conservative row; they do not imply exhaustion.
Native-only probes avoid a slow subprocess or stale admission reading.
CUDA also checks native driver memory when it can identify the same adapter;
on a single NVIDIA adapter, Vulkan combines that physical reading with its
process budget. This catches graphics allocations omitted by CUDA's Windows
reading without guessing device identity on a multi-GPU host.
Missing readings preserve learned geometry; a conservative retry
applies only to the affected request and is not counted as an allocation failure.
Measured preflight pressure likewise bounds that request's remaining batches;
only actual allocation failure or observed paging lowers learned ceilings.

The caller stops waiting before its tool deadline, reserving half a second for
response composition. Started work keeps its admission until completion under
an independent 30-second hard limit covering IPC send and response. A short
caller deadline or best-effort probe expiry never kills the shared worker.
Unstarted expired work is discarded; session creation that outlives its caller
releases its unclaimed allocation. A watchdog retires a genuinely overdue worker
and invalidates every session handle from that generation. Role owners retain their bounded recovery policies
and configured providers; there is no full CPU reranker fallback. Session
release survives an expired request and precedes replacement allocation.
Background release keeps its queue position until admission and then has a
bounded execution time; replacement callers retain their own wait limits.
Logical close atomically takes the release identity without waiting for native
work or inheriting a caller deadline. Construction cannot publish after close.
Native release is queued behind started work. Dispatcher failures answer
pending callers and permit reconstruction;
shutdown terminates native ownership before a bounded dispatcher join.
Capacity refusals, allocation failures, queue exhaustion, native timeouts and
provider failures have distinct codes. Safe retrieval results include the
cause; a request without a safe path returns a typed error. Temporary pressure
uses a short cooldown without latching a model suspect.
Pressure remains visible in degraded retrieval counts without being added to
the provider-fault window. A later successful warmup or rerank restores status.
Request-deadline and availability-check expiry are also distinct from native
provider faults. Uncontended admission spends no wait allowance. Exhausting the
optional measurement allowance selects conservative planning instead of claiming
that the device is full.

The serving context owns separate query and watched-file embedding plans over
one native encoder when artifact, realization, provider options, device,
preprocessing and session geometry match. Memory projection and similarity
probes use the query view. Learned watcher batch limits cannot change query
grouping. The shared encoder owns one footprint and one retirement generation;
every view and the query-vector cache observe its replacement. Closing a view
releases the native session only after the last borrower closes. Build and
admission embedders retain independent stage lifetimes. Shared worker proxies
register batches with the scheduler before acquiring their instance lock.

The serving context also owns a bounded, volatile handoff from the optional
similar-memory probe to canonical memory projection. It retains an immutable
vector under exact content bytes and the native execution identity, including
the session generation. A writer registers the hint before canonical commit
can expose the outbox work; failure removes that writer's hints. Projection
consumes a hint once and rechecks the canonical incarnation, current state,
consent and exact content. Existing outbox and generation-publication authority
still govern the write. Missing, expired or incompatible hints use ordinary
inference. Entries expire during work, with no timer or persistent cache.

Profile transitions separate staging from activation: the candidate runtime
is built side-by-side, provider-verified with a real execution check, and
its models prepared and probed before any pointer moves; the candidate's
update transaction then owns the rest — a durable transition journal written before
the first authoritative change, a proven daemon stop, the runtime flip and
profile record (plus an index generation when required) moving with the stable
relay and installed-source provenance as one recoverable set, a readback of
the selected runtime, profile record, provenance and stored data, and a
commit that alone makes the new pair durable. A failure before commit
restores and verifies the exact predecessor pair. Recovery follows the
recorded decision, recording rollback when preparation or forward recovery
cannot complete; a restoration that cannot complete is reported distinctly
with its journal preserved for the next attempt to resume. Nothing after
commit restores the predecessor: once Daecore reopens, a restarted daemon's
exact install fingerprint and profile are verified, and a daemon that fails
to start or verify leaves the update committed but incomplete until a
retried update restores service. A transition that
changes corpus embedding execution rebuilds the index through the candidate
inside the same transaction, before the runtime pointer moves. The
candidate's provenance rides the update request; commit writes it as the
active update record, while restoration puts back the exact prior active and
pending records. The update lock remains held until
host-template and required data convergence finish. A committed update clears
the transition's predecessor marker but keeps
its immediate predecessor directory through one later successful commit so a
just-exiting process is never deleted under POSIX rename semantics. Steady-state
accelerator
failures retire the session, continue through the safe retrieval stages,
mark the response and health degraded, and retry under one bounded shared
circuit breaker; they never change profiles or rebuild automatically.

In code, inference has seven layers, each importing only from its own layer or
the ones below it.
Hardware facts come first: provider names, the pinned ONNX Runtime and WebGPU
plugin releases, GPU, VRAM and memory probes, and runtime identity, beside
device memory, the execution vocabulary and Vulkan device setup. Next is
`inference.profile`, one deep module whose interface in its `__init__` answers
placement, compatibility, the operating record, repair, the shared circuit
breaker and the classifier's provider incidents, beside batch geometry and
token budgets. The accelerator's runtime install plans and provider selection
follow, at paths the update contract freezes. Then comes `inference.model`, the
managed-model substrate: `assets` owns manifests, resumable staging and atomic
publication, `blob_store` reuses identical payloads without copies, `cache`
owns runtime leases, accounting and rollback-safe collection, and `registry`
registers and stages the release-pinned embedder; the build-time placement
decision sits beside it. Above them run the sessions of the shared accelerator
worker, then the three model roles in `inference.roles`, which own their
inference sessions and consume the substrate's bytes (`roles.lora_reranker` is
the historical module name of the managed ONNX cross-encoder). Last come the
flows that probe the roles: model preparation behind setup and update; the
read-only per-role model status every reporting surface consumes;
preparation progress; and the assurance plug-ins. Doctor names
`daecore update --models` without running it, and the daemon recovers the
embedder and reranker on first use through the staging layer directly. Code
outside inference, tests and eval included, imports only the modules inference
publishes, and the execution profile only through its interface. The named
list in `tests/architecture/test_public_modules.py` gives the implementation
tests that may reach an inference internal to fake hardware or failures no
test machine produces, each with that condition, and it only shrinks.

## Package layering

Evidence filter compilation, origin matching and canonical metadata predicates share
`memory/filtering.py` across exact reads and deliberate erasure. Serving adapters add
eligibility and index-dependent links; erasure retains its identity-level population.
The shared literal text matcher lives beside the native tokenizer in
`storage/index/text_match.py`. Neither erasure selection nor the filter owner imports
the retrieval orchestration layer. Workspace preview admission and ordered recovery
live above the configuration and reattachment journals in `workspace/recovery.py`;
their writers do not import that coordinator. The CLI delegates intake resolution and captured-source
lifetime to `workspace/intake.py` and owns approval and rendering.

Command modules own argument interpretation, approval, progress and result
rendering. Reusable work has one feature owner: `daemon.serve` and
`daemon.services` own process startup and background loops; `daemon.disable`
owns identity-safe shutdown; `daemon.relocation` and `daemon.refresh` own their
maintenance transactions. `home_activation` owns persistent home settings.
`setup.uninstall_execution` holds uninstall exclusion through destructive work
and final verification. `workspace.intake` validates captured intake plans, and
`sync.catchup` decides independent source lanes while the command supplies refresh
presentation. `package_build` owns source-wheel provenance for update and evaluation;
`artifact_cleanup` composes the existing manual and scheduled cleanup owners.

These boundaries deliberately move composition dependencies out of CLI. Serving
imports configuration, key custody and filesystem safety; relocation imports
home activation and storage safety; intake imports the workspace owner. Package
builds use atomic publication. Serving enters the HTTP runtime at call time,
scheduled services enter checkpoint/assurance cleanup, and workspace intake enters
retrieval after registration. The exact reverse imports and deferred package loops
are recorded in the architecture guards with their owners and removal conditions.
No module-level cycle crosses a package, and CLI callback-loop exceptions are gone.

Disposable operation files share `work` ownership and reader leases. The storage
janitor selects exact backup/index families and released work; it does not
walk the home looking for temporary suffixes. Atomic file writes use the same
work owner, with separate coordination from operation collection. File replacement
and directory sync also live there, so publication never calls back into its adapters.
Checkpoint creation and verification keep temporary copies in owned work groups;
readers exclude pruning through planning, approval, and restore. Manifest-only
inspection creates no work, and verification reports incomplete scratch removal.
Canonical restore and transfer keep rollback copies until verified completion.
Reopening saves its verified maintenance manifest before clearing the startup
barrier; cleanup uses that record and retries independently. The checkpoint
engine owns canonical restoration; there is no separate raw-memory restore path.
Transfer request state retains encrypted resumable data under a reader lease.
TLS files and source snapshots have separate short lifetimes. The same cleanup
owner serves command and scheduled collection, preserving complete or published
requests and refusing linked or conflicting storage locations.
Runtime retirement records directory and pointer identities before moving files;
later collection rechecks selection and retries the same pending work. Update
cleanup holds the parent and worker locks before retiring successful receipts.
Five newer verified successes are required, and a small completion-order record
avoids scanning history on every update. Uncertain cleanup preserves evidence
and does not revoke a verified update's result.

The dependency structure is an enforced invariant, not a convention:
`tests/architecture/test_layering.py` walks every module-level import,
relative spellings resolved, including imports executed by class bodies and
exception-group handlers, and fails on any package edge outside its
`ALLOWED` table — in both directions, so the table can neither drift behind
reality nor accumulate aspirational entries. The table is acyclic, and the
same test keeps it so: no package reaches itself through module-level
imports. Function-scoped (lazy) imports
stay outside the table: they are the sanctioned pattern for startup latency
and optional heavy dependencies, but a lazy edge that closes a path of
module-level imports creates a hidden cycle, and
`tests/architecture/test_import_edges.py` ratchets those against a recorded
baseline that only shrinks. Non-leaf root modules use the same identity in
both directions, so those cycles are counted too.
`tests/architecture/test_import_loops.py` also covers loops through lazy
imports. Each existing loop group and deferred package pair is explicitly
listed in `tests/architecture/approved_boundaries.json`, with its owner,
reason, and removal condition. Joining two approved groups fails even when
no new module enters a loop. Unlisted groups fail, obsolete exceptions must
be removed, and module-level loops may never cross packages. These rules
have no automatic baseline writer.

Private names may cross package boundaries only through the exact approved
caller list in that same file. Compatibility checks reject module-level
`__getattr__` forwarding, writes of aliases into `sys.modules`, and undeclared
forwarding-only modules. Existing public package interfaces have named owners
and removal conditions; the published interfaces of deep modules remain valid.

```
root leaves   relay_support · paths · envconf · classifier_facets · cpu_capacity · document_formats · filesystem_walk
              · documents · file_hash · file_read · input_budget · source_capture · private_files · tree_copy
              · json_records · evidence_identity · chunk_identity · health_readiness
              · model_ids · source_identity · sqlite_identity · time_utils · term · _version
              · schema_versions · _durable_file
              · _exclusive_lock · daemon_lock · held_lock · lifecycle_gate · path_lock · ignore_policy
              · exit_codes · read_posture · live_output
              (import nothing but other leaves, at module load or at call time.
              `relay_support` holds the stdlib-only modules the standalone
              relay `daecore/relay.py` is generated from
              (`scripts/relay_bundle.py`): its protocol owns the relay/daemon
              wire contract; `environment` strips internal handoffs from child
              environments and is also generated into the seed entry.
              `paths` and `time_utils` import the protocol so the
              published relay copy and the package share one definition.
              `read_posture` carries only call-local frozen content time and
              effect suppression; it grants no mutation authority.
              `documents` owns what an indexed document's normalized text, outline,
              GitHub anchors, fingerprints and written links are, and where
              a written link lands, so indexing and reads apply one
              definition. `file_hash` owns the one streamed file hash that
              producers and verifiers share. `source_identity` owns
              the local import-source ID grammar shared by discovery,
              consent, memory and document reads.
              `chunk_identity` owns the chunk and passage identity hashes over
              `evidence_identity`'s grammar. `ignore_policy` owns the gitignore-style
              pattern grammar that configuration, admission, builds and the
              watcher share. `exit_codes` is the one exit-code vocabulary that
              commands and the install flow they compose return; the shared
              verb parser in `term` imports it. `term` registers in
              `live_output` how a direct terminal writer suspends its live
              rows, so model downloads never import `term`. The cross-process locks every
              package shares sit at the root: the exclusive and daemon locks,
              the held-handle lock, the lifecycle gate and the path lock)

root helpers  _atomic_file · subprocesses · corpus_pause
              (crash-safe writes, child-process options and failure logs,
              and durable corpus pauses. They reach managed work through
              atomic publication, so they are not leaves. Module-level callers:)
              cli · config · daemon · inference · setup · storage
              · sync ─→ _atomic_file
              daemon · inference · retrieval · workspace · package_install
              ─→ subprocesses
              corpus_pause ─→ _atomic_file
              (shared durable corpus pauses; serving, publication and
              assurance read the same state independently)
              approval ─→ term, exit_codes
              (one approval question over a resolved plan; commands and the
              install flow import it at call time)

file lifetime work                    (shared disposable files and publication)
              backup · daemon · inference · setup · storage ─→ work

control       operations               (operation registry, admission,
                                        authority contexts, recovery contracts
                                        and adapter routing)
              daemon · memory · setup · storage ─→ operations
                                        (guarded writers bind admitted
                                        operation authority)

work          work                     (allocation, shared readers, writer
                                        ownership, retention, bounded removal;
                                        uses file publication and lock helpers)
              backup · storage · transfer · setup ─→ work
                                        (each producer decides when its final
                                        dependency has ended)
              CLI and service entry points supply recovery collectors and the
              canonical-store lease to the storage janitor. The janitor runs
              these independent owners without importing their packages.

assurance     assurance ─→ operations  (durable health contracts, ledger,
                                        monitoring, and admitted repair)
              config · daemon · inference · memory · observability · retrieval
              · setup · storage ─→ assurance
                                        (each feature owns and publishes its
                                        bounded health provider)
              assurance_runtime ─→ assurance, operations
                                        (the built-in assembly loads each
                                        feature's declarations, providers and
                                        repairs by name and opens the
                                        encrypted authority; Doctor and the
                                        CLI run it, so the framework imports
                                        no feature, key provider or store)
              backup ─→ assurance, daemon, memory, operations, security, storage, work
                                        (canonical checkpoints include health
                                        state; restore owns the offline fence;
                                        checkpoint inspection derives keys)
              transfer ─→ daemon, memory, operations, work
                                       (continuity transfer between two
                                        installations; publication runs
                                        through the offline fence on the
                                        journal-bound rollback primitives and
                                        validates memory's canonical records;
                                        cleanup shares the producer's locks)

domain        memory ─→ assurance, inference, operations, storage, workspace
                        (inside memory each layer imports only the ones
                        below it: records/, the record and event types with
                        their lifecycle, coordinates and validation; consent,
                        native_providers and policy; canonical/, the SQL
                        store with its locks, errors and durable ledgers;
                        the operations on memory; native_import/, one deep
                        module behind a single interface. Code outside
                        memory, tests included, imports only the modules it
                        publishes; records and consent import only what
                        their recorded contract allows)

retrieval     retrieval ─→ memory, inference, storage, config, parsers,
                           observability, operations (resource posture
                           rewrites an over-budget refresh to the offline
                           operation type)
              parsers  ─→ chunking     (structural atoms feed the passage
                                        geometry)
              memory   ─→ chunking     (native passages share the pure
                                        header-boundary validator)
              admission ─→ config, inference
                                       (configured discovery rules and the
                                        deterministic model realization fingerprint)

policy        agent_use  (continuity constitution + stable policy + compiled
                           feature-owned capability guidance)
serving       server ─→ enablement, operations (the explicit frozen-read facade
              rechecks the operator kill switch and consumes its negotiated capability)
              server ─→ retrieval, memory, storage, workspace,
                        daemon, mcp, config, observability
              server ─→ inference       (the query-embedder warmup selects the
                                        query path's execution providers)
              daemon ─→ memory, retrieval, observability, workspace
                                        (the classifier transition, the
                                        retrieval client, health evidence,
                                        and offline refresh recovery over
                                        the registered workspaces)

operator      doctor ─→ assurance, assurance_runtime, backup
                                        (full checks share a coherent proof session;
                                        feature probes stay lazy)
              status ─→ sync, observability (installation and source read models;
                                        storage observations are dated and
                                        watching never owns the observed work)
              reconcile                (read-only package-data rule,
                                        fingerprint, and planning authority;
                                        execution stays with update and the
                                        owner commands each rule names)
              cli ─→ doctor, status, retrieval,
                     package_install and the subsystems it fronts
                                        (the update verb resolves runtime
                                        executables through the installer's
                                        pip helper)
              setup                     (host wiring and template ownership;
                                        install runs the model, refresh and
                                        Doctor steps the CLI hands it, so
                                        setup never imports the CLI)
              setup ─→ security         (uninstall verifies key custody before
                                        removing canonical state and keys)
              setup ─→ storage          (the install preflight uses storage's
                                        filesystem virtualization probe)
              setup ─→ config           (setup parses its plane through the
                                        configuration interface)
              setup ─→ observability    (host-integration health reads the
                                        write audit's model evidence)

test support  testing                  (crash-injection boundaries for recovery
                                        drills; an explicit test lease admits
                                        DAECORE_CRASHPOINT; imports root leaves
                                        only, and production call sites import
                                        it lazily)
```

The frozen serving view has an authenticated capture/release handshake in
`server/update_window.py`. It accepts only the original fenced update, with a
verified lifecycle owner, exclusive operation admission, and drained requests
and background mutation. Cached configuration and actual pinned reader paths
must match the coordinator's sources, without repeating a database scan. The
existing daemon owns the retained readers; losing
the owner or reaching a forget deadline revokes them. A release acknowledgement
waits for their actual closure, including late work. Recovery can close that
same pin without reopening normal admission. Normal updates do not select this
handshake yet; routing and the update coordinator own the remaining integration.

Placement rules:

- A generic helper becomes a **root leaf module** only if it imports nothing
  but other leaves. A shared helper that needs a package at call time is a
  **root helper**, listed with the packages that import it; anything else
  belongs to the package that owns its domain.
- `health_readiness` is the user-content-free wire contract shared by the
  health producer and install consumer; it imports no server or setup code.
- When one domain grows multiple same-prefix modules, place them in a named
  subpackage and use responsibility names inside it (for example,
  `retrieval/build/contract.py` and `retrieval/build/state.py`, not sibling
  `build_contract.py` and `build_state.py` files). Apply this when the domain is
  introduced or materially changed; mirror the boundary in its tests, and do
  not perform unrelated mechanical moves.
- New health checks are feature-owned assurance providers. Bounded health
  observations use each feature's latest evidence; assurance reports verify
  the complete ledger and rebuild its projections in memory. The unified
  Doctor runs the full campaign, including explicit proof providers, event
  semantics, signed checkpoints, Merkle-boundary and inclusion proof. One
  `AssuranceIntegrityOwner` owns these internal proof depths and is the only
  component allowed to publish breach
  state. Only a trusted clean checkpoint restore may clear that state, after
  full proof confirms the restored ledger has no active breach projection. New
  CLI adapters live in `cli/commands/`, with concise names such as `update.py`
  and small packages for related handlers. Entry, dispatch and parser ownership
  are separate; no command package forwards mutable callbacks for tests.
- A new module-level edge between packages is an **architecture change**:
  update the `ALLOWED` table and this section in the same commit,
  deliberately.

Documented exceptions:

- Evaluation lives under the repository's `eval/` tree. It may import production
  owners; production never imports evaluation, which is excluded from distributions.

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

`daecore add` transactionally creates the registry entry and authority
stanza. A first intake refuses a repository `daecore.toml` or
`.daecoreignore`; the installation authority is the only live configuration.
A stanza without declared sources uses convention discovery.

In code, `daecore.config` is one deep module. Its interface lives in
`daecore/config/__init__.py`, and code outside the package, tests included,
imports only from there. The package's `assurance` and `assurance_provider`
modules are plug-ins that only the assurance package loads by name.
`tests/architecture/test_public_modules.py` enforces both rules.

## Universal parser

The parser is fully automatic — there is no `parser =` field for users to configure. At index time, each file is classified by shape and chunked by the appropriate internal handler. Each immutable index generation stores a content-free source report alongside the chunks. `daecore doctor` verifies its aggregate integrity, while `daecore sources` shows the stored discovery, admission, and parser disposition for one workspace or path.

The internal detected shapes are:

| Detected shape | Recognised structure | Emits |
|---|---|---|
| `dated_entries` | `- TYPE (YYYY-MM-DD): body` bullet lists | one chunk per bullet |
| `dated_incidents` | `## YYYY-MM-DD - Title` headings + `- **Label:**` sub-bullets | one passage per bullet; recall preserves each selected passage |
| `titled_sections` | H1 doc-title + H2 sections + optional YAML frontmatter | one chunk per section, all carrying the doc title and frontmatter date |
| `sections` | Generic `## H2` markdown | one chunk per section + preamble |
| `jsonl_records` | Declared `.jsonl` or `.ndjson` sources | one chunk per record |
| `plaintext_blocks` | `.txt` and unrecognised formats | paragraph-split blocks |

These shape identifiers are informational — they surface in diagnostics and parser traces, not in `daecore.toml`. Custom shape handlers can be added via `@register("name")` in `daecore/parsers/`.

## MCP tool surface

The `daecore` and `daecore-mcp` commands select the current managed runtime
through the same small standard-library entry point before importing the product.
Configured MCP hosts use the stable relay published under the installation home.

The recall surface is **fixed and hand-built** — every recall tool is designed deliberately (listed below). There are **no per-source `recall_<source>` tools**: a source discovered by convention or declared in an authority workspace stanza feeds ingestion only. Its content reaches agents through the fixed tools, never a dedicated `recall_<name>` tool.

Each tool's description states its purpose, neighbors, response and recovery
within 2,048 characters, the default cut Claude Code applies to MCP tool
descriptions and server instructions; what each argument means and accepts
lives in its input schema, which stays below the 5,000 bytes past which Codex
strips schema descriptions. Tests pin both bounds; installed host versions
and model settings still need separate qualification.

Always present:

Evidence references carry their authority in one typed full-width grammar:
`mem_` (owned memory), `imp_` (imported source-owned memory), `corp_` (corpus
evidence), `doc_` (an indexed file or heading), plus typed event, correction,
and retained-edge namespaces. Human CLI output abbreviates the body to 128
bits. MCP navigation IDs show 16 hexadecimal characters after the namespace,
lengthened where two references in one response would read alike. Evidence,
paths, headings, retained metadata, revision tokens and cursors stay exact.
Storage and saved retry outcomes keep full IDs; delivered retries use the
same short forms as other responses. Every
reference input accepts a shown form or any unique prefix of at least 8
characters, resolved among what the caller may see, so hidden records neither
match nor make a prefix ambiguous. A short lookup is bounded and
ambiguity-refusing: several matches refuse with the longer references.
Ordinary `remember` can mint only `mem_`; native import and corpus indexing are
the only writers for their respective namespaces.

- `recall(query, focus='general', workspaces='current', result_type=None, as_of=None)` ranks eligible source passages and global memory together; `result_type` `memory` or `corpus` chooses which kind to search before ranking. Dense and lexical retrieval select up to 50 distinct texts for one reranker pass; the selector returns an unchanged prefix of at most 20 results. It returns at least three when available, marking below-threshold additions best available. Without a matching qualified calibration it returns up to three and names the limitation. A result that is not confident, or is empty, ends with a `next` line naming the exact `browse` search for the query's identifiers, or else its longest topic words, in the request's workspaces, when such terms remain. `focus` changes presentation only: `general`, `decision`, `constraint`, `mechanism`, `procedure`, or `trap`. It never changes candidates, scores, order or identities, and never rewrites source wording. The response budget can shorten excerpts. Dormant owned memory remains eligible. Corpus defaults to the request workspace; `all` or exact public workspace names select other corpus membership. If the default workspace cannot be resolved, recall returns global memory with a `corpus_workspace_unresolved` notice. Invalid named workspaces fail explicitly. Every recall reads current canonical eligibility. `as_of` substitutes retained versions into the selected order. When history cannot be applied, the response serves current evidence with outcome `current_fallback` and a `historical_fallback` notice naming why (busy, changed, too large or unavailable); an `as_of` object appears only when history was applied. Historical requests earn no lifecycle credit.
- `timeline(query, from_date?, to_date?, direction?, match?, archived?, cursor?, workspaces?)` is the chronological preset of the exact-search engine `browse` also uses (`server/reads/exact.py`). It matches words exactly, ignoring case and accents, and applies inclusive metadata date bounds. `match` is `all` (default), `any`, or `phrase`; a term containing `_`, `.`, `/`, `-` or an inner capital is an identifier and matches only whole, ignoring case. Each lane's word index narrows the candidates, and the record's own text, never its generated title or heading framing, confirms them through the same tokenizer, within a bounded number of confirmations per page. A page advances only to the position both lanes have examined, so a short or empty page can carry a cursor. It returns up to 20 chronological source passages and retained memory revisions per page, with excerpts capped at 800 characters and centered on the first match, and exact ids. Each entry's `time_basis` names where its date came from: `dated_in_document` (front matter, a design-doc `Date:` header or an update marker), `last_committed` (the last commit in the repository git finds for the file, nested repositories included, used only while the file is at HEAD with no uncommitted change), `first_indexed`, `recorded` for memory, or `unknown` for a document date stamped before its basis was recorded. A passage known only by when it was first indexed comes after every dated entry and falls outside date bounds. Passages of archived documents join only with `archived: true`, each marked `archived: true`. Cursors become stale when the data or access policy changes. It makes no model calls.
- `recent_context(cursor?)` returns up to 10 current activity entries per page, newest first: canonical memory changes and source changes observed by Daecore. A source document, and an imported file, holds one entry across every page however many passages or records it changed. A continuation reaches older changes and is retired by any change to the activity or access behind it. An unchanged rebuild, classification pass or recall does not make old content appear new. Sources are restricted to the request workspace; owned and eligible imported memory remain installation-global. Each entry includes its change time and id. A memory change carries a bounded excerpt, a note change the note itself, and a withdrawn note no text; a changed document carries its title and a bounded heading outline instead of a passage, since its history belongs to its source. This read earns no lifecycle credit.
- `explore_link(root, direction='both', depth=1, mentions=False, history=False, structure=False, workspaces='current', cursor=None)` — follow citations and written links from exactly one starting item: a returned `mem_`, `imp_`, `corp_` or `doc_` id, or an indexed workspace-relative path with an optional `#heading`. Each reached item appears once on one shortest path (`via`), which is a discovery path and not a claim to list every relationship among the items; another item needs its own call. Depth is 1 to 3; pages hold at most 20 items; one walk visits at most 512 distinct items and examines at most 2,048 candidates, and an exhausted allowance reports `limit_reached`, never `complete`. Stale citations, unresolved or not-yet-indexed links and mentions are counted in `skipped`, not followed; what the reader may not see is neither followed nor counted, and a link revision partitioned by visibility keeps hidden changes out of `links_changed`. A continuation binds the walk, access, index generation and the evidence its saved path needs, and restarts when any of them changes. The shared-evidence shortcut from a memory to other memories citing the same passage or section stays within that passage or section.
- `inspect(id)` — resolve one exact id a read tool returned into its retained evidence. `inspect(id, links=true)` instead lists every link around the item a page at a time, including those a walk does not follow and why; for an owned memory each citation it makes carries its `edge_id` and the view names the memory's `citations_revision`, all that a citation repair needs. Owned memory resolves to exact revision lineage, full classifier posteriors with their producing identities, the derived lifecycle state **with the exact qualifying event its deadline runs from**, the retained queries whose responses the daemon wrote (not proof of agent use), and the typed events on that revision; a source-projection reference resolves to the exact current occurrence plus its surrounding source context, marked `archived: true` when its document is archived. An id the current serving state no longer carries fails explicitly and asks for a fresh recall — similar text is never substituted. Event pagination is a continuation token this surface issued, never caller-supplied offsets.
- `remember(content, model, citations?)` — generated-memory write path for reusable traps, decisions, constraints, observations, and handoff state. Confidence is system-derived (classifier posterior), not agent-set. Content is free-form; a classifier stamps the facet set (trap / decision / constraint / mechanism / procedure; observation residual) from the content. The first stamp is a durable outbox stage committed with the record and bound to its exact incarnation and content: the write is acknowledged as soon as the canonical record commits, the stage runs on the projection worker with the warm write classifier, its completion changes only the classifier-owned fields (never the body's updated time, authorship, citations, or lifecycle) under one fenced commit, and search publication derives from that completion, so a new record is projected once. An unavailable classifier completes the stage without a stamp and the record still publishes, left for `daecore memory reclassify`; readiness is derived from the stamp and the queued stage (`complete`, `pending`, `unavailable`), never from a default label. Stamps describe what a passage does; they never set importance or durability. Every new revision starts in automatic tier mode — effectively short and active — and lifecycle policy alone may promote it: credited top-ten returns on two distinct UTC days inside one unbroken active period make it long, thirty days without a qualifying event make it dormant and clear that count, and a revived memory starts again as short. Records are attributed to the MCP producer, stamped with the workspace_id resolved from the caller's working directory (unattributed if it falls outside every registered workspace), and stored under the portable memory home. A success response reports one typed disposition and confirms that the canonical record and projection obligation committed; lock, disk, or fsync failures return an explicit unpersisted-write error instead of silently dropping the memory.
- `daecore memory receive RECEIVE_FILE --listen HOST[:PORT]` / `daecore memory send RECEIVE_FILE` — direct continuity transfer between two installations (`daecore.transfer`). The empty destination publishes a single-use, content-free receive file and listens on the operator-named address; the source validates the file, has its operator confirm the recipient fingerprint before reading memory, and streams one coherent snapshot of its memory with its history over TLS 1.3 pinned to the request certificate. Owned references remain exact. Native `imp_` records are converted into owned `mem_` records before the manifest is hashed — identity re-derived from the exact body, lifecycle materialized from one owned creation event at first sight, and one bounded provenance field describing where the wording came from — because the new machine has no source behind them. Content-derived duplicates collapse deterministically through the existing bounded note and alternate-wording FIFOs, and the whole reference graph is re-keyed. The source proves the conversion counts from request-bound events before it sends the manifest; the destination repeats the proof before publication. The destination's own native sources stay independent and its consent ledger is never written. The destination confirms a transfer fingerprint, stages the payload encrypted, publishes under the offline fence as the internal `continuity.transfer.publication` operation with a journal-bound rollback snapshot, honors permanent erasures, rebuilds the index, verifies from a fresh process, then consumes the request and deletes its private key. Nothing is decrypted to disk on either machine; a non-empty destination is refused, not merged.
- `daecore memory backup DIR` / `daecore memory restore DIR` — one same-installation canonical checkpoint path. A checkpoint is immutable: backup refuses a destination that already holds one rather than replacing it, and restore states the checkpoint’s contents before asking for approval. The checkpoint contains encrypted canonical memory, assurance state, declared key envelopes, and minimal identity; it excludes corpus, derived index generations, models, logs, and scratch. Restore verifies the checkpoint before mutation, holds the offline maintenance fence across canonical replacement and a cold derived-index rebuild, and rolls both canonical and index state back together on failure. A live store whose content cannot be verified is listed in the plan and replaced, and what it holds once restore stops Daecore is kept under `recovery/` rather than deleted. A failed automatic rollback preserves its journal-bound recovery snapshot. Retired full-index archives are never deleted automatically and have no runtime reader.
- `daecore search QUERY` — the operator route into the daemon's same fused relevance authority. It supports request-workspace or all-workspace corpus scope, memory/corpus type restriction, and a verbose ranking identity; it carries no local embedder, reranker, or direct-index fallback.
- `daecore search --inspect ID` — the operator mirror of `inspect`; both surfaces share one exact read-only core over `mem_`, `imp_`, and `corp_` ids. Neither records delivery or changes lifecycle state; the MCP assurance entrypoint appends one bounded content-free read-audit event.
- `daecore forget MEM_REF | --workspace WORKSPACE | --filter JSON|@FILE | --all` is deliberate terminal erasure. Its read-only preview resolves exact incarnations, separates direct matches from added predecessors and reports shared origins. The shared compiler uses current-state defaults for JSON filters; workspace/all shortcuts include retained history. Approval seals the set in encrypted `erasure.enc` schema 4, with no filter text, and starts the fixed 24-hour delay. Undo works until execution begins. Markers prevent restore, import, replay and rebuilding from reviving erased incarnations. Normal agent guidance teaches supersession and does not advertise this command. See [the erasure reference](erasure.md).
- `supersede_memory(target_memory_id, correction_reason, model, new_content?, citations?, reason_citations?)` / `revert_correction(correction_id, model)` — hard-correction path for generated memory: retire a wrong record (omit `new_content`) or replace it with corrected content. A replacement starts with exactly the `citations` supplied for it, inheriting none; `reason_citations` are citations the correction reason makes and live on the `superseded` event under a correction-scoped edge identity. Both are resolved under the commit lock, so an unusable one refuses the whole correction with nothing written, and a replacement that collapses onto an existing memory receives its citations only inside the correction transaction. Reversible at any time: revert restores the target, cycles back an authored replacement, and removes from a surviving winner only the citations that correction alone introduced (a later independent reassertion keeps an edge); a citation history that no longer replays refuses the revert atomically.
- `merge_memories(target_memory_ids, new_content, correction_reason, model, citations?, reason_citations?)` — N→1 consolidation: supersede ≥2 duplicate or fragment memories in favour of one corrected record, as a single reversible correction (one `revert_correction` restores them all) with the same citation shapes and revert rule.
- `annotate_memory(target_memory_id, content, model, operation?, annotation_event_id?, annotation_revision?, citations?)` — add, edit, or withdraw one attributed note on a coherent memory. A note is its own versioned statement: its creation event is its pointer, every edit chains a new version to the revision it replaces (the original creator stays on the creation event, the editor on the version), and a withdrawal ends the chain while every version stays retained; the record carries the active set as a bounded projection of those events that the assurance provider replays. Notes cite through the shared citation owner with a note-scoped edge identity, so an edit re-mints its citations and carries omitted ones only while their quoted words still occur once in the new text. A memory holds at most four active notes: a fifth addition refuses, and nothing is evicted to make room. Stored memories and transfer collisions use the same four-note limit. An imported passage keeps applicable notes across heading-only changes. Body edits archive the old notes; confirmed deletion followed by restoration creates a fresh attachment identity. No annotation changes content, lifecycle, tier, or ranking. Recall discloses notes per memory as an exact active `total`, up to two whole shown notes (512 note characters per memory, 2,048 serialized characters per response, admitted round-robin in latest-change order) and a mandatory `More notes; inspect.` hint whenever any note is omitted; that header survives every budget trim, and inspection shows the full active set.
- `browse(filters?, workspaces?, order?, include?, cursor?)` / `fetch_stats(filters?, workspaces?, group_by?, include?)` — exact reads that share one typed filter compiler and the exact-search engine's eligible population (`server/reads/exact.py`) and never touch relevance, return credit, or automatic context. The population is the eligible memory (owned plus consent-eligible imported, under the same canonical eligibility predicate recall uses) and the current served corpus occurrences of the selected workspaces, read under the same snapshots the chronology reads use. Passages of archived documents join only with the `archived` filter, each marked `archived: true`, and the written-link counts then resolve against archived documents too; a browse cursor binds to the population, order, and state digest and refuses when any of them moved. Filters are closed: `id_prefix`, `state`, `created_by`/`contributed_by` (client/model with explicit null for unknown, action, dates, all matched against one retained event), `source_provider`, recorded-time range (memory `created_at`, corpus date), exact facet labels under a `strict` cut (default true: the current classifier's contract thresholds over the stored posteriors, decided only for records that classifier scored, passages included; false: the stored recall-leaning labels), a `scored` flag (whether the classifier the installation currently runs scored the record, so the unscored remainder the statistics report is listable, not only countable), lifecycle and tier labels (lifecycle and tier derived at the read instant by the lifecycle engine's own rule, owned memory only), and `origin_workspace` (memory attribution, corpus membership). `contains` with `match` searches the own text of memory and source passages alike, as `timeline` does; excerpts center on the first match, and `include: ["full_text"]` returns whole bodies on a page holding as many as fit its reply bound, shortening only a body too large for a page of its own; `include: ["record_facts"]` adds each owned item's classification, citations, lifecycle and tier. Statistics count the same confirmed population exactly and return totals and any groups by default; `include` adds the snapshot read, creator coverage (the generic host-agent producer counts as unknown client), classification and citation coverage with denominators, both facet cuts side by side (stored labels, contract cut, and the unscored remainder) and link counts, while `group_by` groups by at most two closed dimensions with contributor buckets kept same-event and marked overlapping; a population above the record cap or the time budget, or one whose memory store or source index cannot be opened, returns an explicit incomplete result with no partial numbers. Link counts spend only the time the other counts left: when they run out of it, the link report alone is left out with a `links_incomplete` notice and every other count stays exact.
- `update_citations(id, citations_revision, model, add?, remove?)` — edits only the evidence links of one current owned memory. A citation is a typed `edge_` relationship in the shared identity grammar: it binds an owned target to its exact incarnation and revision, or an imported or corpus target to source identity and passage content, optionally narrowed to one quote with its exact byte span, so re-chunking or edits elsewhere in a document leave it valid. The record carries the materialized set with a `citations_revision` token; one authoritative citation-change event per write records the added, removed, and reasserted edges with the declaring client, model, and session, and the assurance provider replays that chain against the materialized set. Erasure drops whole entries whose target is gone. A citation edit never re-projects text or changes lifecycle.
- Repeating an identical memory-writing call from the same agent and workspace within an hour returns the original committed result instead of writing again. A call still running when the hour ends commits nothing and is refused as retryable.
- `health()` — diagnostic: readiness, content counts, search backlog, models, selector, performance, faults, capacity and storage, plus document citations stale or unresolved for 30 days among those judged (counted only where both the citing record and the cited scope are visible to the reader) and, per registered workspace, the archived documents and passages current recall leaves out.

Canonical memory no longer carries `tags`, `zone`, or `code_anchors`.
Its body, classifier stamp and source provenance remain separate facts.
Corpus chunks retain source-derived zones. Memory projection reconciliation
clears obsolete zone and metadata values and reuses a compatible vector when
the canonical text is unchanged.

A correction may save its replacement before the final correction commits.
`pending_winner_for` names its target and excludes that unfinished replacement
from relevance, timeline and historical selection. Staging verifies the target
under the writer lock. A retry must match that owner; the final transaction
rechecks the replacement incarnation and state before retiring the originals
and clearing the owner together. Erasing the target clears
the pending reference and closes the replacement without publishing it. The
payload, indexed state and held-record cleanup preserve the same rule.

MCP writes require a caller-declared `model` string or explicit null. One request resolver prefers call-bound host evidence, then the declaration, then unknown. The existing encrypted mutation events record `client`, effective `model`, and connection `session`; optional `model_attribution` preserves the declaration and any host report, including the host session, generating turn, agent and tool-call identifiers. Connection and host sessions remain distinct. Host-reported labels are descriptive provenance, never authorization or verified provider identity. Unknown and conflicting attribution produce nonblocking notices.

Codex sends its turn's metadata with every MCP `tools/call`. The resolver reads `model`, `turn_id` and `session_id` from `_meta["x-codex-turn-metadata"]` and the call id from `_meta["callId"]`, and records them as a host report on the `execution_step` basis. Claude Code and Cursor send no model with a call, so their writes keep the agent's declaration. The relay forwards a host's call metadata unchanged beside its own `cwd` and connection-episode stamps. Setup installs no attribution hooks. Setup and `daecore update` remove Daecore content the current templates no longer ship, including Codex approval tables for tools Daecore no longer serves, and setup records every file it manages so a file or host a later version drops is cleaned up too; uninstall removes every Daecore-owned entry.

Host and model identities are independent: there is no provider-prefix restriction or host-to-model lookup. Another host that sends its model with each call needs only a small adapter in the resolver; stored host reports keep one shape, and reports earlier versions recorded on the `assistant_message` basis still validate. A report must name an exact model and identify its generating turn; malformed evidence is rejected with a notice and the caller's declaration retained. Each write's audit row records its `attribution_source` (`host_reported`, `caller_declared` or `unknown`), `health` counts these per host over its rolling window, and `daecore doctor` warns when a host that sends its model with each call stops doing so. Filters and groups compare models by a key that ignores ASCII case and the separators `-`, `_` and space; a group shows its most frequent spelling, and stored values keep the declared spelling.

The admitted mutation transaction stamps new events before their atomic insertion; retries retain the first committed attribution and notice state. Creation remains distinct from later contributions. Notes keep their existing materialized shape with the effective model, and assurance checks agreement with the authoritative event. Old events and CLI, import and internal writers may omit the optional evidence; no historical identity is inferred or rewritten. Attribution has no effect on memory identity or retrieval ranking. Descriptive author fields are excluded from reference rewriting and erasure. Derived reference-index revision 6 rebuilds older indexes through the existing reconstruction owner, preserving historical payloads.

Index rebuild is operator-owned through `daecore refresh`; the MCP surface cannot request one.

Every MCP tool and authenticated CLI retrieval shares the server runtime's fixed
30-second execution deadline and four-worker capacity. The MCP deadline starts
at dispatch; `/retrieval` starts after authentication and bounded request validation,
before scheduling and operation admission. Its deadline covers retrieval, result
construction and JSON encoding. HTTP search still refuses while models warm;
inspection does not need models. The relay and CLI allow 45 seconds for a response,
and Codex is set up to wait 60 seconds.
Each agent session may call one tool at most 180 times a
minute; the tool deadline and rate limit are not settings.

CLI search prepares the daemon under `DAECORE_LAUNCHER_SPAWN_BUDGET_SEC`
(default 30 seconds), covering demand start, identity verification and attachment.
Only then does its fresh 45-second response allowance begin, including the
credential challenge. Attachment release gets a separate two seconds even after
a failure. Startup maintenance recovery is not cancelled when preparation expires;
once it finishes, an expired preparation budget refuses further work.

A timed-out or cancelled caller cannot release a running body's worker slot,
serving resources or operation admission. Queued work can be cancelled; running
work retains its original deadline plus the hard-exit grace (default five seconds).
Completion releases its slot once; a body still running after the grace makes the
daemon exit with code 124. Zero grace or a failed watchdog setup can prevent the
timeout reply from reaching the caller. A late HTTP result earns no returned-evidence
credit. HTTP deadline and capacity refusals are retryable 503 envelopes, with
`deadline_exceeded` and `operation_refused` respectively; the CLI exits 1.

Timeout and saturated-worker events are written to
`~/.daecore/mcp_events.jsonl` for MCP. HTTP records the route and outcome
(`timed_out`, `busy`, `late_finished` or `hard_exit`) in the content-free
`retrieval.runtime` event in `~/.daecore/daemon_events.jsonl`.
Every MCP tool call, including one refused for
an unknown argument name, an invalid value or a missing tool name, leaves
exactly one content-free audit row in `mcp_events.jsonl`, written by the request middleware
once the reply exists:
`write_audit` for the six memory-writing tools and `read_audit` for every other
tool, `health` included. A row names the tool, the host and session, the
outcome and any refusal or error code, the duration, the reply size, the
records read and the argument and filter names used, never an argument value,
query, id or body. Both row kinds have closed schemas.

Successful interactive install and update flows show the Daecore wordmark inside
the flow, directly above the closing Version row and aligned with it; a device's
first setup adds the tagline "one local-first memory for your AI agents" beneath it.
Active loading rows put `...` before elapsed time. Captured output omits the wordmark.
The terminal facade keeps row ownership while spinners lend their place to progress
bars. Diagnostics print above the active renderer; prompts and inherited subprocess
output pause it. Interactive stdout and stderr share that owner, while redirected
streams retain plain output. Per-file parser warnings become one summary, with
details available through Doctor and source reports.

### Tool results

Each tool answers in one self-contained JSON package in one MCP text block.
Passages and their ids are together in `items`; clients need no second
field to obtain the evidence. There is no `structuredContent` mirror or MCP
`outputSchema`. Daecore validates each internal package against the tool's return
type, rejecting missing, mistyped or undeclared fields, and serialization renders
it once into the reply; every size bound measures that rendering.

The internal package's `tool` and `ok` drive validation, auditing, saved retry
outcomes and MCP `isError`, and are not sent. A reply leaves out what repeats the
request, empty lists and constants, and keeps ids, cursors, revision tokens, flags
and the difference between unknown and zero. A request for the `current`
workspace names the workspace it resolved to in `workspace`, and every reply that
returns stored text carries one short `evidence_policy` line. A write reply carries
`retry` only when a retry was replayed or what it can return changed.

Every reply carries `duration_ms` and `outcome`. Duration
starts at MCP request dispatch, before model readiness and SDK worker scheduling.
It includes admission, tool work, validation and audit through the final stamp
before JSON serialization; transport and post-delivery credit are excluded.
`outcome` names the result: served, empty, current_fallback, created, reaffirmed,
retired, replaced, merged, reverted, annotated, healthy, degraded or unavailable.
When several apply, one precedence decides: error, refused, current_fallback,
degraded, served, then empty. Answered
failures add `code`, `error`, and `retryable`, and set MCP `isError`. Guard
refusals before execution, such as deadline, saturation or a locked store,
remain typed protocol errors.

MCP recall returns each passage once as `content`, beside one `id` and its
relevant facts. The id prefix names the owner; no separate kind field is sent. Notices appear
once per response, and each focus's reading guide is in the `focus` argument's help; an inspection hint
appears only when a passage was shortened, metadata was omitted, or a
result replaces earlier memories. Detailed model scores, lifecycle history and source metadata
belong to inspection. The whole rendered response, references shortened, is bounded to 40,000 UTF-8 bytes,
and its metadata to 8,000 of them; evidence receives the rest. The bound follows the supported hosts' documented
limits: Codex truncates tool output at 10,000 tokens for its bundled models (about 48,000 bytes with its
serialization allowance), and Claude Code warns above 10,000 tokens and limits output to 25,000 by default.
Per-item facts appear only where they apply and are established: `correction` on owned memory,
`support` and `annotations` on owned or imported memory, `links` for a memory's citations and written links, and `file_links`
for the links a passage's file writes. The parser's display header is stripped by its stored length, so
`content` starts at the passage's own words, in recall, timeline and recent activity alike. Timeline uses
the same content-and-id shape with dates,
bounded excerpts, notices and continuation when applicable; recent activity names a changed document
by its title and heading outline.
Inspection includes the complete body and requested history in its package.
CLI search uses the same relevance threshold with a ten-result maximum and
returns each selected passage and pending memory in full, without the MCP
excerpt limit. Its daemon response uses retrieval response schema 5 and a
16 MiB search-reply limit to accommodate JSON escaping of large memories.

Health separates `corpus_chunks` from `current_memories`. It reads canonical
counts and publication backlog in one database snapshot without decoding every
record or lifecycle event. An empty backlog does not prove agreement with the
search index; health labels that consistency check as unperformed. Model routes,
selector availability, recent performance, faults, capacity and disk availability
remain visible. Workspace totals belong to `daecore status`; source detail belongs
to `daecore sources`. Unknown
measurements stay null. The small private readiness block in result `_meta`
remains available to installation probes.

### Selection and evidence

The selector chooses one prefix shared across corpus and memory. A fixed logistic calibration keeps passages with at least 75% estimated material relevance, up to 20. It fills short prefixes to three when available; only individually qualified owned results can earn lifecycle credit. The estimated precision calculation includes the entire delivered prefix. Calibration does not infer whether an agent used a result. Health reports calibration-asset availability; each recall reports whether a mapping matched its actual ranking pipeline. The composer preserves every selected identity and its order. Passages remain whole when the response fits its 40,000-byte bound; otherwise the longest passages are shortened first to a fair share of what remains, and each shortened passage carries `shortened` and its original length. The earlier text-format replay delivered whole passages on 99% of 970 queries under a 63,000-character allowance (p50 9,035, p99 62,866, maximum 73,750 characters); the lower byte bound shortens more of the longest responses, and a replay at the new bound is pending. Marked excerpts use exact prefixes, preferring word boundaries; text with no usable word boundary retains a nonempty character prefix. Inspection returns the complete passage. Mandatory evidence metadata that cannot fit causes an explicit composition error. Pending writes are a separate bounded notice, never extra ranked results.

Recall presents a source label, one exact `id`, the item's `roles` and
necessary correction, confidence or shortening warnings. Detailed governance,
classifier and lifecycle fields belong to inspection. `roles` are the labels
passing the current classifier's contract cut, strongest first, `observation`
when none passes and null when the item is unscored (unknown, never absent). A
memory that replaced others carries `corrected`, which metadata trimming never
removes. A focus adds `focus_strength`, the stored score of its label, wherever
the broader label names it; without the label in `roles` that is a possible
match. Focus never moves an item or chooses more evidence, and a label never
stands in for a cause, rationale or verified fix.
The two channels share one relevance order without channel grouping. A label or
past usage count does not establish correctness; compare the evidence and source.


## Storage layer

The shared retrieval index is a sequence of immutable SQLCipher
generations selected by an atomic pointer. Every generation uses the
installation-global index key; the encryption marker permanently forbids
plaintext fallback. Generated memory
is canonical in one installation-global SQLCipher `store.enc` database and is projected
into the shared index for retrieval.

The canonical store also keeps compact query metadata, a keyword index, and
dated activity entries inside the same encryption boundary. A record or event
and its query metadata commit together. Serving, update, and checkpoint restore
require the current store format. One-time conversion belongs to external
preparation, which must preserve canonical history and pass the current validators
before activation. Sealed checkpoints remain unchanged.

Each index generation contains these coordinated tables:

| Table | Role |
|---|---|
| `chunks` | exact content references and provenance (source, source_path, section_path, date, type, title), and the length of the title and heading frame the parser prepended |
| `chunk_parents` | the chunks columns for the retained canonical content of over-window passages |
| `documents` | one row per projected file: its `doc_` id, format, corpus state, parser-input hash, indexed path/name lookup keys and, for a text document, its normalized text in the shared catalog and the name its front matter declares |
| `document_outline` | every heading of a text document and the file itself: level, title, heading path, duplicate number, GitHub anchor, UTF-8 byte ranges, tolerant word fingerprints for locating headings, exact body/subtree fingerprints for judging support, and indexed title/section-number lookup keys |
| `document_anchors` | explicit HTML and attribute anchors, and headings nested in quotes or lists, with the section that holds each |
| `document_links` | every written link of a text document in text order: its exact written text and byte span, the section holding it, whether it is explicit or a mention, and its unresolved target, resolved against visible documents only when read |
| `citation_statuses` | rebuildable citation judgments for normal and history-enabled reads, each bound to the source revision and the document-visibility rules that produced it |
| `search_atoms` | one stable identity per exact passage text |
| `chunk_search_atoms` | occurrence membership, eligibility and indexed source dates |
| `lexical_*` | Keyword page references and live term statistics, committed with source changes |
| `vec_chunks` | one immutable embedding reference per unique search text |
| `shared_payloads` | the encrypted payload catalog and retention root used by this generation |
| `ingestion_reports` | completed per-workspace report headers, source/configuration fingerprints, aggregate dispositions, and report hashes |
| `ingestion_report_entries` | bounded per-file walker, admission, and parser evidence without source bodies |
| `daecore_meta` | versioned metadata: schema_version, embedder_model, embedder_dim, indexed_at, config_hash |

`storage.index.chunk_projection.init_schema` creates only the current empty schema. A populated
non-current layout is never modified in place. A schema-token mismatch,
missing current column, or retired column refuses both retrieval lanes.
Within the current layout, an unavailable FTS or vector component can visibly
degrade to the remaining healthy lane. `daecore refresh --all` builds a new
encrypted current-schema generation and atomically flips the serving pointer.
Schema 26 stores text, vectors, native keyword pages and each text document's
normalized text once in a shared, encrypted catalog beside the generation
files, and holds each SHA-256 identity as 32 bytes behind a virtual column that
reads as the familiar lowercase hex. Corpus ids bind the canonical source and
passage geometry, and generated-memory ids bind the governed record revision;
shared text never replaces those identities. A file's document rows are written in the
same transaction as its passages by every build path, so per-file, full, cold
and workspace builds record the same document for the same bytes.
Each generation retains its own searchable metadata. Payloads are durable
before metadata can refer to them; readers and rollback snapshots protect
everything they still need. Existing
maintenance reclaims withdrawn references and unused catalogs. A generation
file alone is therefore not a complete copy of retrieval storage. Canonical
checkpoints continue to exclude this derived data and rebuild it on restore.
Ingestion-report finalization verifies that admitted source bytes match parser
input bytes, every admitted source occurrence has a parser disposition, and
the stored aggregate and report hashes match the normalized entry rows.

Builds reuse embeddings by exact text and the registered embedding identity;
facet reuse follows the classifier stamp. Every eligible section is classified:
a type a source declares (frontmatter `type` or a facet source name) is kept
beside the stamp as provenance (`declared_types`, `declared_by`) and never
replaces it, and no parser shape stamps a facet. Passages inherit their
parent's stamp rather than being classified one by one. A reused stamp must be
complete and from the current classifier; the facet contract version is part
of the build contract, so a candidate built under an earlier version is not
resumed and its stamps are not reused. Recall never runs or waits for
classification: an unclassified passage carries null `roles`. Copies share payload bytes and embedding work while
retaining their own source identities. The explicit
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
so one workspace is one logical Claude consent unit. Each native source keeps
one locally minted identity across discovery, consent and synchronization.
Imported records are visible only when both their consent key and saved local
identity match; conflicting persisted identities refuse instead of rebinding.
`daecore sync` is the
complete catch-up/control surface; `refresh` remains the explicit generation
rebuild and repair surface. A plain refresh detects staged hard geometry and
automatically selects the required all-workspace cold build; explicit
`refresh --all --cold` is the clean-room repair that disables reuse even when
geometry did not require it.

`remember` commits the canonical record and a payload-free projection outbox
entry in one FULL-synchronous SQLCipher transaction, after resolving exact and
qualified near duplicates. The returned ID is immediately usable for inspection
and correction. Free-form writes queue their first classification before search
publication; trusted preclassified writes publish directly. The worker uses its
own database connection, performs inference outside the writer lock, and applies
only classifier fields to fresh canonical state. Incarnation, content revision,
and obligation sequence prevent late results from overwriting newer work.
Environmental waits preserve retries; repeated record failures publish without a
stamp and leave an explicit reclassification obligation. Inspection derives
pending, complete, or unavailable readiness from the stamp and queued work.
The success response is independent of classification and projection timing.
Interrupted workers resume durable obligations; the bounded pending-record
overlay covers recent unprojected writes without promising immediate ranking.
There is no plaintext application backend or write queue. If the master key is
missing or rejects an existing encrypted artifact, the daemon starts a locked
health/control plane and refuses all content-bearing tools and resources.

In code, storage has three layers, each importing only the ones below it:
`storage.database`, one deep module whose interface in its `__init__` opens
encrypted databases and checks where they may live; `storage.index`, one
module per concern of the retrieval index; and the modules at storage's root,
for the metadata store and its schema, store integrity, consistent online
snapshots of an encrypted store, assurance and recovery cleanup. Code outside
storage, tests and eval included, imports only the modules storage publishes,
and the database only through its interface.
Storage's own `__init__` re-exports nothing, so a test patches the attribute of
the module that owns a name. A short list in
`tests/architecture/test_public_modules.py` names the
implementation tests that may reach a storage internal to fake what no test
machine produces, each with that failure.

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

In code, daemon has nine layers, each importing only from its own layer or the
ones below it. Process and update state comes first: the pidfile, daemon
identity, drain, the update state record and the version helpers. Next are the
maintenance records (intent, manifest, status, adjudication, installation
identity, verification and events), runtime custody, one deep module whose
interface in its `__init__` owns the runtime pointer, the stable relay copy and
the launcher seed, and the uninstall transaction. Then come the runtime switch
steps the update shares, the update's candidate staging, status and the spawn
guard; process control and installation disable; the maintenance drivers above it (the fence, recovery,
quiescence and the continuation adapter); the candidate's update transaction;
the flows that start it, activation and automatic recovery, alongside fenced
relocation and offline refresh; and the retrieval client, which starts the daemon
on demand. The daemon's serving process and background services take the top
layer together. Code outside daemon imports only the modules
daemon publishes, and runtime custody only through its interface; a short list
in `tests/architecture/test_public_modules.py` names the implementation tests
that may reach a daemon internal, each with the failure it fakes.

## CLI surface

| Command | Purpose |
|---|---|
| `daecore add PATH [--dry-run \| --yes] [--json]` | Add a workspace and index its files |
| `daecore remove WORKSPACE [--dry-run \| --yes] [--json]` | Remove indexed file chunks and stop syncing; keep saved memories and original files |
| `daecore memory revert CORRECTION_ID [--reason TEXT]` | Undo a correction and restore the earlier memory |
| `daecore setup (--host NAME ... \| --host detected \| --plan FILE) [--yes] [--confirm-detected]` | Bootstrap config, model preparation, host setup, existing-workspace repair and full diagnostics; prove daemon + MCP readiness before the final state |
| `daecore setup` | Set up or repair Daecore in supported agent hosts (Claude Code, Cursor, Codex CLI, GitHub Copilot CLI); user-scoped continuity rendering plus MCP registration |
| `daecore sync [--auto \| --off]` / `daecore sync connect SOURCE` / `daecore sync disconnect SOURCE` | Catch up registered corpus sources and consented native-memory mirrors, or control automatic synchronization and later consent |
| `daecore status [-v] [--watch] [--json]` | Read installation state, current usable-memory totals and per-workspace counts; optionally keep watching without owning the observed work |
| `daecore memory receive RECEIVE_FILE --listen HOST[:PORT]` | Wait for another installation's memory on an empty destination |
| `daecore memory send RECEIVE_FILE` | Send this installation's memory to the waiting destination |
| `daecore memory backup DIR` | Create an encrypted canonical-state checkpoint at an unoccupied destination |
| `daecore forget MEM_REF \| --workspace WORKSPACE \| --all [--yes]` | Permanently erase owned memory after exact typed confirmation and a fixed 24-hour delay |
| `daecore forget status [REQUEST]` / `daecore forget undo REQUEST` | Inspect open erasure requests, or cancel one completely while still pending |
| `daecore search QUERY [-w WORKSPACE \| --all] [--type memory\|corpus] [-v] [--json]` | Search corpus and memory through the daemon's one fused relevance authority |
| `daecore search --inspect REFERENCE [--include-bodies] [--cursor TOKEN] [--json]` | Expand one exact typed result without rerunning relevance or mutating state |
| `daecore sources [-w WORKSPACE] [--path PATH \| --all] [--json]` | Show source connections, synchronization policy and stored file decisions; `--all` requires a workspace |
| `daecore doctor` | Health checks for Python, deps, config, filesystem placement, models, the execution profile and its GPU runtime route, schema, ingestion-report integrity, index generation, host wiring, and memory-store state |

Use `daecore --help --all` to include advanced commands, or
`daecore memory --help --all` for advanced memory commands.

## Performance and scale status

The shipped indexer is single-process and batched. It reuses unchanged
inference by content identity. Dense retrieval scans a compact sign code for
every eligible text and rescores a bounded head with the stored vectors; both
stages are approximate. Classification, embedding, query encoding, the dense
scan and rescore, hybrid merge, and optional reranking are distinct costs and
are measured separately; a small-corpus timing is not extrapolated into a
supported scale claim.

Physical storage and component receipts exist: million-row storage, rebuild,
interruption and recovery checks, and ten-million-row search components (see
[`../LIMITATIONS.md`](../LIMITATIONS.md)). Decision-grade full-path evidence does
not exist yet. The scale gate must bank current-corpus and deterministic
synthetic-100k cold, warm, delta, and reclassification runs. Evidence includes
per-stage p50/p95, total throughput, peak process-tree RSS, available/peak
VRAM, encrypted bytes per row, and work reused versus repeated after injected
interruption. Full-path recall p95 is measured against a 3-second target, while
machine resource and restart-waste budgets are recorded by the operator before
the run. The latency target is not an index-build-kernel release blocker: a miss
opens the scheduled retrieval redesign before the next schema-shadow stage.

`retrieval/capacity.py` therefore names the one dense strategy that exists
(`sign-code-coarse-rescore`) and reports its capacity state against the passed
physical gates instead of enforcing an unmeasured chunk threshold. A successor
strategy opens only if the measured path misses its registered latency target
or resource budget at a gated population.
Eligibility and exact-text deduplication apply before the dense candidate limit;
BM25 independently searches the full eligible lexical population. Cached eligibility
masks bind both database revisions. Ordinary index additions do not restart a
consistent recall, while withdrawals still force a retry. Rerank caching preserves
whole ordered batches because batch padding can change individual scores.
Full builds save vector batches in an unpublished generation. Inference runs
outside write transactions; the serving index changes only after complete coverage
and a final source check. Recovery has million-row receipts; an interrupted
build within the full-path gate above has not yet run.

## Trust boundaries

- **Retrieved content.** Daecore performs structural admission and format validation, not semantic content-safety classification of operator-owned local files or generated memory. Retrieved text is provenance-bearing evidence: it cannot mint consent, permission, repair authority, command authority, or mutation authority. Consequential operations stay behind typed operation admission and the mutation-boundary checks, and export, network egress, host consent, encryption, and integrity remain independently enforced.
- **Source paths.** All declared source paths must resolve inside their registered workspace root. There is no containment override; anything indexed becomes recallable via MCP.
- **Model identities.** The embedder, reranker, and classifier are fixed by the Daecore release and checksum-bound to immutable manifests. Configuration can choose supported execution posture, never substitute model bytes.
- **MCP inputs.** Recall queries are capped at 4000 characters; timeline queries at 2000 characters and 32 distinct words. Focus, workspace selectors, dates, and cursors are validated. Retired result-limit and threshold arguments are rejected.
- **MCP runtime.** Tool execution has a native server-side deadline so hosts without their own timeout do not hang indefinitely. Launcher proxy sessions append open/close/failure records to `mcp_events.jsonl`; `mcp_connections.json` is best-effort active/recent state. Daemon pidfiles and `/health` include a runtime fingerprint derived from the installed package metadata; auto-mode launchers reject stale fingerprints and replace the daemon after same-version reinstalls or side-by-side runtime flips. `daecore status` reads owner snapshots, content-free population counts and at most 256 KiB of recent operation traces, plus at most one one-second loopback health probe. It never starts the daemon or writes product state. Watch polls serially at most once per second and refreshes dated population counts at most once per 30 seconds; unavailable or retained observations are explicit. SQL progress deadlines bound population work, not filesystem or key-provider calls.
- **Transport authentication.** Every daemon HTTP route except the public health tier and the credential challenge requires a per-request ticket derived from the current run's attach secret, which is published only in the pidfile and never crosses the socket. Before each request the client sends a nonce to `/attach/challenge`; the daemon answers with a keyed digest over that nonce and its current 30-second bucket, which proves it holds the secret without storing anything, and the client then presents `Bearer v1.<client nonce>.<answer>.<authenticator>`. The daemon recomputes the answer for its current or previous bucket and remembers each accepted authenticator until that window closes, so a captured ticket cannot be replayed, an unauthenticated flood of challenges has nothing to evict, and a listener that fails the challenge receives no content at all. One ASGI gate outside the drain gate resolves the credential to a principal and refuses before any request span, drain accounting, or demand exists; the refusal is HTTP 401 with a typed JSON-RPC error on the MCP route so a relay started before the gate forwards a readable reconnect instruction. The stdio relay sends nothing to the default endpoint without a proved secret; an unproven challenge or a typed refusal makes it re-read the pidfile once and retry once with a fresh ticket, so a respawned daemon is picked up without restarting the relay. An operator-explicit endpoint that no local pidfile describes is treated as the operator's decision and receives bare frames, which a gated daemon answers with its typed refusal. Unauthenticated `/health` serves exactly the identity fields (`pid`, `version`, `protocol_version`, `runtime_fingerprint`, `started_at`, `drain.state`); the credential unlocks the rest. The daemon repairs POSIX mode bits on its home, relay directory, and pidfile at boot and reports Windows access-control exposure through Doctor.
- **Event logs.** Known Daecore log files use `observability.semconv` for event-name registration and lightweight payload validation. Runtime writers reject unknown event names before appending. The event provider supplies bounded persisted health evidence and complete retained-log proof for Doctor.
## Storage paths

| Path | Purpose | Override |
|---|---|---|
| `~/.daecore/index.db` | Logical global-index base; active immutable generation is selected by its pointer | `DAECORE_HOME` moves it with the installation |
| `~/.daecore/models/managed/` | Complete revision-addressed model bundles used for serving | `DAECORE_MODELS_HOME` |
| `~/.daecore/models/blobs/sha256/` | Hard-linked content-addressed payload reuse across bundle revisions | `DAECORE_MODELS_HOME` |
| `~/.daecore/models/leases/` | Exact bundle references for the current runtime, a staged pending candidate, and any other installed runtimes sharing this model store | `DAECORE_MODELS_HOME` |

## What Daecore is NOT

- A hosted vector database. The current exact vector path remains until measured scale evidence justifies and selects a replacement.
- Multilingual quality guarantees (the default embedder/reranker are English-focused).
- A cloud service (single-machine, single-file storage; no multi-tenant story).
- An LLM (optional cross-encoder rerankers are classifiers, not generative models, in the retrieval path).

See [`../LIMITATIONS.md`](../LIMITATIONS.md) for the explicit non-goals list.
