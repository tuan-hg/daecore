# Quickstart

From zero to your first useful query in under 2 minutes. Anything in
this doc that fails should produce an actionable error message — if it
doesn't, [open an issue](https://github.com/tuan-hg/daecore/issues).

Daecore is built for AI agents. Its fourteen MCP tools provide the full memory
interface; CLI `search` and `remember` are simple manual entrypoints, alongside
installation and workspace management commands.

## Prerequisites

- Python ≥ 3.12 (`python --version`)
- A current `pipx` for the recommended isolated CLI install
  (`python -m pip install --user --upgrade pipx`)
- A repository with at least one `.md` file you'd like indexed
- Disk for local model bundles; NVIDIA installs also include the CUDA/cuDNN
  runtime and can require several gigabytes

GPU is optional for retrieval — the CPU execution profile serves fusion-only
retrieval and says so. Vulkan accelerates large cold rebuilds; Vulkan and
CUDA both accelerate the registered reranker. CUDA uses its fixed FP16
reranker graph; Vulkan uses the measured FP32 graph. Both share the same
stored weights and adjust their batches to available memory.

## Install

```bash
pipx upgrade --install daecore
daecore update
```

This pair is safe for both first install and later updates. The pipx command
installs or updates Daecore's seed environment; `daecore update` performs the
one-time migration to the managed side-by-side runtime, converges a newer seed,
or exits without mutation when the published runtime is already current. Do
not omit the second command after `pipx upgrade --install`: hosts run the managed runtime,
not the seed environment.

Bare managed updates do not cross a major-version boundary. If pipx discovers
a newer major, the current runtime remains active and `daecore update` prints
the explicit pinned command to run after the changelog is reviewed.

An installation-wide disable does not block an explicit update. The updater
may replace Daecore, refresh its owned agent connections, and apply required
data changes, but it keeps the daemon stopped. `daecore enable` restarts and verifies the
updated version when normal operation is restored.

Install resolves the machine's execution profile automatically — headless
installs included: the CUDA hybrid on Windows or Linux x64 with supported
NVIDIA hardware, Vulkan on Windows or Linux x64 with a supported AMD or Intel GPU,
CPU everywhere else. Every required model bundle is downloaded, verified, and
probed before the install reports ready, so first use never starts a hidden
download. A working accelerated runtime is preserved:

```bash
daecore install --host detected --yes
```

If accelerated setup cannot download, install, or verify, the installation
continues on its safe active profile (CPU on a new install), exits `4`
(partial) instead of `0` so automation can tell the difference, keeps
resumable downloads, and names the one repair command. Pass `--accelerator
cpu` to decline acceleration explicitly. To change the profile later, use the
managed update path:

```bash
daecore update --accelerator auto  # re-resolve for this machine
daecore update --accelerator vulkan   # Vulkan, including reranking
daecore update --accelerator cuda  # NVIDIA CUDA
daecore update --accelerator cpu   # decline acceleration
```

The transition keeps `fastembed`'s `onnxruntime` dependency metadata
satisfied and installs the provider runtime last, verifies the provider with
a real execution check in a fresh process, and prepares the models through
the candidate runtime before any pointer moves. If installation or
verification fails, the previous runtime, its models, and the index remain
active and untouched. Existing installs use the same managed `daecore update
--accelerator ...` command shown above; Doctor diagnoses and names the owning
action but never repairs state itself.

Keep Daecore's home on local storage. `daecore install` refuses network,
cloud-tagged, unknown, and indeterminate filesystems. It also applies a
folder-name advisory to paths under OneDrive, Dropbox, or Google Drive;
only that advisory can be acknowledged with `--force-virtualized-fs`.
The acknowledgement leaves a persistent `fs_virtualization_acknowledged`
doctor warning. To move an existing home, run
`daecore store relocate --to <local-path>`.

## Bootstrap the workspace

```bash
cd your-project/
daecore install --host detected --yes
```

`daecore install --host detected --yes` walks the full workspace bootstrap. Re-run it any time;
each step is idempotent, validates the current state, and skips mutations when
the workspace is already ready. After an in-place package refresh it safely
replaces an ownership-proven stale daemon; with the same installed artifact it
keeps the current daemon and durable install state unchanged.

The terminal verdict is evidence-based:

- `ready` verifies the daemon, MCP initialize/tools/health, and a populated
  ready corpus index.
- `memory-ready` verifies the daemon, MCP, and generated-memory surface when
  there is no indexed corpus yet.
- `partial` identifies one or more explicit operator-selected skips and exits
  `4` while remaining visibly partial.
- `failed` identifies a required-stage or readiness-proof failure and exits `1`.

For an interactive install, omit `--yes` and answer prompts directly:

```bash
daecore install
```

Language note: v1 defaults to English-focused embedding and reranking
models. Non-English corpora can be indexed, but configure and evaluate a
multilingual model before relying on semantic recall quality.

For CI or scripting, select hosts explicitly and use `--yes` only as the
affirmative answer to the displayed install plan:

```bash
daecore install --host detected --yes
```

`--host detected` explicitly resolves the detection-backed defaults that are
preselected in the interactive checklist. `--yes` never chooses newly detected Claude/Codex native-memory
sources. To select every detected source explicitly, add
`--confirm-detected`; otherwise those new sources are shown and skipped while
the rest of install continues. Previously consented sources remain eligible
for import.

See [CLI approvals and unattended operation](cli-approvals.md) for the
complete parity, dry-run, and typed-purge contracts.

### The individual verbs (for power users)

`daecore install` is a thin orchestrator. Each step is a callable verb if
you want to drive them individually:

```bash
daecore setup         # 1. Connect the user-scoped agent hosts.
daecore add        # 2. Register and index this workspace.
daecore doctor        # 3. Full health check; exits 1 if failed or incomplete.
daecore sources   # 4. Confirm automatic corpus/native sync is active.

daecore search "how to handle webhook signatures"
```

Model preparation belongs to `daecore install` and `daecore update`, which
download and verify the release bundles before any activation. If a required
model is ever missing later, `daecore doctor` and the daemon's readiness
refusal print the exact recovery command to run. `daecore status` reports a
bounded model-serving posture; `daecore doctor --verbose` reports the active
execution profile, each role's realization, and exact readiness evidence.

Normal edits are synchronized automatically. Run bare `daecore sync` for a
complete catch-up of every enabled registered workspace and consented native
memory mirror. That explicit command also checks every built-in native-memory
provider (currently Claude Code and Codex) for newly available sources. The
default-on daily pass repeats the same discovery; daemon startup scans only
already-consented roots. A new source is listed by `sources` but is never
consented automatically — review it, then run the exact `sync connect SOURCE`
action shown there. Use `sync --off` to pause both automatic lanes without
disabling MCP, and `sync --auto` to catch up before enabling them again.
While Daecore is disabled, `sources` and `sync --off` remain available
for inspection and shutdown; catch-up and `sync --auto` stay fenced until
Daecore is enabled again.

`daecore sources` gives a short installation-wide overview. Use `-w WORKSPACE`
to narrow it, `--path README.md` to explain one stored file decision, or
`-w WORKSPACE --all` for every file decision. Without `-w`, relative paths start
at the current directory inside a registered workspace; with `-w`, they start
at its root. Deleted files can still have stored decisions. Normal exclusions
are not warnings, and unreadable sections are marked unavailable.

`daecore status` shows current usable memories and workspace totals. `-v` adds
retained history, disconnected imports and provider details. Use
`daecore status --watch` to watch ongoing work; Ctrl-C stops only the view.
Small terminal windows show complete changed states instead of clipping the view.
Counts refresh at most every 30 seconds and show their age. A failed refresh
keeps earlier counts clearly marked; an unknown outcome is never success.
Pipes receive only changed states with timestamps. `--json --watch` emits one
JSON object per line; ordinary `--json` emits one snapshot.

Use `daecore refresh --all` when a package/schema repair or explicit global
generation rebuild is required. This ordinary global rebuild reuses compatible
classifier facets and vectors.
For a staged index-path or other hard geometry change,
run plain `daecore refresh`; it automatically widens to the
required all-workspace cold build.
Use `daecore refresh --all --cold` when a clean-room rebuild is needed:
it starts a fresh candidate and recomputes classifier facets plus every
corpus and generated-memory vector. The serving generation stays available
until the replacement passes verification and is published atomically.
An interrupted ordinary build keeps exact-contract completed batches for the
next run. Refresh inventories reuse before loading models, reports reusable
versus new-vector work, and shows remaining-time ETA only after it is stable.

Skip a step in the orchestrator with `--skip`:

```bash
daecore install --skip models      # if models are already prepared
daecore install --skip refresh     # re-wire hosts and verify the workspace
```

## Wire to your MCP host

For Claude Code, Cursor, Codex CLI, and the GitHub Copilot CLI, `daecore setup` writes
the user-scoped registration for you — see [`setup.md`](setup.md). For any
other MCP host, add an entry by hand to that host's own server configuration
(Daecore neither writes nor manages it):

```json
{
  "mcpServers": {
    "daecore": {
      "command": "daecore-mcp"
    }
  }
}
```

Restart the host afterwards. The installed Constitution directs the agent to
check Daecore when a new question could benefit from prior decisions or lessons,
including midway through work; reuse evidence already available; save settled
reusable knowledge with its reason; and correct memory that proves wrong.
Session start, trivial tasks, and already-answered follow-ups need no call.
The recall
surface is fixed and hand-built — workspace `[[sources]]` blocks in
`~/.daecore/daecore.toml` control what gets indexed, not what tools exist.
The agent sees:

- `recall(query, focus=None, workspaces='current', result_type=None, as_of=None)` — the one
  relevance operation. Source documents and generated memory are ranked
  together in a single pass and returned as one flat packet ordered by
  relevance alone; `result_type` `memory` or `corpus` chooses which kind to
  search. Daecore selects one prefix shared across the searched channels;
  neither channel reserves a slot. Each item carries one `id` (its prefix names
  the owner) and a short source label, with correction, low-confidence or shortening
  warnings when needed, and, only where they apply, notes, a `support` flag for
  changed cited evidence, and links to investigate with `explore_link` or link inspection. Full
  classifier scores, usage history and provenance belong to `inspect(id)`, which
  the response points to only when something was shortened, omitted or replaced.
  When relevance cannot be confirmed or nothing returns, a `next` line names the
  exact `browse` search for the query's identifiers, or else its longest topic
  words when any remain, keeping the request's workspaces; a confident result
  never carries one.
  The whole MCP response stays within 40,000 UTF-8 bytes. CLI search returns
  up to ten selected passages using the same relevance threshold, and each
  selected passage and pending memory arrives in full.
  Each item carries `roles`, the classifier's labels for it, strongest first:
  `observation` when none applies and null when the current classifier has not
  scored it. A memory that replaced others carries `corrected`, which trimming
  never removes. A `focus` adds `focus_strength`, the stored score of its label,
  wherever the classifier's broader label names it; without the label in `roles`
  that is a possible match. Each focus's reading guide is in the argument's help.
  Labels describe what a passage does, not whether the question was answered;
  focus never searches again or changes scores, order or evidence words.
  Choose `decision`, `constraint`, `mechanism`, `procedure`, `trap`, or the
  default `general`; omitted, null or blank means `general`.
  Corpus selection is workspace-aware; the generated-memory channel is
  installation-global under every corpus workspace selection, and a record's
  `workspace_id` is provenance, not membership. If the default workspace
  cannot be resolved, memory remains available and the tool output explains
  why corpus was omitted. Invalid named workspaces fail explicitly.
- `timeline(query, from_date?, to_date?, direction?, match?, archived?, cursor?, workspaces?)`
  matches words exactly, ignoring case and accents, and filters by inclusive metadata dates. A term
  with `_`, `.`, `/`, `-` or an inner capital matches only that whole identifier, and only a
  record's own text is searched, never its generated title or headings. It returns
  up to 20 chronological entries per page, each excerpt centered on its first match, with a
  continuation cursor that a short or empty page can carry too. `match`
  is `all` (default), `any`, or `phrase` for the words in that order. Each
  entry's `time_basis` says where its date came from (`dated_in_document`,
  `last_committed`, `first_indexed`, `recorded` for memory, or `unknown`); a
  passage known only by when it was first indexed comes last and falls
  outside date bounds. `archived: true` also lists passages of archived
  documents, each marked `archived: true`. Data or access changes invalidate
  the cursor. It makes no model calls.
- `recent_context(cursor?)` shows up to 10 current source and memory changes,
  newest first, and continues to older ones. Sources use the time Daecore
  observed their change; memory uses its
  canonical event time. A file appears once across every page, however many passages it contains.
  Unchanged rebuilds and recall credit do not make old content appear new.
  A memory entry includes a bounded excerpt, a note entry the note itself and
  a withdrawn note no text; a changed document shows its title and heading
  outline. Every entry has its exact id.

Returned ids are typed by owner (`mem_`, `imp_`, `corp_`, `doc_`,
and the event/correction/edge namespaces). Human CLI output abbreviates the
body to a copyable 128-bit form; MCP responses show 16 hexadecimal characters,
lengthened where two ids in one response would read alike. Evidence text,
source paths, headings and retained metadata stay exact. Revision tokens,
cursors and everything stored stay whole. Every accepting surface resolves a
shown form or any unique prefix of at least 8 characters among what the caller
may see, and refuses an ambiguity with the matching longer ids rather than
choosing one. `remember` has no origin selector: it always writes
owned content-addressed memory, while imported and corpus evidence enter only
through their dedicated source writers.

Memory writes are safe to retry. If a response is lost or times out, repeat the
identical call: within an hour, the same tool and arguments from the same agent
and workspace return the saved outcome with `retry.replayed: true` and current
result availability, without a second write. After the hour an identical call
is a new action. Erased or inaccessible identifiers are withheld on replay.
The relay never automatically replays an ambiguously delivered write.

- `explore_link(root, direction?, depth?, mentions?, history?, structure?, workspaces?, cursor?)`
  — follow the citations and written links around one returned item or
  indexed file path, one hop both ways by default and at most three. Each
  reached item appears once with the path that reached it; this is a
  discovery path, not every relationship among the items. Pages hold 20 items
  and a walk stops at explicit limits (`limit_reached`, never `complete`).
  Explore another item with a separate call when it matters.
- `inspect(id)` — resolve one exact id a read tool
  returned into its retained evidence (`inspect(id, links=true)` instead
  lists every link around it, including those a walk does not follow): revision lineage, classifier
  posteriors with their producing identities, the derived lifecycle state
  together with the exact event its deadline runs from, and the typed events
  on that revision. An id the serving state no longer carries fails
  explicitly rather than substituting similar text.
  Corpus inspection reads the same indexed snapshot as recall; a passage of
  an archived document still resolves, marked `archived: true`. When currency
  or conflicting evidence matters, use the returned source path and workspace
  location with the host's source-access tools to check the actual source.
  Repair source claims only within existing authority; if blocked, report the
  unresolved conflict and avoid relying on the disputed claim. Verify a source
  edit by reading the file; sync indexes the change automatically.
- `remember(content, model, citations?)` —
  write reusable generated memory under the Daecore home. Content is
  free-form; a classifier stamps the facet set
  (trap / decision / constraint / mechanism / procedure; observation
  residual) from the content after the canonical commit, as a durable
  background stage that precedes search publication; the response says
  the classification is pending and `inspect` shows when it completed.
  Stamps describe what a passage does; they never
  set importance or durability. The
  server stamps the record's origin `workspace_id` from the caller's working
  directory (unattributed if it falls outside every registered workspace).
  Generated memory always uses a SQLCipher `store.enc`; retired plaintext
  store files are refused rather than opened. A new record starts in
  automatic tier mode — effectively short and active. Its own evidence may
  promote it. A success
  response means the canonical record and its encrypted projection obligation
  committed together with FULL durability. The final ID is immediately usable
  for inspection, annotations, and corrections. Classification and index
  publication finish separately; duplicate resolution stays synchronous.
  Lock, disk, and fsync failures return explicit unpersisted-write
  errors.
- `supersede_memory(target_memory_id, correction_reason, model, new_content?, citations?, reason_citations?)` — hard-correct a wrong or stale generated memory: retire it (omit `new_content`) or replace it with corrected content. `citations` give the corrected body its own evidence (it inherits none from the memory it replaces); `reason_citations` record the evidence for the reason on the correction event. Reversible at any time via `revert_correction(correction_id, model)`, which removes from a surviving replacement only the citations that correction alone introduced.
- `merge_memories(target_memory_ids, new_content, correction_reason, model, citations?, reason_citations?)` — consolidate ≥2 duplicate or fragment memories into one corrected record (the N→1 sibling of supersede); one atomic, reversible correction with the same citation shapes.
- `annotate_memory(target_memory_id, content, model, operation?, annotation_event_id?, annotation_revision?, citations?)` — add, edit, or withdraw an attributed note when the original memory remains coherent. A note keeps the original body untouched and never changes lifecycle, tier, or ranking; it carries its own citations (same shape as `remember`) and is identified by its creation event and an opaque revision that edit and withdraw must present. Additions stop at four active notes. Larger existing sets stay readable, editable and withdrawable; make room below four before adding another. Recall shows a bounded preview (up to two whole notes per memory) with the exact active count and a `More notes; inspect.` hint whenever notes are omitted; `inspect` shows every active note with its pointer, revision, and citations, and the record's events keep every version and withdrawal.
- `browse(filters?, workspaces?, order?, include?, cursor?)` — list exact matching records by recorded time with no relevance pass: closed filters over id kind, state, creator and contributor attribution (client, model, action, dates; every field of one predicate matches the same retained event), source provider, recorded-time range, facet (strict contract cut by default, stored labels with `strict: false`), lifecycle, tier, origin workspace, `contains` with `match` (`all`, `any` or `phrase` words, and whole identifiers, in the own text of memory and source passages alike, through the same engine as `timeline`), `scored` (whether the current classifier scored the record), and `archived` (also list passages of archived documents, each marked `archived: true`); twenty compact items per page with excerpts centered on the first match and a cursor bound to the population snapshot. `include` adds `record_facts` or `full_text`, whole bodies in place of excerpts on a page that holds as many as fit; a body too large for a page of its own arrives shortened with its original length.
- `fetch_stats(filters?, workspaces?, group_by?)` — exact counts over the same confirmed population, archived documents' passages included only with `archived`: totals by record type, creator attribution coverage, classification and citation coverage with their denominators, the snapshot read, and up to two closed grouping dimensions (contributor dimensions keep same-event correlation and may overlap). An aggregate that cannot finish is reported incomplete, never estimated.
- `update_citations(id, citations_revision, model, add?, remove?)` — change the evidence citations attached directly to one current owned memory, leaving its body, notes and lifecycle unchanged. `add` lists citations to `mem_`, `imp_`, `corp_` or `doc_` evidence; `remove` lists existing `edge_` ids. Omitted, null or empty lists leave that side unchanged. A target quote narrows the cited support; without one, memory cites its body and document evidence cites its section, subtree or file. Use `annotate_memory` to change a note's citations. The token returned by the last write or by `inspect` must match: a stale token refuses unless that exact change is still applied. An identical retry within an hour returns its committed outcome.
- `health()` and read-only `daecore://...` resources — status and
  inventory checks. `health` also counts lasting stale citations the caller
  may see and each workspace's archived source that current recall leaves out. `daecore://capabilities` is the content-free map of
  shipped capability families, positive and negative use boundaries, exact
  MCP delivery, operator-path presence, and explicit optional-feature
  availability. It does not duplicate CLI command spellings.
- Index rebuild is an operator action through `daecore refresh`; it is not an
  MCP tool.

All write tools require `model` explicitly. Check available current-request or active-session metadata for the exact name before using `null`; do not infer it from a client name, default setting, or another agent. Names are trimmed, preserve their spelling, and must be nonblank, free of control characters, and at most 200 characters. Omission and invalid declarations fail before a write. Read tools and CLI writes have no such requirement.

Codex sends the model it is running with each tool call, and Daecore records it as host-reported evidence. Claude Code and Cursor do not, so their writes keep the agent's declaration. The host and model are independent. Unavailable or malformed evidence leaves the caller's declaration in place; an unknown model adds `authoring_model_unknown` without blocking the write. If the host report disagrees, the write uses that report and preserves both labels with a notice. `inspect` exposes the event's `model_attribution`. Retries preserve the first committed attribution.

Setup installs no attribution hooks. Setup and `daecore update` remove Daecore content the current version no longer installs, from the files setup manages and the files it recorded managing before, including Codex approval entries for tools Daecore no longer serves, and `daecore doctor` reports it as outdated until then. Doctor also warns when a Codex write arrives without its model. Host model labels do not identify hidden provider routing or weight snapshots, and attribution changes no tool permission or verified identity.

**Result depth.** MCP recall selects up to 20 results from one relevance order;
CLI search uses the same selector with a maximum of 10.
When every slot meets the 75% relevance threshold, a notice explains that the limit
was reached. It confirms additional qualifying results only when the ranked
candidate pool contains them; otherwise it says more context may exist.
Narrow or rephrase the query if you need further coverage. The notice does not
mean the result is degraded. Without a matching qualified calibration, recall
returns up to three and says why.
Shortened passages are marked; pass their ids to `inspect` for full text.

**GPU contention.** Daecore sizes GPU batches against available memory and
gives interactive work bounded priority between background batches. A request
spends at most two seconds waiting or rechecking availability across its GPU
stages, within the overall tool deadline. When memory cannot be measured, it
tries one conservative row. A capacity failure names the GPU cause and suggests
freeing memory or retrying later. Safe remaining retrieval stages can still
return useful results, marked degraded. A stalled GPU worker is retired and
reported as an execution timeout; Daecore does not infer that the GPU is full
from a timeout or silently switch execution profiles.
An expired request stops waiting without interrupting started GPU work. That
work finishes under its own safety deadline, preserving other loaded models.

### Shared daemon for parallel subagent fanout (optional)

The registration setup writes runs in auto mode. It uses one shared daemon
when possible and exits non-zero if the daemon path cannot be made safe. For
parallel subagent fanout, this avoids every spawned subagent paying a fresh
ONNX model load and index hydration. Setup renders the relay from the active
runtime, so source-checkout edits do not leak into MCP hosts until you install
or update Daecore.

The stdio config that setup writes already shares one daemon: the launcher
auto-probes it, demand-starts it when absent, and proxies stdio↔HTTP. There
is nothing to start by hand. The stdio relay turns the life of its host pipe
into one renewable conversation attachment, so the daemon remains warm while
that MCP connection is open. It stops a fixed 30 seconds after the last relay
pipe, explicit attachment, or in-flight request ends; a surviving relay
demand-starts and reattaches to a replacement after an unexpected stop.
Setup/update refreshes the stable relay file for the next host connection; an
already-open host session continues its existing relay process until the host
reconnects.

Clients may also be pointed directly at the daemon:

```toml
# Codex <CODEX_HOME>/config.toml
[mcp_servers.daecore]
url = "http://127.0.0.1:7424/mcp"
```

```jsonc
// Claude Code active profile .claude.json
{ "mcpServers": { "daecore": { "type": "http", "url": "http://127.0.0.1:7424/mcp" } } }
```

A generic direct-HTTP client has no launcher and its requests do not prove a
conversation lifetime, so the daemon may stop between calls and nothing
respawns it afterward. A direct-HTTP-only setup must start `daecore serve`
itself (or use an external process manager) and set `keep_running = true`
under `[daemon]` in the installation `daecore.toml`. Alternatively, keep at
least one launcher-connected client on the host. Localhost-bind is enforced
unless `--allow-remote`. Installation tickets authorize local-user access;
they provide neither encrypted transport nor multi-user isolation. Use remote
binding only on trusted development networks.

`DAECORE_DAEMON_URL` is also connect-only. An explicit URL may name a remote
daemon or reverse proxy that a local `daecore serve` process cannot recreate,
so neither the launcher nor relay auto-spawns when that endpoint is absent.
The endpoint owner must start it and manage its residency.

Startup readiness includes model warm-up. When the active execution profile
serves recall models, the daemon opens the installed bundles, pays provider
first-run work (including the reranker's registered maximum-shape batch on
Vulkan or CUDA), and reports ready only once the first recall can succeed
without a retry. Startup never downloads or stages model assets: a required
bundle that is missing fails readiness with a `daecore models prepare`
repair instead of a silent network fetch. An installation with no prepared
models serves the model-free posture (memory and lexical retrieval). Loaded
sessions remain warm for the daemon's lifetime.

Env overrides on the launcher side:

| Env | Default | Effect |
|---|---|---|
| `DAECORE_DAEMON_MODE` | `auto` | `auto` (probe, spawn if needed, then proxy or refuse) / `off` (explicit in-process stdio) / `force` (proxy or fail) |
| `DAECORE_DAEMON_URL` | (from pidfile) | Connect to an explicit target URL; never auto-spawn it locally |
| `DAECORE_DAEMON_PORT` | `7424` | Port hint when no pidfile exists yet |
| `DAECORE_SPAWN_TIMEOUT` | `60` | Seconds to wait for daemon spawn/bind before refusing; model readiness is observed off the MCP initialize path and recall waits within its own deadline |
| `DAECORE_HOME` | `~/.daecore` | System state, including the daemon pidfile; launcher spawn coordination lives in a process-external user control directory so purge cannot remove its guard |

## What `daecore install` actually does

For a new workspace, `daecore install` uses convention discovery, registers the
workspace even when it has nothing to index yet, and selects supported files as
they appear. Repository-local `daecore.toml` and `.daecoreignore` files are no
longer configuration inputs: first intake refuses them so an old file cannot
silently change the new installation. Remove or archive those files, then run
the install again.

To customise indexing, edit that workspace's stanza in
`~/.daecore/daecore.toml` — see
[`configuring.md`](configuring.md) for every field and save response.

## What to do next

Pick one based on where you are:

### "Install succeeded; retrieval looks reasonable."

You're done. While the daemon and its default-on watcher are healthy, observed
source edits are applied automatically. Use `daecore sync` for an explicit
catch-up or to inspect and change the automatic-sync setting; Doctor names it
when the watcher is disabled, paused, or degraded. Use `daecore refresh` only
for an explicit rebuild or repair.

### "Install succeeded; retrieval misses obvious matches."

Two diagnostics first:

```bash
daecore doctor
daecore status
```

Common fixes:

- `daecore doctor` reports a schema issue → run `daecore refresh --all` to build one current-schema global generation.
- `daecore status` shows zero chunks for a workspace → check `daecore sources -w WORKSPACE` for source problems and `--all` for stored file decisions. Unmatched source paths or excluded files can leave a workspace empty; the installation totals alone do not explain why.
- `daecore search` returns no relevant evidence → add `-v` to see the served workspace, generation, and ranking posture; use `--all` only when cross-workspace corpus search is actually intended.

If those don't help, [`troubleshooting.md`](troubleshooting.md) has
more.

### "Need to evaluate retrieval quality."

Use `daecore search` to spot-check recall manually. In a Daecore source
checkout, author a JSONL golden set and use the repository-owned harness
described in [`eval/README.md`](../eval/README.md). Evaluation is deliberately
not part of the installed CLI.

**Recommended agent loop.** Before non-trivial planning, review,
debugging, or implementation, call `recall` with the question you actually
have, shaping the packet with `focus` when one reading dominates; reach for
`timeline` when the need is chronology rather than relevance. One
faithful question beats a fan-out of speculative ones. After discovering a
durable reusable trap, pattern, decision, constraint, observation, or
handoff state, call `remember`. Treat any unpersisted-write
error as a failed save and retry intentionally after fixing the underlying
store issue. If generated memory conflicts with canonical corpus evidence,
flag and resolve the conflict instead of deleting either side.

### "Wiring daecore into existing tooling."

The MCP server is the supported interface. Direct Python imports
(`from daecore.retrieval.searcher import SemanticSearcher`) work but the API
shape is not stable across minor versions.

For an agent-driven setup walkthrough, see [`/.agent/skills/setting-up-daecore/SKILL.md`](../.agent/skills/setting-up-daecore/SKILL.md) — invokable from any MCP host.
