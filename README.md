# Daecore

[![PyPI](https://img.shields.io/pypi/v/daecore.svg)](https://pypi.org/project/daecore/)
[![CI](https://github.com/tuan-hg/daecore/actions/workflows/test.yml/badge.svg)](https://github.com/tuan-hg/daecore/actions/workflows/test.yml)
[![Python](https://img.shields.io/pypi/pyversions/daecore.svg)](https://pypi.org/project/daecore/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Local-first memory and retrieval for MCP-aware agents.**
Semantic recall over your project's markdown corpus — lessons, ADRs,
runbooks, glossaries, post-mortems — served through the Model Context
Protocol (MCP), with local lifecycle, diagnostics, automatic recovery, and owner-specific repair guidance.

The install package is [`daecore`](#install); the project is **Daecore**.
Any MCP-aware host that loads the
server sees the same tool surface, init instructions, and portable
generated-memory store. Claude Code, Codex, Cursor, and other MCP
clients should treat Daecore as an active memory layer, not a generic
search box.

> **Measured retrieval quality.** The release pipeline has been replayed on a
> 970-query panel with existing passage judgments. Model quality, adaptive
> selection, storage scale, and installed operation have separate evidence.
> See [retrieval evaluation](eval/retrieval/README.md) and the
> [selector results](eval/retrieval/selector-calibration.md).

## What's in the box

- **Hybrid retrieval pipeline** — BM25 (Tantivy) + dense + RRF fusion, with local cross-encoder rerank on by default under CUDA and Vulkan (disable with `DAECORE_RERANK_MODE=off`; the CPU profile preserves fusion order and reports it). The shared SQLCipher index is published as verified immutable generations behind an atomic pointer. Automatic source sync is on by default: the daemon watches registered corpus sources and consented native-memory mirrors, recovers edits and deletions across a daemon replacement, and applies changes through bounded queues. `daecore sync` performs a complete cache-aware catch-up; `--auto`, `--off`, and `sources` control or inspect the installation-wide policy without disabling MCP. `daecore refresh` remains the explicit rebuild/repair surface: it reuses compatible work normally and automatically selects an all-workspace cold build when staged model or index geometry makes reuse unsafe. Explicit `daecore refresh --all --cold` forces the same clean-room path for repair even when geometry did not require it. No cloud, no API keys, no recurring cost at query time.
- **Fixed, hand-built MCP recall surface** — `recall` (one relevance pass over source documents and generated memory together, returned as one flat packet in one shared order, with a `focus` that shapes presentation without touching the query, candidates, scores, or source wording), `timeline` (date-ordered topic evolution, matching every query word, any of them, or an exact phrase, with identifiers matched whole), `recent_context` (zero-query recency: most-recently-modified across corpus and written + imported memory, derived excluded, paged), and `inspect` (resolve one exact returned id into its retained evidence). The recall surface is deliberately fixed; adding a `[[sources]]` entry feeds ingestion, not the tool list. The agent asks the question it actually has and picks the operation by what kind of answer it needs — relevance, chronology, recency, or one exact record.
- **Bounded local ranking** — BM25 and dense retrieval share one eligibility rule and collapse identical passage text before fusion. Every relevance query uses the same shared 50-candidate cross-encoder pass when the configured reranker is available, regardless of punctuation or guessed query shape. An unavailable reranker, the CPU fusion-only profile, or explicit `DAECORE_RERANK_MODE=off` preserves fusion order and reports that posture.
- **Adaptive result count** — a fixed relevance calibration selects an unchanged prefix of 3–20 results for MCP recall or 3–10 for CLI search when at least three candidates exist. Below-threshold additions are marked best available and earn no lifecycle credit. Missing calibration or degraded ranking returns at most three without a confidence claim; an empty candidate set stays empty. The packaged mappings bind to the release CUDA and Vulkan models and ranking pipeline.
- **Inspectable evidence** — `daecore search -v QUERY` shows the exact served ranking identity, and `daecore search --inspect REF` expands one returned `mem_`, `imp_`, or `corp_` id without rerunning relevance. MCP `inspect` uses that same read-only inspection owner.
- **Typed evidence identity** — every durable reference states its owner:
  `mem_` for Daecore-owned memory, `imp_` for imported source-owned memory,
  `corp_` for corpus evidence, and typed occurrence/edge namespaces for
  lifecycle, correction, and relationship records. MCP responses shorten
  navigation IDs to 16 hexadecimal characters after the prefix and lengthen
  colliding IDs until they differ. Evidence and source details stay exact;
  stored IDs and CLI JSON keep their full width. Tools accept unique short
  IDs and return full matching IDs when a lookup is ambiguous.
  `remember` always creates owned content-addressed memory. Imported memory
  enters only through the source-provenance writer, and corpus evidence only
  through the index writer.
- **Adaptive generated memory** — MCP `remember` and `daecore remember` / `daecore memory ...` add memory records to one installation-global SQLCipher `store.enc` authority under the Daecore home. Generated and imported memory is global under every corpus workspace pin; `workspace_id` is provenance only. `remember` acknowledges only after the canonical record and encrypted projection obligation commit together with FULL durability. Lifecycle is **derived from typed events and exact deadlines** — no strength, no half-life, no decay sweep, no population cap. A revision becomes dormant a fixed interval after its latest qualifying event (30 days short, 180 long); current qualifying events are creation, a completed recall response returning that exact revision at a visible top-five rank, and exact-duplicate reaffirmation. Qualifying returns at least 24 hours apart on three distinct UTC days inside one unbroken active period promote an automatic revision to long for a year. Every new revision starts in automatic mode, and lifecycle policy alone may promote it. Credit requires a confident current recall and a completed response write. It does not prove the agent read or used the result. Dormant memory stays fully searchable with a visible attention label — dormancy means outside the active working set, never erased. An annotation adds attributed context to a coherent memory without changing its content, lifecycle, tier, or ranking. Exact result ids expand through `inspect` without rerunning relevance search or mutating memory.
- **Cross-runtime native memory import** — a closed provider catalog currently supports Claude Code and Codex. `daecore install` runs first discovery and asks for consent; it never guesses at arbitrary agent directories. All Claude memory directories that belong to one registered Daecore workspace form one logical source, while Codex is one user-wide source. The importer skips tables of contents, rollout summaries, skills, extensions, binaries, and unknown filenames. A note is mirrored passage by passage; a file over 16 MiB or a passage over the 200 KiB memory limit is skipped, without holding its source pending, and named by `daecore sync`, `daecore sources` and Doctor until the file changes. Imported files are normalized through the universal parser, then stored as generated-memory records with explicit imported provenance and parser/chunk metadata. Daemon startup refreshes only already-consented roots so startup stays bounded. Native-file events keep those roots current, bare `daecore sync` performs an immediate full provider discovery, and the default-on daily pass detects newly installed supported agents. Newly detected sources remain unconsented and `sources` prints their exact `daecore sync connect SOURCE` action. Removed native chunks are archived immediately and hard-pruned after three days unless the native source reappears first. Native imports are consumed through generated-memory recall; they are not embedded into the corpus index during import.
- **Direct continuity transfer** — moving memory to another machine is one authenticated, encrypted connection between two installations, never a decrypted file. On an empty destination, `daecore store import RECEIVE_FILE --listen HOST[:PORT]` creates a small single-use receive file (a request identity, an expiry, the endpoint, and a pinned certificate — no secret), shows the recipient fingerprint, and waits. On the source, `daecore store export RECEIVE_FILE` validates that file, asks the operator to confirm the same fingerprint before any memory is read, then streams one coherent snapshot of your memory with its history over TLS 1.3 pinned to that certificate. Memory Daecore already owned keeps its exact identity; the old device's Claude, Codex, and other agent memory becomes ordinary owned memory on the new machine, because it has no source there to refresh or correct it. The destination shows a transfer fingerprint both terminals can compare, stages the payload encrypted, publishes it transactionally under the maintenance fence, rebuilds its index, verifies the result from a fresh process, and only then consumes the request and deletes its private key. There is no relay, account, discovery, password, reusable key, offline bundle, merge, or replacement of a non-empty destination.
- **Canonical checkpoint and restore** — `daecore store backup DIR` captures encrypted canonical memory, assurance state, wrapped key envelopes, and minimal identity while excluding rebuildable index generations. `daecore store restore DIR` states what the checkpoint holds before asking for approval, verifies it, holds the installation maintenance boundary, cold-rebuilds the derived index, and rolls the canonical/index pair back together if any step fails. If automatic rollback itself fails, the journal-bound recovery snapshot is retained and the refusal reports the owning recovery action.
- **Exact evidence inspection** — MCP `inspect` and `daecore search --inspect ID` share one read-only core. An owned-memory id expands into its revision lineage, classifier evidence, derived lifecycle basis, delivered-query occurrences, and typed events; an imported-memory id shows source ownership and owned annotations; a source-projection id expands into the exact current chunk and surrounding source context. Neither surface records delivery or changes lifecycle state; the MCP assurance entrypoint appends one bounded content-free read-audit event.
- **Final delayed erasure** — `daecore forget MEM_REF` schedules permanent erasure of one owned memory together with its superseded revision history; `--workspace` covers attributed owned memory and `--all` covers the whole owned population. Daecore renders the exact impact, requires typed confirmation (`--yes` approves the same impact), stores the request only in its encrypted erasure authority, waits a fixed 24 hours, and allows `forget undo REQUEST` until execution begins. `forget status [REQUEST]` is read-only; status and undo remain available while Daecore is disabled. Execution marks the exact stored incarnations before deleting them, so restore, import, replay, and rebuild cannot revive that history, and it marks the memory's identity so a later continuity transfer never turns a surviving Claude or Codex mirror of the same words back into owned memory here. Deliberately remembering that content again creates a new admissible incarnation, and from then on it behaves like any owned memory. Copies managed outside Daecore are unaffected. Imported and corpus evidence remain source-owned. Forget is terminal-only and never exposed through MCP.
- **Security defaults** — release-fixed checksum-bound models, `[[sources]]` repo-root containment, no agent-callable index rebuild, native MCP tool deadlines (`DAECORE_MCP_TOOL_TIMEOUT_SEC`, default 30s), schema-mismatch errors with non-destructive readers, atomic build + Windows EBUSY recovery, control-char + length / threshold / `max_results` clamps on every MCP input.
- **Local query log** — MCP recall calls append local sealed NDJSON to `~/.daecore/queries.jsonl` for operator diagnostics and evaluation. Nothing is sent to a service. Disable writes with `DAECORE_QUERY_LOG=0` or override the path with `DAECORE_QUERY_LOG_PATH`. Hidden `daecore reports telemetry` is read-only: it reports the last 30 days by default, or an explicit `--days N` / `--all` window, and has no reset mode.
- **Agent continuity and capability discovery** — `daecore setup` installs one user-scoped, digest-identified Continuity Constitution into supported hosts (Claude Code, Cursor, Codex CLI, GitHub Copilot CLI). When MCP connects, a size-bounded instruction block repeats the Constitution's identity and procedure and adds a compact capability map compiled from each shipped feature's own declaration; `daecore://capabilities` exposes the stable digest-bound agent-use policy, the full content-free map, exact MCP delivery and effects, whether an operator-mediated path exists, and current explicit activation intent on demand. CLI spellings remain on the CLI/help boundary rather than becoming another model-facing command inventory. Adding or retiring a feature therefore changes the agent-facing map through the same capability and operation authorities that publish the product surface, not through another hand-written tool menu. Session start performs no retrieval, trivial self-contained tasks need no call, and the Constitution remains truthful without the daemon, MCP connection, or current host.
- **Event and integrity assurance** — Operational JSONL logs and the encrypted assurance ledger have separate validators because they serve different purposes. Runtime writers reject unknown event names for known Daecore logs. One integrity owner provides three proof depths: bounded evidence for internal monitoring, complete ledger and projection replay for assurance reports, and the full event, checkpoint, Merkle, and inclusion proof for `daecore doctor`. Doctor runs all applicable checks, keeps memory reads available, and distinguishes failures from unavailable checks.
- **Operational repair helpers** — `daecore setup --check` reports MCP host config drift read-only and `daecore setup` repairs it under review, `daecore store relocate --to PATH` moves Daecore state off virtualized filesystems, and each host connector enforces an overall daemon spawn budget so broken auto-spawns fail with an explicit action hint.

## Why this exists

Long-running coding sessions accumulate hard-won knowledge: bug post-mortems, architectural decisions, governance rules, and how-tos. That knowledge often lives in markdown files that agents do not read automatically. Daecore makes those files queryable through MCP so the agent can retrieve the relevant decision or lesson before repeating old work.

Daecore indexes that markdown corpus, exposes it to your agent through MCP
tool calls, and applies observed source-file changes while the default-on live
watcher is healthy. `daecore sync` is the explicit catch-up and automatic-sync
control, while `daecore refresh` is reserved for a rebuild or repair;
`daecore doctor` reports watcher health. Drop-in via `.mcp.json`; no cloud, no API keys, no recurring cost at
query time.

## How Daecore compares

| | mem0 | LlamaIndex | Continue / Cursor `@codebase` | Obsidian | **Daecore** |
|---|---|---|---|---|---|
| Local-only by default | partial | no | no (cloud) | yes | **yes** |
| Markdown-first | no | no | code-first | yes | **yes** |
| Fixed intent-routed MCP recall | no | no | no | no | **yes** |
| Structure-aware parsers | no | partial | no | no | **yes (4 built-in)** |
| Single-user corpus assumption | yes | no | no | yes | **yes (by design)** |

None of those rows alone is novel. The combination — local, structure-aware,
intent-routed, governed recall — is what Daecore is for.

## Install

```bash
pipx upgrade --install daecore  # install the seed, or update it when present
daecore update                   # converge the managed side-by-side runtime
daecore install --host detected --yes  # resolve detected hosts, then bootstrap
```

The three commands are safe to rerun as one bootstrap block. An unchanged
published runtime makes `daecore update` a true no-op, and an already-ready
workspace makes `daecore install` verify and skip current work. Keep the
`daecore update` step: running `pipx upgrade --install` changes the seed environment, while the
managed runtime used by Daecore hosts changes only through the side-by-side
updater. If an in-place package refresh has already replaced the runtime files,
install safely replaces an ownership-proven stale daemon before proving MCP
readiness. Re-running the same installed artifact leaves the serving daemon and
unchanged durable state alone. A bare `daecore update` checks PyPI for the newest
stable release and may cross a major-version boundary because the command itself
is the operator's approval. To install from a reviewed local checkout instead,
run `daecore update --source <local-tree>`.

`daecore update` also works while Daecore is disabled. It completes the owned
file and data updates but leaves the daemon stopped; `daecore enable` restarts and verifies
the updated version later.

`--yes` approves the same already-resolved binary install plan as an
interactive yes. It does not select newly detected Claude/Codex memory
sources; use `--confirm-detected` only when every detected source should be
imported. Install finishes as `ready`, `memory-ready`, or `partial` after a
live daemon + MCP readiness check rather than treating exit alone as proof.

Language note: the release uses the fine-tuned Gemma embedder and Ettin
reranker, evaluated on English material. Non-English content can be indexed;
its semantic retrieval quality has not been qualified. Models are selected
by the release, not by per-install configuration.

<details>
<summary>GPU acceleration and execution profiles</summary>

Daecore runs one release-registered **execution profile** per installation:
CPU, Vulkan, or CUDA. A new install resolves the supported profile for the
machine automatically — headless installs included — with fixed rules:
Windows or Linux x64 with supported NVIDIA hardware gets CUDA,
Windows or Linux x64 with a supported AMD or Intel GPU gets Vulkan, and everything
else (no GPU, Windows ARM, macOS today) gets CPU. Every required model bundle is
downloaded, verified, and probed before the install reports ready. The base
install finishes its approved work before replacing its own runtime; a corpus
provider change then re-embeds existing chunks and switches runtime/index as
one recoverable pair. If accelerated setup cannot download, install, or verify,
the installation keeps its safe active profile (CPU on a new install), reports
acceleration as **unfinished** (install exits `4`, not `0`), keeps resumable
downloads, and names the one repair: `daecore update --accelerator auto`.
Pass `daecore install --accelerator cpu` to decline acceleration explicitly.

CUDA accelerates Gemma embedding, Ettin reranking, and both GLiClass
classification roles. Vulkan accelerates bulk Gemma embedding and GLiClass
classification, plus Ettin reranking with a separate FP32 graph sharing the CUDA
weights. Query embedding and asynchronous write classification use CPU. The CPU
profile skips Ettin, with that fact attached to search results.

Each installation uses one accelerator runtime plus CPU support. Choosing
Vulkan does not also install CUDA. Installation and update notices explain the
actual role placements and recommend CUDA on compatible NVIDIA hardware.

Batches follow available memory within the model's qualified limits. Accelerator
sessions take turns for one native batch and CUDA releases unused working memory
afterward, so background work does not retain the whole device. CPU admission and
classification keep their measured one-row ceilings. Allocation failures reduce
the pending batch; a failure at one row stays visible.

```bash
pipx upgrade --install daecore
daecore update

# Change the profile only when intended:
daecore update --accelerator auto  # re-resolve for this machine
daecore update --accelerator vulkan   # Vulkan
daecore update --accelerator cuda  # NVIDIA CUDA
daecore update --accelerator cpu   # decline acceleration
```

Bare `daecore update` preserves the recorded profile. An explicit
`--accelerator` builds a fresh candidate runtime, verifies the provider with
a real execution check, prepares the models **through the candidate before
any pointer moves**, then activates it under one recovery record, verifying
the result before it commits and restoring the previous runtime
automatically if that check fails. A change to
corpus embedding execution never activates over the existing index: the update
rebuilds the index through the candidate, under the same recovery record,
before the new runtime serves. `daecore status`
shows a bounded model-serving posture, and `daecore doctor --verbose` shows
the active profile, per-role placements, and any pending or degraded state.

</details>

<details>
<summary>Local-only Daecore home</summary>

Daecore stores generated memory and daemon/runtime state under
`~/.daecore` by default. `daecore install` refuses network filesystems,
cloud-backed reparse points, and paths whose safety cannot be verified.
It also flags names associated with sync providers such as OneDrive,
Dropbox, or Google Drive because those layers can break the file
consistency guarantees Daecore relies on.

Move `DAECORE_HOME` to a local-only path before install. The
`--force-virtualized-fs` option overrides only the folder-name advisory;
it never overrides a network, cloud-tagged, unknown, or indeterminate
filesystem. Doctor keeps reporting the persistent
`fs_virtualization_acknowledged` warning after an advisory override.

</details>

<details>
<summary>Moving to another machine, and same-installation checkpoint restore</summary>

Moving memory to a new machine is a direct transfer between two installed
Daecores on the same LAN or VPN; nothing is written to a decrypted file.

On the new machine, install Daecore and register a workspace, but transfer
before consenting to that machine's detected Claude or Codex sources or writing
new memory. The destination must still be empty because transfer never merges.
Then run (a registered workspace is required because received memory is
projected into the retrieval index):

```bash
daecore store import receive.json --listen 192.168.1.20
```

This creates `receive.json`, prints the address it is listening on and a
**recipient fingerprint**, and waits. Copy `receive.json` to the source
machine and run:

```bash
daecore store export receive.json
```

Export shows the same recipient fingerprint and asks you to confirm it
before it reads any memory. Once both terminals show the same **transfer
fingerprint** and the destination confirms it, the transfer streams over an
encrypted connection pinned to that request, is published as one
transaction, verified from a fresh process, and the request is consumed.
Re-running `store import` with the same receive file resumes an interrupted
transfer; a request expires after 24 hours.

The old device's Claude, Codex, and other agent memory arrives as ordinary
Daecore memory. On the new machine there is no file behind it to refresh it and
no source to correct it at, so keeping it as a mirror would leave you with
evidence you could never fix or delete. Instead it becomes memory you own: you
can annotate it, correct it, merge it, pin it, and permanently forget it, and
it goes dormant on the ordinary schedule measured from when the old device
first saw it. Each memory says where its wording came from. Several
near-identical notes become one memory through the same bounded note and
alternate-wording FIFOs used by ordinary writes.

Documents and other absorbed sources do not move. After the transfer, run
`daecore absorb` for the repositories you want on this machine and
`daecore sources` to connect this machine's own Claude and Codex sources.
Those are separate sources with their own records; connecting them never
overwrites what arrived.

Use `daecore store backup daecore-backup/` to create an encrypted checkpoint
of canonical generated memory, assurance state, and the wrapped key material
needed by the same installation. Derived indexes, corpus files, models, logs,
and scratch are deliberately excluded. Each encrypted store is copied from a
pinned SQLCipher snapshot and independently opened and compared before the
checkpoint is published. Restore with:

```bash
daecore store restore daecore-backup/
```

Restore first renders the exact replacement plan from the checkpoint's signed
manifest, including the number of stores and records, and requires approval.
There is no `--force` path. It then holds the external maintenance lease and
installation daemon lock, verifies the approved checkpoint again, replaces
canonical state, and rebuilds a clean derived index before reopening Daecore.
Any failure restores the exact prior canonical and index state. If automatic
rollback itself fails, the sole recovery snapshot is preserved and the owning
recovery action is reported. Retired full-index backup directories are left
untouched but are not accepted by this unreleased clean break; create a current
checkpoint before relying on restore.

Do not use `cp -r ~/.daecore/` as a backup. That directory can contain
host-specific runtime state, SQLite WAL sidecars, model artifacts, and
files being written concurrently.

</details>

## 90-second quickstart

```bash
cd your-project/
pipx upgrade --install daecore  # safe for first install and later updates
daecore update                  # no-op when the managed runtime is current
daecore install --host detected --yes  # verifies and skips already-current work
daecore search "how to handle webhook signatures"
daecore reports stats           # inspect index and runtime health
```

`daecore install` runs the normal bootstrap path and discovers the source
layout by convention. Repository-local `daecore.toml` or `.daecoreignore`
files are unsupported leftovers: first intake refuses them so they cannot
silently change the installation. The stable workspace stanza lives in the
sole operator authority, `~/.daecore/daecore.toml`; see
[`docs/configuring.md`](docs/configuring.md).

`ready` means daemon, MCP, and a populated corpus index were verified.
`memory-ready` means daemon, MCP, and generated memory are usable but no
indexed corpus is available yet. `partial` names deliberate operator-selected
skips; a required step or readiness-proof failure reports `failed` instead.

See [`docs/quickstart.md`](docs/quickstart.md) for the longer walkthrough and [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md) for optional source-layout patterns that make recall easier to maintain.

## Wire into an MCP host

Add to your project's `.mcp.json`:

```json
{
  "mcpServers": {
    "daecore": {
      "command": "daecore-mcp"
    }
  }
}
```

Restart your MCP host. The MCP recall surface is fixed and hand-built: `recall` (one relevance pass over source documents and generated memory together, shaped for reading by `focus`), `timeline` (date-ordered evolution), `recent_context` (zero-query recency over corpus + written + imported memory, derived excluded), `inspect` (one exact returned id, or with `links` every connection around it), `explore_link` (follow the citations and written links around one returned item), `browse` (exact search without relevance: words or whole identifiers in the own text of memory and source passages, and closed metadata filters), and `fetch_stats` (exact counts and attribution coverage), plus `remember`, `annotate_memory`, `supersede_memory`, `merge_memories`, `revert_correction`, `update_citations`, `health`, and read-only `daecore://...` inventory resources. `daecore://capabilities` explains when each shipped family helps, when it does not, which operations are registered through MCP, whether an operator-mediated path exists, and which optional families are unavailable. Adding a `[[workspace."ws-id".sources]]` entry to `~/.daecore/daecore.toml` controls what gets indexed; it does not create a new tool.

Every MCP write requires `model`: check available current-request or active-session metadata for the exact authoring model, or use explicit `null` when unknown. Codex also sends its model with each call, which Daecore records as evidence for that call. Daecore records its source and the caller's declaration in the write history; disagreements are visible, and later contributors do not replace the original creator. Missing evidence produces a nonblocking notice. Host reports are provenance, not verified model identity. This requirement applies only to MCP writes.

Memory writes are safe to retry. After a timeout or lost response, repeat the
identical call: within an hour, the same tool with the same arguments from the
same agent and workspace returns its committed outcome, marked as a replay,
without another write. After the hour an identical call is a new action.
Responses disclose when the named state changed or became unavailable. Erased
or inaccessible identifiers are withheld. The relay does not automatically
retry ambiguous writes.

The MCP write surface is intentionally narrow. `remember` writes generated memory to the portable user-home store and conflict tools write lifecycle events. Index rebuild remains an operator action through `daecore refresh`; no MCP tool or environment escape hatch grants that authority to an agent.

## CLI commands

| Command | Purpose |
|---|---|
| `daecore install (--host NAME ... \| --host detected \| --plan FILE) [--yes] [--confirm-detected]` | Bootstrap config, models, host setup, workspace intake (`absorb`), refresh, and doctor; verifies daemon + MCP before reporting readiness |
| `daecore setup` | Connect or repair Daecore in selected AI agent hosts; all managed integration is user-scoped and no project files are written |
| `daecore status [-v] [--watch] [--json]` | Show installation state, usable-memory and workspace totals; watch until Ctrl-C without stopping observed work |
| `daecore sync [--auto \| --off]` / `daecore sync connect SOURCE` / `daecore sync disconnect SOURCE` | Catch up every enabled corpus workspace and consented native-memory mirror, inspect source state, or control automatic synchronization and later consent |
| `daecore store import RECEIVE_FILE --listen HOST[:PORT]` | Wait for another installation's memory on an empty destination |
| `daecore store export RECEIVE_FILE` | Send this installation's memory to the waiting destination |
| `daecore store backup DIR` | Create an encrypted canonical-state checkpoint at an unoccupied destination |
| `daecore store restore DIR` | Restore a canonical checkpoint and rebuild the derived index |
| `daecore forget MEM_REF \| --workspace WORKSPACE \| --all [--yes]` | Permanently erase owned memory after exact typed confirmation and a fixed 24-hour delay; executed erasure cannot be restored by any Daecore path |
| `daecore forget status [REQUEST]` / `daecore forget undo REQUEST` | Inspect open erasure requests, or cancel one completely while it is still pending |
| `daecore search QUERY [-n N] [-w WORKSPACE \| --all] [--type memory\|corpus] [-v] [--json]` | Search corpus and memory through the daemon's same fused ranking authority as MCP recall; default 10, maximum 50 |
| `daecore search --inspect REFERENCE [--include-bodies] [--cursor TOKEN] [--json]` | Inspect one exact `mem_`, `imp_`, or `corp_` result without rerunning search or mutating state |
| `daecore reports stats [-w WORKSPACE \| --all] [--json]` | Read corpus-generation truth for one workspace or all workspaces |
| `daecore sources [-w WORKSPACE] [--path PATH \| --all] [--json]` | Show source connections and stored file decisions; --all requires -w WORKSPACE |
| `daecore reports memory [--json]` | Read content-free owned/imported memory, corpus projection, history, relationship, activity, safety, and storage totals |
| `daecore reports audit` | Read assurance and governance history |
| `daecore doctor` | Run full installation checks; show problems and next steps. Exits 1 for failed or incomplete checks, 0 for attention alone |
| `daecore uninstall [--yes] [--purge --confirm-purge PURGE]` | Remove host wiring and the system while preserving the encrypted memory bundle; purge requires typed intent |
| MCP `recall(QUERY)` | Rank source documents and generated memory together into one flat evidence packet |
| `daecore remember TEXT` | Write or reaffirm generated memory |

Set `DAECORE_SHOW_DEV=1` to include hidden developer/diagnostic verbs in
top-level help and hidden governance verbs in `daecore memory --help`.
Hidden verbs remain callable by name.

Evaluation is a source-tree development job, not an installed Daecore command.
The repository keeps its governed harnesses and fixtures under
[`eval/`](eval/README.md), with reusable memory scoring under `daecore.eval`,
which the published package leaves out.
The retired assessment-derived training export and live context-bundle capture
have no hidden replacement. There is no forgetting sweep to schedule:
dormancy is a derived deadline read at query time. Historical coactivation
edges remain readable, but there is no current producer or synthesis task;
agents use `merge_memories` for an explicit reversible consolidation.

`recall` returns one flat packet in one shared relevance order. It exposes each result's origin, governance, and lifecycle labels instead of inventing a cross-channel authority score (the id prefix `mem_` / `imp_` / `corp_` already says who owns it), and it does not group the channels — a source document and a generated memory each appear at the rank they earned, so a disagreement between them is visible rather than filed away in separate sections.

Recommended agent loop: before non-trivial planning, review, debugging, or implementation, call `recall` with the question you actually have, using `focus` when one reading of the evidence dominates (`decision`, `constraint`, `mechanism`, `procedure`, `trap`); reach for `timeline` when the need is chronology rather than relevance. One faithful question beats a fan-out of speculative ones. After discovering a durable reusable trap, pattern, decision, constraint, observation, or handoff state, call `remember`, citing the exact ids a read tool returned when the finding rests on them; being surfaced is read-only and does not by itself make a memory longer-lived. When a memory's body is still right but its evidence changed, call `update_citations` with the token the last write or `inspect` returned. If generated memory conflicts with canonical corpus evidence, investigate evidence, recency, and provenance. If the memory is wrong or stale, call `supersede_memory` to retire or replace it (reversible at any time via `revert_correction`); to fold several duplicate or fragment memories into one corrected record, call `merge_memories` (one atomic, reversible N→1 consolidation). If the original memory remains coherent but needs additional context, call `annotate_memory` with the note and any supporting citations. Notes can be edited or withdrawn using their current revision from `inspect`; retained versions remain history. The annotation preserves the original body and does not classify or reactivate it.

Corpus excerpts (`corp_`) are indexed snapshots. `inspect` provides the complete
stored source path and available workspace location; it reads the same snapshot.
When currency or a conflict matters, use the host's file, browser or connector
tools to check the actual source. Repair a wrong source claim within existing
authority and verify the edit itself; sync indexes the change automatically, so
recall may briefly show the older snapshot. If the source already changed, rely
on its current content. If access or ownership blocks repair, report the
unresolved conflict and avoid relying on the disputed claim. Memory mutations
cannot correct corpus content.

The checked-in context-composition baseline lives in `eval/fixtures/memory_context/golden.jsonl`, `eval/fixtures/memory_context/bundles.baseline.json`, and `eval/fixtures/memory_context/baseline.json`. Treat it as a small regression fixture for the composer, not as a broad model-quality benchmark. Run and extend it through the repository's evaluation tooling, not through the installed CLI.

## Universal parser

Daecore's parser is fully automatic. There is no `parser =` field for users to set — shape detection runs at index time and requires no configuration. Each file's structure is classified and chunked accordingly.

The detected shapes (informational; not user-configurable) are:

| Detected shape | What it looks like |
|---|---|
| `dated_entries` | Date-stamped bullet logs: `- TYPE (YYYY-MM-DD): body` (e.g. lessons files) |
| `dated_incidents` | Dated `## YYYY-MM-DD - Title` headings with `- **Label:**` sub-bullets (e.g. error/incident logs) |
| `titled_sections` | H1 doc-title + H2 sections, with optional YAML frontmatter (e.g. ADRs) |
| `sections` | Generic `## H2` markdown (e.g. operational runbooks) |
| `jsonl_records` | Declared `.jsonl` or `.ndjson` sources — one record per line |
| `plaintext_blocks` | `.txt` and unrecognised formats — paragraph-chunked |

For dated-entry files, `[sources.parser_options] labels = [...]` restricts which `TYPE` values are indexed. See [`docs/configuring.md`](docs/configuring.md) for source configuration.

See [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md) for optional corpus-layout patterns: the four logical shapes a maintained AI knowledge corpus often contains and why splitting them improves retrieval quality.

## Architecture (one-paragraph)

Local corpus → parser → a shared SQLCipher index with compact vectors and encrypted Tantivy keyword data. An atomic pointer selects the published index generation. Queries use BM25 + dense RRF fusion, then the default-on cross-encoder reranker under CUDA and Vulkan; `DAECORE_RERANK_MODE=off` disables it, while CPU preserves fusion order and reports that posture. Every index generation uses a domain-separated installation key. Generated memory is canonical in one installation-global SQLCipher `store.enc` database and projected into the shared index. The English-focused release stack is fixed: `daecore/embeddinggemma-300m-memory-ft-v2` for embedding, `daecore/ettin-150m-memory-reranker-ft-v1` for reranking, and the registered Daecore classifier bundle. Model changes ship as a tested Daecore release rather than a per-install configuration choice.

Full details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Documentation tree

| Doc | What it covers |
|---|---|
| [`docs/quickstart.md`](docs/quickstart.md) | Fastest path from zero to first useful query |
| [`docs/cli-approvals.md`](docs/cli-approvals.md) | `--yes`, typed purge intent, dry-run, and install readiness contracts |
| [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md) | Optional source-layout patterns — four logical shapes, archive-rotation threshold |
| [`docs/configuring.md`](docs/configuring.md) | The configuration authority, workspace sources and ignore policy, and save reactivity |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | Cryptic-error → fix table |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Durable architecture description |
| [`LIMITATIONS.md`](LIMITATIONS.md) | Explicit non-goals — single-user, English-focused default models, ~50K-100K chunk practical ceiling, local parser-bounded source watching |

## At-rest encryption

SQLCipher is a base runtime dependency, and generated memory plus every
retrieval-index generation are encrypted unconditionally. There is no
plaintext storage mode or encryption toggle. The memory authority uses a fixed
installation-global derivation; the shared index uses a separate global
derivation from the same operator master key. `remember` commits the canonical
record and a payload-free projection outbox entry atomically, so no plaintext
application write queue is required. A missing or wrong key starts a locked
diagnostic/control plane and refuses content-bearing tools and resources.
Retired plaintext-store artifacts are reported and refused, never opened as a
second backend. Daemon control state and local query/event logs remain
plaintext and are not part of the memory/index encryption claim. Operators
retain control via `daecore store backup` (a same-host encrypted backup),
`daecore store import` / `store export` (a direct, fingerprint-confirmed
transfer to another installation that never writes a decrypted file), and
`daecore forget`. Nothing leaves the machine except through that explicit
transfer; the operator's keychain is the trust root.

## License

[Apache-2.0](LICENSE).
