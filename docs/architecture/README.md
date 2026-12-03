# Architecture

Daecore connects your agent to indexed documents and saved memory through a
shared local service. Documents supply source passages; memory holds saved
findings and their history. Search brings eligible evidence from both into one
ranking while keeping its identity and source visible. Start with
[how search works](search.md) for the query path and
[how memory works](memory.md) for saving, corrections and imports.
Continue with the deep dives on [storage](storage.md),
[documents](documents.md), [discovery](discovery.md) and [chunking](chunking.md).

## The parts of a running installation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/system-dark.svg">
  <img src="../../assets/diagrams/system-light.svg" alt="The parts of a running installation. Each agent app starts a relay, which speaks MCP over stdio to the app and reaches the service over loopback with pinned TLS; the command line reaches the service the same way, without a relay. One service per installation runs the tools, saved memory, indexing and search, starts on demand and stops 30 seconds after its last connection ends. Memory writes the encrypted saved-memory store, and the encrypted index holds a copy of saved memory beside the passages indexing takes from your files. Search reads the index. Search and indexing use the model workers, one for GPU sessions and one for CPU sessions, and indexing sends PDF, Word, PowerPoint and HTML files to a sandboxed decoder with time and memory limits; both are child processes of the service." width="911">
</picture>

- **Agent apps and the relay.** Each agent app starts its own relay when it
  opens its MCP connection. The relay speaks MCP over stdio to the app and
  forwards each request to the service. It uses only Python's standard library
  and is kept outside the versioned runtime, so it stays connected while an
  update replaces the service.
- **The connection.** The relay reaches the service on the loopback address
  over TLS 1.3, pinned to the certificate the running service published. Each
  request carries a single-use ticket derived from a secret that the service
  creates for each run and that never crosses the connection. A listener that
  cannot prove it holds that secret receives no content.
- **The command line.** `daecore search` asks the running service the same
  way, without a relay. Maintenance commands such as `daecore update` and
  `daecore memory restore` pause the service and work on its files.
- **The service.** One service per installation owns the tools, saved memory,
  indexing and search. It starts on demand and stops 30 seconds after its last
  connection ends, unless `[daemon] keep_running` is set.
- **Child processes.** The embedding model and the reranker run in model
  workers, one for GPU sessions and one for CPU sessions, so a crash inside a
  model library ends a worker and not the service. Search, indexing and the
  publication of saved memory all use them. Indexing sends PDF, Word,
  PowerPoint and HTML files to a decoder, a child process that the operating
  system confines: it reads only its own program files and, on Windows, what
  the system grants to every app; it cannot write files, reach the network or
  start a process; and it has a time limit for each document and a 512 MiB
  memory limit. Daecore checks these protections on the running system and
  decodes nothing while one fails. Windows is the tested platform; on Linux
  and macOS the confinement may work but has not been fully tested.
- **The stores.** Saved memory lives in one encrypted store and is the source
  of truth for what agents saved. The index is encrypted too. It holds passages
  from your files and a searchable copy of saved memory, and it can be rebuilt;
  saved memory cannot. [Storage and recovery](storage.md#which-files-own-the-data)
  covers both.

## From your agent to the service

The standard host connection uses a small relay between the host's MCP stream
and the daemon. The relay discovers the service's capabilities, forwards
requests and stamps its launch directory on them. It avoids loading the
compiled search and model libraries, allowing that connection process to survive
replacement of the managed runtime. The daemon owns the actual tools and their
serving resources; the relay does not implement a second memory store or search
pipeline.

Launchers and the application share a standard-library-only runtime admission
module. Each enrolled managed process holds its environment through process exit, and
launchers pass that protection into children before Python starts. Cleanup
can retire an environment only after those users and its recovery references
have ended. The standalone launcher copies are generated from the same owner.

An application factory receives fixed agent capabilities from its caller before
registering the public tools and checking the public inventory. The shared
capability value lives in `agent_use`; each application owns its argument
validators, descriptions, instructions and discovery resources. Constructing a
second application cannot change the first one's contract. Tool handlers
validate requests and call the shared read or memory services. This keeps the advertised interface
connected to the implementation without making every internal helper a public
tool. Use the generated [MCP reference](../reference/mcp-tools.md) for arguments and
responses, and the [CLI reference](../reference/cli.md) for command syntax.

The dependency-free `link_contract` module owns link kinds, directions and
citation-condition names shared by filters and tools. Graph links retain their
writer and target identities; traversal steps separately describe the direction
and item followed from a selected file, heading, passage or memory. Map walks,
root counts and detailed inspection consume that same traversal context.

The `read_vocabulary` module is the one list of what exact reads select and
group by: each field with its shape, the kinds of record that carry it and its
allowed values. The filter compiler, the grouping dimensions and the argument
types served to agents are built from those rows, so a field is declared once. It also names
the keys of a request. One compiler under `server/reads` turns a written
request into the selection, order, grouping and optional parts that a list or
a count reads, for agents and for programs such as memory health alike.

## A shared serving lifetime

One serving context owns the searcher, model resources, memory store, file
watchers and background memory publication work. Resources can be prepared
lazily or warmed outside a request. If a required search component is still
cold, the service can report a retryable warm-up condition; an unavailable
reranker can instead permit the documented search fallback. A listening process
is therefore not, by itself, proof that every read path is ready.

The daemon's lifetime follows authenticated attachments and work in progress.
After the final attachment ends and work finishes, an idle grace period allows
it to stop. The keep-running setting can retain it after a demand start. On
shutdown, the serving context stops watchers and new work, waits for accepted
work to finish, then stops the publication worker and closes owned resources.
Cleanup failures are reported and retained for another close attempt instead of
being treated as completed shutdown.

## Scope belongs to each request

The request's working directory selects the deepest matching registered
workspace by default. Explicit workspace selectors can widen document searches
when needed. There is no daemon-wide “current workspace” borrowed from whichever
host connected first. Two hosts can share the daemon while keeping their
document scopes separate. If a usable workspace cannot be resolved, document
search is excluded with a notice rather than silently widened. A readable,
empty registry is a normal memory-only setup: it selects no documents and
needs no unresolved-workspace notice.

Saved memory is installation-wide. Its originating workspace is attribution,
not a visibility boundary or ranking boost. Imported memory has additional
source-consent checks, and retired or otherwise ineligible records are excluded
before search selection. These distinctions let a reusable decision travel
across workspaces without treating every document in every workspace as part of
every query.

## Settings and package boundaries

The dependency-free `runtime_contracts` module owns accelerator mode names,
runtime pins and repair commands shared by setup, update, inference and Doctor.
Hardware probes and execution-profile selection remain in inference.

Document extraction owns decoding and source locations. Its providers
run in a confined child shared by a workspace batch. Setup and update verify the
reader's operating-system sandbox. The daemon repairs its enrollment in the
background. While the reader is unavailable, previously indexed passages stay
searchable, new or changed documents wait, and Doctor reports the cause.
The installation pins the selected runtime while its reader is active. CLI
commands and the background daemon share the same activation and level checks.
The parent sends captured bytes and reads the
numbered replies through pipes. The native document reader validates each
decoded document and passes its text and structure to ingestion for indexing.
The extraction package uses the shared process and work-lifetime
helpers, while byte-capture limits remain
in the low-level input-budget module. Source resolution propagates decoder
failures so an incomplete discovery pass cannot replace existing indexed content.

The installation settings file controls service and workspace source policy;
the workspace registry records registered locations. The running service uses
its resolved configuration rather than the directory that happened to launch
it. Ordinary configuration reads can use a validated last-accepted copy when an
edited file is invalid. Operations that must check the active file exactly,
such as update, refuse the invalid file instead. With no usable configuration,
the error is reported rather than silently replacing established settings with
defaults. See [settings and workspace sources](../configuring.md).

The Python application package owns the CLI, MCP application and coordination
of search and memory work. Its matching `daecore-core` companion supplies compiled
storage and retrieval components, and starts the decoder inside the operating
system's sandbox. The relay is kept separate from those compiled dependencies. Within the application, the saved memory record and its history
are distinct from the search entry published from them: a completed save can
precede search visibility, and current-record checks prevent stale search
entries from reviving retired memory.

One base module owns content-free stage timings. Storage reader acquisition,
retrieval stages and model admission share its collector for a tool call, and the
tool guard carries that collector into its worker. Each file update has a collector
of its own for its stages, from opening the index to writing the file's passages.
Health reports the bounded process windows. Timings do not change storage, ranking
or execution admission.

Captured evidence dates share their vocabulary and calendar display in
`evidence_dates`. That owner reads no storage or memory state. Memory's origin
rules choose its source-written or save time; source projection keeps file and
passage observation clocks bound to their own bytes. Readers carry those facts
with their captured text instead of looking them up again while rendering.

Workspace name observations reuse discovery's traversal and ignore rules and
the parser's declared-source membership. The scheduler invokes `retrieval.name_scan`
in the background; `storage.index.name_inventory` owns its encrypted file cache
and completion records. `name_presence` owns code-file eligibility and exact
matching, while `named_references` extracts candidates from written memory.
Incomplete scans supply no absence evidence. These observations do not change
search ranking or recall returns.

Disk admission shares one standard-library-only helper for free-space
observations and requirements grouped by volume. Each operation owns its
required bytes, safety margin and response to missing capacity information.
An incomplete estimate cannot prove that the work fits, and an observation
does not reserve space against other writers.

Scheduled and pressure-triggered cleanup share the same artifact owners,
including model downloads. A known shortfall permits one eligible cleanup pass
and a fresh measurement, only under the caller's admitted deletion authority.
Read-only checks and offline phases that forbid deletion refuse the shortage.
Checkpoint source capture, publication and update rollback copies assess their
own additional allocation before copying. Existing recovery material remains
protected and already contributes to the volume's observed used space.

For setup and daily use, follow [first use](../quickstart.md) and
[ongoing use](../usage.md). The [environment reference](../reference/environment.md)
describes supported environment settings, and
[troubleshooting](../troubleshooting.md) explains what to check when connection,
readiness or publication fails.
