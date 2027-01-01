# Architecture

When you edit a guide, Daecore updates its search index. If you change a
passage that an agent cited, Daecore flags the citation and leaves the
saved decision intact. The next agent sees the warning and can compare the
saved explanation with the current guide.

One local service connects the agents you use. It keeps saved decisions and
their history separate from the search index. At query time, it ranks
memories and document passages together and identifies where each came from.

Start with [how search works](search.md) to follow a question through the
service or [how memory works](memory.md) to follow a decision through a
correction.
Continue with the deep dives on [storage](storage.md),
[documents](documents.md), [discovery](discovery.md) and [chunking](chunking.md).

**On this page:** [Running parts](#the-parts-of-a-running-installation) · [Agent to service](#from-your-agent-to-the-service) · [Scope](#scope-belongs-to-each-request) · [Service lifetime](#the-service-starts-on-demand-and-stops-when-idle) · [Updates](#an-update-never-pulls-a-runtime-from-under-a-process) · [Settings and packages](#settings-and-packages) · [Shared owners](#shared-owners)

## The parts of a running installation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/system-dark.svg">
  <img src="../../assets/diagrams/system-light.svg" alt="The parts of a running installation. Each agent app starts a relay, which speaks MCP over stdio to the app and reaches the service over loopback with pinned TLS; the command line reaches the service the same way, without a relay. One service per installation runs the tools, saved memory, indexing and search, starts on demand and stops 30 seconds after its last connection ends. Memory writes the encrypted saved-memory store, and the encrypted index holds a copy of saved memory beside the passages indexing takes from your files. Search reads the index. Search and indexing use the model workers, one for GPU sessions and one for CPU sessions, and indexing sends PDF, Word, PowerPoint and HTML files to a sandboxed decoder with time and memory limits; both are child processes of the service." width="911">
</picture>

- **Agent apps and the relay.** Each agent app starts its own relay when it
  opens its MCP connection. The relay speaks MCP over stdio to the app and
  forwards each request to the service. It is a small Rust program kept outside
  the versioned runtime, so it stays connected while an update replaces the
  service. A Python helper installed beside it finds Daecore's folder and starts
  the service when needed; it never reads the app's requests.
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
  publication of saved memory all use them. When the CPU runs every model, the
  service stops that worker after 30 minutes without use, and the next use
  starts it again. Indexing sends PDF, Word,
  PowerPoint and HTML files to a decoder, a child process that the operating
  system confines: it reads only its own program files and, on Windows, what
  the system grants to every app; it cannot write files, reach the network or
  start a process; and it has a time limit for each document and a 512 MiB
  memory limit. Every change tests this confinement on Windows, Linux and
  macOS.
- **The stores.** Saved memory lives in one encrypted store and is the source
  of truth for what agents saved. The index is encrypted too. It holds passages
  from your files and a searchable copy of saved memory, and it can be rebuilt;
  saved memory cannot. [Storage and recovery](storage.md#which-files-own-the-data)
  covers both.

On Linux and macOS the decoder confines itself each time it starts. On Windows
it runs in an app container that stays on the device, and Daecore lets that
container open a private copy of the decoder and the Python it runs on. The
service repairs these in the background, and sets them up again if someone
deleted, moved or restored Daecore's folder by hand.

Setup and update check the decoder's sandbox, and the service checks it again on
the running system. While a protection cannot be confirmed, Daecore decodes
nothing: passages read earlier stay searchable, new or changed documents wait,
and Doctor reports the cause.
The command line and the service apply the same checks, and the installation
keeps the selected runtime pinned while its decoder is in use.

## From your agent to the service

The relay stands between the agent app's MCP stream and the service. It
discovers the service's tools, forwards each request and stamps it with the
folder the relay was started in, which is how a request selects its workspace.
It loads none of the compiled search and model libraries, which is what lets it
survive an update to the managed runtime. The service owns the tools and
everything they use; the relay keeps no memory store or search pipeline of its
own.

When the service starts, it registers the public tools from one fixed
description of what agents may do, then checks them against the published
inventory, so the tools an agent sees always match the implementation. Each tool
validates its arguments and calls the shared read or memory services; internal
helpers never become tools. The generated [MCP reference](../reference/mcp-tools.md)
lists every argument and reply, and the [CLI reference](../reference/cli.md)
gives command syntax.

## Scope belongs to each request

By default, the folder a request comes from selects the deepest registered
workspace that contains it. A request can name workspaces explicitly to widen a
document search. There is no service-wide "current workspace" borrowed from
whichever agent app connected first, so two apps can share the service while
keeping their document scopes separate.

- If no usable workspace can be resolved, document search is left out with a
  notice rather than silently widened.
- A readable, empty workspace registry is a normal memory-only setup: it selects
  no documents and needs no such notice.

Saved memory is installation-wide. The workspace a memory was saved from is
attribution, not a visibility boundary or a ranking boost. Imported memory also
passes source-consent checks, and retired or otherwise ineligible records are
excluded before search selects anything. A reusable decision therefore travels
across workspaces, without every document in every workspace joining every
query.

## The service starts on demand and stops when idle

One serving context owns the searcher, the model resources, the memory store,
the file watchers and the background work that publishes saved memory to the
index. Resources can load on first use or warm up before a request arrives.
While a required search part is still loading, a request can get a retryable
warm-up reply; when only the reranker is unavailable, search can use its
[documented fallback](search.md#rerank-when-the-selected-profile-supports-it).
A service that accepts connections is therefore not, on its own, proof that
every read is ready.

The service stays up while an authenticated connection is open or accepted work
is running. Once the last connection ends and its work finishes, an idle grace
period lets it stop; `[daemon] keep_running` keeps a service started on demand
running instead. On a normal stop it ends the watchers, refuses new work, waits
for accepted work to finish, then stops the publication worker and closes what
it owns. A failure while closing is reported and kept for another attempt,
never treated as a completed shutdown.

When you sign out or restart the computer, the system may allow only a few
seconds. The service then closes saved memory and exits without waiting for the
rest.

A start checks every row of saved memory. If the last stop closed it, and
neither the file nor Daecore's version has changed since, reads begin at once
and the check runs beside them. Saves wait for the check to finish. After a
crash, a stop that ran out of time or any change to the file, the check comes
first.

## An update never pulls a runtime from under a process

An update installs a new managed runtime beside the running one. The `daecore`
command, the relay's helper and the application share one standard-library
module that enrolls each new runtime before its first process starts and tracks
which processes use it.
Every managed process holds the runtime it started from until it exits, and a
launcher passes that hold to its child before Python starts, so the child is
never unprotected. Cleanup retires an old runtime only after those processes
have ended and no recovery record still refers to it. The copies in the command
and the helper are generated from the same module.

## Settings and packages

The installation settings file controls the service and each workspace's source
rules; the workspace registry records where the workspaces are. The running
service uses its resolved configuration, not the folder that happened to start
it.

- Ordinary reads can use a validated copy of the last accepted settings when an
  edited file is invalid.
- Operations that must check the active file exactly, such as update, refuse an
  invalid file instead.
- A damaged or missing workspace registry is read from its last good copy, and
  the running service puts it back by itself.
- With no usable configuration, the error is reported rather than replacing your
  established settings with defaults.

[Settings and workspace sources](../configuring.md) lists every setting and
when it takes effect.

The Python application package owns the command line, the MCP application and
the coordination of search and memory work. Its matching `daecore-core` package
supplies the compiled storage and retrieval components and starts the decoder
inside the operating system's sandbox. The relay stays free of both. Within the
application, a saved memory record and its history are kept apart from the
search entry published from them: a save can finish before it is searchable,
and a check against the current record stops a stale search entry from bringing
back a retired memory.

## Shared owners

A few small modules each own one rule that several parts share, so a change to
that rule lands in one place:

| Owner | What it owns |
|---|---|
| `runtime_contracts` | Accelerator mode names, runtime pins and the repair commands that setup, update, inference and Doctor share. Hardware probes and the choice of execution profile stay in inference. |
| `agent_use` | The fixed description of what agents may do. Each MCP application receives it before registering its tools, so building a second application cannot change the first one's contract. |
| `link_contract` | Link kinds, directions and citation-condition names, shared by filters and tools. Links keep their writer's and target's identities, and a walk records the direction and item it followed from each file, heading, passage or memory. |
| `read_vocabulary` | What exact reads select and group by: each field's shape, the records that carry it and its allowed values. The filter compiler, the grouping dimensions and the argument types agents see are all built from it. |
| `server/reads` | One compiler that turns a written request into the selection, order, grouping and optional parts of a list or a count, for agents and for programs such as memory health alike. |
| `stage_timings` | Content-free stage times for a tool call or a file update. |
| `evidence_dates` | The vocabulary and calendar display of evidence dates. It reads no stored state. |
| `disk_capacity` | Free-space readings grouped by volume. Each operation sets its own requirement, margin and response to missing information. |
| `artifact_cleanup` | Scheduled and low-space cleanup, model downloads included. |

**Stage times.** A tool call records how long it waited for a worker, a reader
and the model queue, and how long query embedding, search, reranking and its
reply took. A recall also records how many forms of the question it searched.
The times go into the call's record in `mcp_events.jsonl` and into a rolling
window that `health` reports, with no query text. A file update records its own
stages, from opening the index to writing the file's passages. These logs
describe where the time went. During a search, the reranker separately measures
its processing speed to [fit its work into the request](search.md#rerank-when-the-selected-profile-supports-it).

**Dates.** Memory's origin rules choose its source-written or save time, and a
file's and its passages' dates come from the bytes that were read. Readers carry
these dates with the text they captured instead of looking them up again.

**Code references.** In the background, Daecore notes which files each workspace
holds, so it can flag a saved memory that names a file which has disappeared.
The scan (`retrieval.name_scan`) reuses discovery's walk and ignore rules and
keeps an encrypted cache (`storage.index.name_inventory`). It lists files and
never opens them. `named_references` finds the files a memory's text names, and
`name_presence` matches them exactly. An incomplete scan proves no file absent,
and these observations never change search ranking or recall returns.

**Disk space.** An incomplete estimate cannot prove that work fits, and a reading
does not reserve space against other writers. A known shortfall allows one
eligible cleanup pass and a fresh reading, only where the caller may delete;
read-only checks and offline phases that forbid deletion refuse the shortfall
instead. Backups, index publication and update rollback copies each check
their own extra space before copying, and existing recovery material stays
protected.

For setup and daily use, follow [first use](../quickstart.md) and
[ongoing use](../usage.md). The [environment reference](../reference/environment.md)
describes supported environment settings, and
[troubleshooting](../troubleshooting.md) explains what to check when connection,
readiness or publication fails.
