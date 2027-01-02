# Architecture

This page shows the parts of a running Daecore, and how a question travels from your
agent to the service and back.

One service on your device answers all your agents. It keeps saved memory apart from the
index. Saved memory is the original, and the index is built from it and from your files.
When an agent searches, the service ranks memories and passages together, and says where
each came from.

The other architecture pages go into detail:

- [How search works](search.md) follows a question.
- [How memory works](memory.md) follows a decision to its correction.
- [Documents and indexing](documents.md) follows a file into search, with
  [How discovery chooses files](discovery.md) and [How chunking works](chunking.md).
- [Storage and recovery](storage.md) covers encryption, backups and moving memories.

**On this page:** [Running parts](#the-parts-of-a-running-installation) · [Agent to service](#from-your-agent-to-the-service) · [Scope](#scope-belongs-to-each-request) · [Service lifetime](#the-service-starts-on-demand-and-stops-when-idle) · [Updates](#an-update-never-pulls-a-runtime-from-under-a-process) · [Settings and packages](#settings-and-packages) · [Shared owners](#shared-owners)

## The parts of a running installation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/system-dark.svg">
  <img src="../../assets/diagrams/system-light.svg" alt="The parts of a running installation. Each agent app starts a relay, which speaks MCP over stdio to the app and reaches the service over loopback with pinned TLS; the command line reaches the service the same way, without a relay. One service per installation runs the tools, saved memory, indexing and search, starts on demand and stops 30 seconds after its last connection ends. Memory writes the encrypted saved-memory store, and the encrypted index holds a copy of saved memory beside the passages indexing takes from your files. Search reads the index. Search and indexing use the model workers, one for GPU sessions and one for CPU sessions, and indexing sends PDF, Word, PowerPoint and HTML files to a sandboxed decoder with time and memory limits; both are child processes of the service." width="911">
</picture>

- **Agent apps and the relay.** The *relay* is the small program that connects an
  agent app. On Windows, Task Manager shows it as Daecore Agent Connection. Each app
  starts its own relay, which speaks MCP with the app over standard input and output (stdio)
  and passes each request on to the service. It is written in Rust and kept outside
  the runtime, so it stays connected while an update replaces the service. A Python
  helper installed beside it finds Daecore's folder and starts the service when
  needed; it never reads the app's requests.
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
  starts it again. Indexing sends PDF, Word, PowerPoint and HTML files to a
  *decoder*, which Task Manager on Windows shows as Daecore Document Reader. The
  operating system confines it in a sandbox. It can read only its own program files and, on
  Windows, what the system lets every app read. It can't write files, reach the
  network or start a process, and it has a time limit for each document and a
  512 MiB memory limit. Every change to Daecore tests this sandbox on Windows, Linux
  and macOS.
- **The stores.** Saved memory lives in one encrypted store and is the source
  of truth for what agents saved. The index is encrypted too. It holds passages
  from your files and a searchable copy of saved memory, and it can be rebuilt;
  saved memory cannot. [Storage and recovery](storage.md#which-files-own-the-data)
  covers both.

On Linux and macOS the decoder sets its sandbox up each time it starts. On Windows
the sandbox is an app container that stays on the device. It may open only a private
copy of the decoder and the Python it runs on. The service repairs these in the
background, and sets them up again if someone deleted, moved or restored Daecore's
folder by hand.

Setup and update check the sandbox, and the service checks it again while it runs.
If Daecore can't confirm a protection, it decodes nothing: passages read earlier stay
searchable, new or changed documents wait, and Doctor reports the cause. The command
line makes the same checks.

## From your agent to the service

The relay asks the service which tools it has, and passes each request on. It adds the
folder it was started in, and from that folder the service knows the workspace. The
relay holds no memory and runs no search. It also loads none of the search and model
libraries, so an update can replace those while it stays connected.

When the service starts, it sets up its tools from one fixed description of what agents
may do, and compares them with the published list. So the tools an agent sees always match
what the service can do. Each tool checks its arguments before it reads or changes
anything. The [MCP reference](../reference/mcp-tools.md) lists every tool with its
arguments, and the [CLI reference](../reference/cli.md) lists the commands.

## Scope belongs to each request

The *scope* of a request is the set of documents it searches. By default, the folder that
the request comes from decides: Daecore picks the workspace that contains it, or the
innermost one when a workspace lies inside another. A request can also name workspaces.
The service itself has no "current workspace", so two apps can use it at once, each with
the documents of its own project.

- If Daecore can't tell the workspace, it searches no documents, and the reply says so. It
  never widens the search silently.
- If you haven't added any workspace, there are no documents to search, and the reply
  needs no such notice.

Saved memory belongs to the whole installation. A memory names the workspace it was saved
from, but that neither hides it in other projects nor ranks it higher. Agent memory is
searched only while its source is connected, and retired memories are left out before the
search chooses anything. So every project can find a decision, and the documents of other
projects stay out of the way.

## The service starts on demand and stops when idle

The service loads its parts, such as the models, when they are first needed or shortly
before. While a part that a search needs is still loading, the reply can say so and ask
the agent to try again. If only the reranker is missing, the search uses its
[fallback](search.md#when-a-model-is-loading-or-fails). So a service that accepts a
connection isn't always ready for every request.

The service runs while a connection is open or accepted work is unfinished. After that it
waits a moment and stops, unless `[daemon] keep_running` is set. On a normal stop it stops
following your files, takes no new work, finishes what it accepted and then closes
everything. If closing fails, it reports that and tries again. It never counts as stopped
before it is.

When you sign out or restart the device, the system may allow only a few seconds. The
service then closes saved memory and exits without waiting for the rest.

Each start checks all of saved memory. If the last stop closed it properly, and neither
the file nor the version of Daecore has changed since, searches work at once and the check
runs beside them. Saves wait until it ends. After a crash, a stop that ran out of time or
any change to the file, the check comes first.

## An update never pulls a runtime from under a process

A *runtime* is an installed version of Daecore, with its own Python and packages. An
update installs the new runtime beside the one in use. Each process marks the runtime
it started from as in use, until it ends. A program that starts another one passes this
mark on before Python starts, so there is no moment without it. Daecore deletes an old
runtime only when no process uses it and no recovery needs it.

One small module keeps these marks for the `daecore` command, the relay's helper and the
application. The copies in the command and the helper are generated from it.

## Settings and packages

The settings file, `daecore.toml`, controls the service and which files each workspace
includes. A second file, `workspaces.toml`, lists where the workspaces are. The service
always uses these two, whichever folder it was started from.

- While an edited settings file is invalid, searches use the last valid copy.
- Work that needs the exact file, such as an update, refuses an invalid one.
- If the list of workspaces is damaged or missing, Daecore reads its last good copy, and
  the running service puts the file back by itself.
- If there are no usable settings at all, Daecore reports an error. It never replaces your
  settings with defaults.

[Settings](../configuring.md) lists every setting and when it takes effect.

Daecore comes in two packages. The Python package `daecore` holds the command line and the
service. The compiled package `daecore-core`, in the matching version, holds the storage
and the search, and starts the decoder in its sandbox. The relay uses neither.

A saved memory and its entry in the index are two different things. A save can finish
before a search finds the memory. And when a search finds an entry, Daecore compares it
with the saved memory, so an old entry can't bring back a retired one.

## Shared owners

This section is for people who read the code. A few small modules each own one rule that
several parts share, so a change to that rule lands in one place:

| Owner | What it owns |
|---|---|
| `runtime_contracts` | Accelerator mode names, runtime pins and the repair commands that setup, update, inference and Doctor share. Hardware probes and the choice of execution profile stay in inference. |
| `agent_use` | The fixed description of what agents may do. Each MCP application receives it before registering its tools, so building a second application cannot change the first one's contract. |
| `link_contract` | Link kinds, directions and citation-condition names, shared by filters and tools. Links keep their writer's and target's identities, and a walk records the direction and item it followed from each file, heading, passage or memory. |
| `read_vocabulary` | What exact reads select and group by: each field's shape, the records that carry it and its allowed values. The filter compiler, the grouping dimensions and the argument types agents see are all built from it. |
| `server/reads` | One compiler that turns a written request into the selection, order, grouping and optional parts of a list or a count, for agents and for programs such as memory health alike. |
| `stage_timings` | Content-free stage times for a tool call or a file update, and a tool call's processor time. |
| `evidence_dates` | The vocabulary and calendar display of evidence dates. It reads no stored state. |
| `disk_capacity` | Free-space readings grouped by volume. Each operation decides how much it needs, its margin, and what it does when information is missing. |
| `artifact_cleanup` | Scheduled and low-space cleanup, model downloads included. |

**Stage times.** A tool call records how long it waited for a worker, for
permission to start, for the memory store, for a reader and for the model queue.
It also records how long query embedding, search, reranking, the tool's other
work and its reply took. A recall adds how many forms of the question it
searched. The times go into the call's record in `mcp_events.jsonl` and into a
rolling window that `health` reports, with no query text. The record also holds
the processor time that the call and the whole service used, and how busy the
computer was meanwhile, because a slow call can come from other programs. A file
update records its own stages in `reindex_events.jsonl`, from opening the index
to writing the file's passages. Each Doctor run records how long every check took
in `daemon_events.jsonl`. These logs describe where the time went. During a
search, the reranker separately measures its processing speed to
[fit its work into the request](search.md#rerank-when-the-selected-profile-supports-it).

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

## Related pages

- [How Daecore works](../how-daecore-works.md): the basic ideas and the words.
- [Quickstart](../quickstart.md) and [Everyday use](../usage.md): setup, and daily work.
- [Files and folders](../reference/files.md): each file that Daecore keeps.
- [Environment variables](../reference/environment.md): settings for one run or for
  troubleshooting.
- [Troubleshooting](../troubleshooting.md): what to check when a connection, a start or an
  update fails.
