# Using Daecore

For installation and your first query, start with [quickstart](quickstart.md).
The [CLI reference](reference/cli.md) lists command options, and the
[MCP reference](reference/mcp-tools.md) describes the tools your agent can use.

**On this page:** [Read tools](#choose-the-read-that-fits-the-question) · [Save](#search-and-save) · [Replies](#read-the-reply-before-continuing) · [Documents](#workspace-documents) · [Sync](#synchronization) · [Updates](#updating-and-edited-host-files)

## Choose the read that fits the question

Agents can list exact matches, search by meaning or inspect known evidence. The
choice depends on what the task needs:

| Need | Tool |
|---|---|
| Every record matching words, dates or other exact criteria; a topic's chronology | `browse` |
| Exact counts or groups for those criteria | `fetch_stats` |
| Evidence ranked by relevance to a question | `recall` |
| The full text or history behind a returned id | `inspect` |
| Evidence connected to one item by citations or written links | `explore_link` |
| Recent document and memory changes when resuming work | `recent_context` |

`browse` is the first choice for exact selection and chronology. Its `query`
says what to list: `where.contains` searches each record's own text and, for a
memory, each of its notes on its own, and `where.match` selects `all`, `any` or
`phrase` matching. An item found only through a note names it in `matched_note`. For example, to trace a
topic's saved versions, use these arguments:

```json
{
  "query": {
    "where": {
      "contains": "preview build",
      "match": "all",
      "id_prefix": ["mem_"],
      "state": "all"
    },
    "order": "oldest_first"
  }
}
```

The default order is `newest_first` and the default memory state is `current`.
Retired revisions show `retired_at` and, when present, `replaced_by`. Continue with
the returned `cursor` and unchanged options, even after a short or empty page.
If a cursor is stale, restart without it. A listing that ends empty carries a
`no_match` notice suggesting applicable changes to the query; it is not evidence
that no relevant information exists.

Use `fetch_stats` for counting and grouping; its `query` takes the same `where`.
If a listing also needs its total size, add `"include": ["totals"]` to the
`browse` query. Both count the same selected population; `complete: false` means
the count did not finish, not an estimate.

A question in words belongs to semantic `recall`; literal text belongs in
`where.contains` on `browse` and `fetch_stats`. Read replies end with `next`, up to
three calls to make next, each with its `reason`; an entry that serves several
items leaves their `id` out for you to add. Recall's first entry can be a listing
that keeps the date bounds, record kinds and workspace selection. That listing requires
the chosen words, not the meaning of the question. An empty result is not proof
of absence. Broaden workspace selection only for a reason in the task.

### Dates and record kinds

Use `id_prefix` to select `mem_` owned memory, `imp_` imported memory or `corp_`
source passages. Browse and statistics take it inside `where`; recall takes
it at the top level. Browse and statistics also accept `doc_` there to list or
count whole indexed files, one per file. A file is read only when `doc_` is
named, so it is never counted beside its own passages, and `where.contains`
then searches the file's whole text. The same placement applies to `recorded_from` and
`recorded_to`, which are inclusive calendar days in the machine's local time,
from 1601-01-03 through 9999-12-28. Times show in local time to the second,
with the offset in force at that moment, a source's timestamps included; a
date written without a time shows as written.

Browse and statistics also take `recorded_within` in `where`: `past_week`,
`past_month`, `past_year` (the last 7, 30 or 365 local days, today included)
or `year_to_date`. Statistics can group by `week`, `month` or `year` of the
local date, naming a week by its Monday. A passage or file with no date of its
own is outside every date range and window; `dated: false` selects those
records, and a calendar grouping counts them in a null bucket.

To read one file, give its exact path as `source_path`: it selects the file's
passages, and the file itself when `doc_` is named. Statistics can group
passages by `document`, the path of their file. Two conditions hold for whole
files only, so they need `doc_` in `id_prefix`: `format` (`markdown`, `text`
or `records`, how the file was read) and `heading`, the exact title of one of
the file's headings.

Four numbers select records too. `size` is a record's own text in characters,
counted from where any title or heading frame its source added ends;
`lineage_members` is how many memories share a memory's correction history;
`citations` is how many citations an owned memory makes; `passages` is how many
passages a whole file was cut into. Each takes `{"min": ..., "max": ...}` with
either bound or both. `size` and `lineage_members` also take one of the bucket
names that statistics report when grouping by them, such as `"500-1999"`, so
a counted bucket lists by its own name.

The same numbers order a listing and summarize a count. In browse,
`"order": {"by": "size"}` lists the largest first, and `"desc": false` the
smallest. In statistics, `"measure": {"op": "avg", "of": "size"}` reports that
number over the counted records and over each group; `op` is `sum`, `avg`,
`min` or `max`. Both read only the kinds of record that carry the number, so
ordering by `citations` lists owned memory alone.

Read `recorded_at` together with `time_basis`: owned memory uses when it was
saved, imported memory its section's source write time (`source_written`), and
a passage its own or its document's date. A passage known only by
`first_indexed` sorts last in either browse order and falls outside date
filters. `time_precision: "day"` means no time within that day is known. These
dates do not reconstruct when an event mentioned in the text happened.

Replacement wording counts by the day it was saved, so an end date before that
leaves it out, along with anything written up later. Recall says so when
`recorded_to` is in the past; a start date alone leaves out neither.

### Read beyond a preview

`inspect` accepts the short ids returned by read tools. It reads a `mem_` or
`imp_` body, a `corp_` passage, or a `doc_` indexed file or heading subtree.
Document text is a snapshot, including extracted PDF, HTML, Word and PowerPoint
text; it never reads the live file. Records files have no document text to page
through: inspect their returned passages instead.

For document text, collect pages in `offset_chars` order using the returned
`cursor` as the next call's `cursor`. Keep the id and `include` unchanged;
an indexed text change invalidates the cursor. For the wording of every other
memory in a correction history, earlier or later, request `include: ["bodies"]`.
Related bodies page whole, with an
oversized body alone; if `events` is requested too, one continuation advances
both sections without restarting the finished one. Concurrent additions to the
related bodies may require a restart to see them all. A memory's own text comes
on its first page only, and `body: false` leaves an item's text out of any reply
when a follow-up needs only its other facts; a document read that way gives its
length and has no next page.

An imported memory names its file within its source as `source_path` and its
heading path as `section_path`; one that left its file and awaits removal names
only the file. A piece of a longer file adds `piece`: its
`number`, the file's `count` of pieces, and the `previous_id` and `next_id` of
the pieces beside it in the same version of the file. Lineage, other wording
and lifecycle details belong to owned memory, so asking an imported memory for
them returns a notice instead; its deliveries are kept as for any memory.

Exact document and passage inspection checks enabled-workspace access and import
consent; it does not narrow a known id to the request's current workspace.
Inspect takes `workspaces` only with `links: true` and refuses it otherwise, as it
refuses a `memory_revision` sent for a passage or document. The link view lists
`root`, `items` and, while more remain, `cursor`; use it for connections and
unresolved targets, or `explore_link` to follow them.
A `corp_` graph item keeps its exact passage identity and text.

Ids written in an owned memory body or active note are mentions: `mem_`, `imp_`,
`corp_` and `doc_`, followed by 8–64 lowercase hexadecimal characters. Prose
and inline code count; code blocks, comments and front matter do not. They
resolve among visible targets when read, and ambiguous prefixes are refused.
A mention is not a citation and does not follow a replacement automatically.
Cite only what a claim rests on. To refer to a memory it replaces, overturns or
only names, write the id as a mention: a citation to a retired memory reads
`gone`, and the correction itself records the replacement.

Inspect a correction by its `corr_` id to see what it did before undoing or
building on it: its operation, time, reason and author, the memories it retired
with their state now, its replacement and whether the correction created, reused
or reopened it, the citations it added to the replacement, and how many notes
stay on the retired memories. `undo` says whether `revert_correction` would go
through: `possible`, or `blocked` with up to five blockers and their total. When
the correction created or reopened its replacement, the view runs the undo's own
check, so saved work that relies on that replacement is named among the
blockers: a memory that names or cites it, a note, a memory's history or an
indexed file. `unchecked`, with a `note`, means that work could not be read now,
as while an update runs. The undo repeats its checks when it runs, and its
refusal names the same work, with `next` offering a forward correction of the
replacement instead. The store keeps the citations a correction added without recording
whether each was carried over or named in the request, and does not keep the
ones it dropped: `correct_memory`'s reply is the only place those two lists
appear. A memory the read cannot open is counted, not named, and a correction
none of whose memories opens is not found. An undone correction keeps its id,
its dates and the memories it restored; its reason and a removed replacement
are gone.

When `support` flags a citation, check the source. Its repair details name the
citation's edge id, the file it cites (`target_path`, with `moved_to` when that
file probably moved) and the memory's `memory_revision` for `update_citations`.
`inspect` states the same on each of a memory's citations: `status` unless the
citation is current, `target_path` and `moved_to`. A repair block cuts a path
longer than 160 bytes and marks it `target_path_truncated` or
`moved_to_truncated`; `inspect` shows the path whole.
A `changed` citation whose source still supports the claim is renewed by its
edge id (`renew`): it is bound again to the source as it reads now, with its
target and quotes. A moved one is edited in place, by its edge id with the
target and quotes it should have now. A `gone` one is removed; that is the
repair when its source no longer exists. Correct the memory when its claim is
wrong.

A note carries no citations: it points at a memory, passage or document by
writing its id, a mention, and evidence for the claim belongs in the memory's
own citations. A note is there or gone. Editing overwrites its text and
withdrawing deletes it; neither keeps the earlier text. A note shows who last
wrote it and when, and its `note_id`, which recall and browse previews also show,
names it for an edit or a withdrawal. Notes stay on a retired memory and return
with it when the correction is reverted. On imported memory, a note survives a
heading change and is deleted when its passage's words change or the passage
goes.
Save replies summarize outgoing links; correction replies list current
referrers, with an inspection route for more. These summaries follow the write
and cannot undo it; an unavailable summary is reported separately.

A memory's code references are the file paths, code names and command flags
its text mentions. Daecore tracks them for owned memories only: a memory imported
from an agent's own memory files is kept by that agent, so it has no code
reference counts, flags or file matches. Daecore's own record ids and plurals of
capitals in prose, such as `RFCs`, are not code references unless the memory calls
or indexes them, and a test selector such as `tests/test_x.py::test_y` names only
its file. A path outside every enabled workspace is set aside until one holds it;
scans never expand `~`, so a home path such as `~/notes.md` is always set aside.
`support.code_references.missing` counts those present after
the memory was saved and absent across complete workspace scans for at least
24 hours, in recall, browse, recent_context and inspect alike, and
`support.code_references.since` is the latest of their disappearances: no check
has found them since. A reply that shows a flagged memory explains the flag once
in its `notices`. A reference still present in another registered workspace does not
qualify. Unknown coverage, such as an interrupted scan or unavailable
workspace, cannot establish absence. Scans run hourly while Daecore is
running, so a warning can arrive later than 24 hours. Each hourly check
publishes its results whole; until the next one does, every view shows the last
published results, through a restart and while a workspace cannot be checked.

Check the current code before deciding the claim is outdated. Use `inspect` with
`include: ["code_references"]`, as the reply's `next` suggests, for exact references and all
workspace details; follow its cursor when present. A correction clears the warning and starts new
observations for its replacement; a note alone does not. The warning changes
neither ranking nor the memory's tier. To list every flagged memory, browse
with `where: {"code_references": "flagged"}`; `fetch_stats` counts them with
the same condition.

`health` reads its two review queues only when `include` names them. With
`code_references` it counts the flagged memories, the references missing
everywhere for less than a day, the references awaiting a check
(`awaiting_check`), which no published check has reached since the memory's
text was saved, undone or released from a hold, and those the last check was
inconclusive for (`inconclusive`), because a file being saved could hold them.
It shows the first five flagged memories, most recently missing first, each with
its count and date, explains the flag once in `notices`, and says
`complete: false` until the first check publishes its results.
`daecore memory health` counts them too, with the references out of view: what
the checks can see changed in a way that could hide them since they were last
found. `daecore memory health -v` and `health` with `telemetry` also count the
references no registered workspace ever held (`not_tracked`), which are never a
problem; `telemetry` counts the references out of view too (`out_of_view`).

With `citations`, `health` and `daecore memory health` count visible current
citations whose support is changed, gone or probably moved. Pending evaluation
is separate. `health` gives the first five memories holding them, owned first,
worst first, then newest, each with the repair its worst citation needs: the
citation, its file, the repair tool and its revision tokens; its `next` names
the `browse` call that lists them all, and `daecore memory health -v` lists
every one. These counts describe indexed support, not verified truth. While a
forget is due but not yet applied, both leave citations out rather than read
memory it will erase, and `health` names the queue it could not read.

`recent_context` is for a task that needs recent changes, not a session-start
routine. A memory retired without replacement appears as `retired_outright`
with its time and reason, without repeating the withdrawn claim. A new or
edited note appears beside the opening of its memory, and a changed document as
its `doc_` id, path and title. `id_prefix` narrows it to owned memory, imported
memory or documents, and `workspaces` chooses whose documents count. A page
holds up to twenty changes and ends sooner when the reply would pass 24,000
bytes. Pass `since` with the day or time you last worked here to stop the
listing there. The first page fixes a point in time: later pages continue
below it and count changes made since in `newer_changes`, and only a change in
workspace access or consent ends the cursor. It is a change feed, not the
topic history that browse provides.

## Search and save

Ask the agent to save information useful in later conversations: facts and
preferences, events and plans, decisions and verified findings. Keep one fact
or decision per memory, with who it concerns, when it applies and its source.
For a decision, preserve its reason. Distinguish a person's report from an
independently checked fact. The progress and status of ongoing work stay in its
own record, such as version control or a plan document, not in memory.

For manual command-line use:

```bash
daecore remember "The Cedar site builds previews in a temporary directory so a failed build cannot replace published pages."
daecore search "why do Cedar previews use a temporary directory?"
```

`remember` also accepts text from standard input. Read its result before assuming
the write succeeded. Your agent can use the `remember` tool for the same purpose.
For corrections, ask it to inspect the existing memory and use the appropriate
[correction tool](reference/mcp-tools.md), retaining the reason for the change.
To correct one yourself, `daecore memory correct ID --replace TEXT --reason WHY`
(or `--retire`, or `--merge TEXT` with two or more IDs) shows the current text and
asks before applying; `daecore memory revert` undoes it.

Search includes saved memories and agent memory alongside files from the workspace
resolved from your current directory. Outside a registered workspace, no workspace
files are included unless you choose a scope:

```bash
daecore search "preview build" -w Cedar
daecore search "preview build" --all
daecore search --inspect REF
```

Replace `Cedar` with a name shown by `daecore sources`, and `REF` with a result's
`mem_`, `imp_`, `corp_` or `doc_` reference. If names collide, use the `NAME@SUFFIX` form
shown by the command. Repeat `-w` to search more than one workspace; `--all`
includes files from every enabled workspace. Inspection reads one exact result
rather than running another ranked search. CLI inspection prints whole document
text; `--include-bodies` prints related memory bodies. Its `--cursor` continues
events, independently of the MCP reply's text allowance.

Saved memories and connected agent memory are shared across your installation; workspaces scope documents, not memory.
See [privacy and security](privacy-and-security.md) before connecting
sensitive sources. Query logs are encrypted per entry and kept until deleted;
`forget` does not remove them. The [settings page](configuring.md#installation-wide-tables)
explains how to stop future query-log writes.

## Read the reply before continuing

Successful outcomes are specific to each tool. A failed Daecore tool result has `outcome`
`refused` when the request must change, or `error` when Daecore failed. Its
`error` object carries `code`, `message`, `retryable`, `action` and `action_by`:
`action` is the next step, and `action_by` names the agent or operator who takes it.
An `invalid_request` also names the argument at fault in `field`.
Follow those fields and any `notices`; an error does not establish an empty
population or prove that an uncertain write did nothing. Connection and protocol
errors can arrive without this object; retain their diagnostic details.

Returned text is `content`. Recall gives its first ten results whole and later
ones as excerpts of about 500 bytes. `shortened` marks a cut preview or fragment;
evidence excerpts that expose `original_chars` report the full text's length.
Prefer `inspect` when the missing words matter. A displayed workspace is
attribution, not a restriction on shared memory. Optional `origin_workspaces`
names multiple workspaces that saved identical memory text; it is not a count
of independent confirmations.

The generated [tool reference](reference/mcp-tools.md) owns exact schemas and
limits. Send every property a schema marks required and omit an optional one
you do not need. `model` takes null when nothing names the model; never
substitute an empty string for a value.

## Workspace documents

Workspace files are optional. A readable registry with no workspaces is a
normal memory-only setup, without unresolved-workspace or unattributed-save
notices. To include a directory, preview and approve its file-intake plan:

```bash
daecore add /path/to/cedar --dry-run
daecore add /path/to/cedar
daecore sources
```

You can also run `daecore add` inside that directory. Source selection and
ignore rules belong in [the installation settings file](configuring.md).
Repository-local `daecore.toml` and `.daecoreignore` files have no effect.

Use `daecore sources --path docs/previews.md` inside the workspace to explain
one file's stored indexing decision. From elsewhere, use
`daecore sources -w Cedar --path docs/previews.md`; the path is then relative
to that workspace's root. `daecore sources -w Cedar --all` lists its stored
file decisions.

`daecore remove Cedar --dry-run` previews removing the workspace from Daecore.
`daecore remove Cedar` asks you to approve the removal. Original files and saved
memories remain. Removing a workspace does not disconnect an agent-memory source.

## Agent memory sync

Daecore can sync memory files from Claude Code and Codex.
This is separate from connecting a host to MCP: a host connection does not grant
permission to sync that host's memory.

Full setup discovers these sources and asks which to connect. Newly detected
sources are preselected in the interactive picker; review their paths and sharing
scope before continuing. Previous disconnections are respected. In unattended
setup, `--yes` alone does not select new sources. See
[setup approvals](reference/approvals.md#setup-and-unattended-runs).

Later, list the sources in detail and copy the exact source reference shown:

```bash
daecore sources -v
daecore sync connect SOURCE --dry-run
daecore sync connect SOURCE
daecore sync disconnect SOURCE --dry-run
daecore sync disconnect SOURCE
```

Connecting grants permission for that source and syncs its supported memory
files. Discovery alone grants no permission, with one exception: Claude Code memory
for a registered workspace connects by itself at the next sync, whether Claude ran
there before or after `daecore add`, because registering the folder already said yes
to that project. Automatic sync runs daily, and `daecore sync` runs one at any time. A source you
disconnected, or left unticked in setup, stays out. Folders outside a workspace, or
in one you turned off, wait for you to connect them. Disconnection revokes access and
removes Daecore's mirror; the original files are unchanged. To change the
wording while keeping the connection, edit the original memory file and sync.
The [approval reference](reference/approvals.md#source-connections) covers scripts
and JSON output.

Claude Code discovery scans `projects/<encoded-project>/memory/` under its
configuration folder, `~/.claude` unless `CLAUDE_CONFIG_DIR` moves it. Claude keeps one
such folder per Git repository, so a workspace registered below a repository's root
does not match it, and that folder waits for you to connect it. Discovery also reads
the folder `autoMemoryDirectory` names in Claude's user settings. That one folder
holds every project's memory, so it belongs to no workspace and you connect it once.
Codex keeps `memories/`, `memories_v2/` or both under `<CODEX_HOME>`, defaulting to
`~/.codex`, and one connection covers whichever exist.
For Claude Code, Daecore syncs every Markdown file except the `MEMORY.md` index. For Codex, it syncs
`memory_summary.md` from either folder, the `MEMORY.md` handbook from `memories/` and
the session recaps in `rollout_summaries/` from `memories_v2/`, where they are the
only detail. When Codex prunes a recap it leaves Daecore too, because a mirror follows
its source. Codex's `raw_memories.md`, skills and extensions are excluded; Daecore
does not sync arbitrary directories as agent memory. `daecore sources -v` shows the actual
paths and any unavailable sources. It also names anything in a memory folder that
Daecore has no rule for, such as a new Codex store folder, which can mean the app
changed where it keeps memory. Files Daecore leaves out on purpose are not listed.

After consent, changed supported files update the mirror. An unavailable source
is reported and retained, not treated as deleted. A record missing from its source
is deleted from Daecore only when the removal is confirmed, and then nothing of it
is kept: its notes go with it, and the same text returning to the source is
synced as a new memory. Agent memory is searchable as memory; it is
not a workspace document.

A connected folder that is gone follows the workspace rule. Once Daecore confirms it
is missing from storage that is still there, it keeps that folder's memory for seven
days, and `daecore sources` shows the folder as missing and `-v` shows when it leaves.
If the folder comes back in time, nothing changes. If it is still gone afterwards, its
memory leaves; when it was the source's last folder the source is disconnected, so a
folder that returns later needs `daecore sync connect SOURCE`. A drive that is offline never
counts as missing.

## Synchronization

Automatic synchronization is on by default for workspace documents and connected
agent memory. These commands control it for the whole installation:

```bash
daecore sync
daecore sync --off
daecore sync --auto
```

`sync` catches up approved sources and checks for new agent memory sources.
New discoveries still need consent, apart from Claude Code memory for a registered
workspace. `--off` stops automatic synchronization;
the service and existing search remain available. `--auto` catches up sources
before enabling automatic synchronization. These choices persist across restarts.

Use `daecore status --watch` to observe ongoing work. Ctrl-C stops the view.
If catch-up cannot finish, follow the reported action; use
[indexing troubleshooting](troubleshooting.md#when-to-use-daecore-sync-refresh-and---cold)
when the command calls for a repair.

## Updating and edited host files

```bash
daecore update
daecore setup --check
```

`update` fetches the newest release and lets that release do the work. It
prepares and verifies a managed runtime, then tries one real search on it, and
selects it only if that works; otherwise the old version keeps running with its
data unchanged. The search is skipped when Daecore is turned off, nothing is
indexed yet, a security alert is blocking reads or a scheduled forget is due, and
the result says so.
Read the reported result: a failed or interrupted update may require recovery.
Upgrading the original uv or pipx package alone does not establish which managed
runtime your agents are using.

Update also refreshes Daecore-owned host content, including customized content,
without a separate per-file prompt. Keep personal instructions outside Daecore's
marked sections, and keep persistent Daecore settings in
[the settings file](configuring.md). Other hosts' MCP entries and surrounding
user content are preserved.

To review host-file changes separately, run:

```bash
daecore setup --check
daecore setup --refresh-templates
```

`--check` reports drift without applying changes. Interactive refresh shows
diffs and lets you accept, decline, accept the rest, or quit. With `--yes`, refresh
replaces every applicable item in the resolved plan, including unmarked content
that collides with Daecore's entries. Edits inside Daecore's markers need no
approval: every setup run and update restores them.
It does not save them as sidecar files. See [approval rules](reference/approvals.md#edited-host-files)
and [host integrations](integrations/README.md#managed-files) for the boundaries.

## Uninstalling

Preview the removal before approving it:

```bash
daecore uninstall --dry-run
daecore uninstall
```

Uninstall stops Daecore and removes its managed host connections. It removes the
managed runtime, indexes, model caches, settings and backups in the Daecore home,
retaining an encrypted memory bundle with its key material for a later
`daecore setup`. It leaves the OS keychain entries
needed to read that bundle. It does not uninstall your agent applications or
delete their memory files.

Follow the final removal notice: `uv tool uninstall daecore` or
`pipx uninstall daecore`, matching the installer, removes the package and its
command. To change installers while keeping the active memory and settings,
follow [switching installers](quickstart.md#switching-installers) instead.
A reported removal failure or
remaining file needs attention before you treat cleanup as complete.

If the command reports that runtime files remain, follow the step it names
before removing the package.

Uninstall affects the whole installation. To disconnect just one agent, follow
the manual removal instructions on [that host's page](integrations/README.md#hosts).
The required removal depends on the host's file format.

`daecore uninstall --purge` also removes the retained bundle, this
installation's key material and its lock files. It is irreversible. A small
record of the purge stays in Daecore's per-user control folder
(`%LOCALAPPDATA%\DaecoreControl` on Windows, `~/.local/state/daecore-control`
elsewhere), so an agent session still running an older Daecore connection
cannot start it again. The control folders also keep the files Daecore
processes use to take turns running models, and any lock file another process
still holds, which the purge names. Review
[purge approvals](reference/approvals.md#uninstall-and-purge) before using it.
For removing selected memories while keeping Daecore, use
[intentional erasure](erasure.md). If removal is interrupted, preserve the
reported recovery state and follow [maintenance troubleshooting](troubleshooting.md#commands-refuse-because-maintenance-is-active).

## Writing retrievable documents

Use focused headings and enough context for a passage to make sense on its own.
Keep the decision and its reason together. For an incident, record what failed,
why it failed, what changed and how the fix was checked. Add a date when timing
matters, and explicit links when another document supplies necessary context.

For example, a page about a static-site preview can say:

```markdown
## Isolate preview output

Preview builds write to a temporary directory. A missing image can stop a
build midway, so publishing directly into the served directory could leave
an incomplete site. Copy the finished output only after link checks pass.

The preview check builds a page with a deliberately missing image and
confirms that the previously published site stays unchanged.
```

Use the structure that fits your material; there is no required folder layout
or document size threshold. To keep older material out of search, ignore it.
These are writing practices, not a guarantee of retrieval quality.
