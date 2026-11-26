# MCP reply contracts

Daecore returns one compact JSON object in `content[0].text`. Agents can read it
directly, and code can parse the same result. The tool name comes from the call;
the reply does not repeat it or duplicate its body in `structuredContent`.
Use the [tool reference](mcp-tools.md) for inputs.

## Discover the current contract

Read `daecore://capabilities` for the `result_contracts.uri` resource.
That resource lists the current feature profile,
a digest of its result definitions, and one schema resource per tool, such as
`daecore://contracts/inspect`. Fetch only the definitions your code needs.
The schemas describe public success,
refusal and error replies, rather than the richer
internal packets used by the implementation. The ordinary MCP result channel
remains unchanged.

Cache definitions by their digest and profile, and validate the result against
the current schema. The digest identifies output structure; it does not cover
input arguments or guarantee unchanged behavior. The tool list describes inputs,
and the installed package version identifies the release. There is no separate
manual application-contract counter. Refuse an unsupported shape explicitly;
do not guess field meanings or strip unfamiliar write arguments and retry.
Optional fields are additive only for consumers that tolerate them or refresh
their schema. MCP protocol negotiation and stored-data versions are separate.

Resource discovery and the tool list describe the same application configuration.

## Read the result before choosing another action

Every reply has `outcome` and `duration_ms`, the server's processing time in
milliseconds. A refusal or error has one `error` object containing `code`,
`message`, `retryable`, `action` and `action_by`. One cause has one `code` in every
tool. `action` is the next step, written to be carried out as it stands, and
`action_by` says who takes it: `agent`, or `operator`, meaning you. An `invalid_request`
also names the argument at fault in `field`, such as `targets[1].id` or
`query.order`. A committed write
with unavailable search publication still reports its saved outcome and a notice.
An interrupted operation can instead report that recovery must finish; do not
infer rollback from a timeout or missing response.

Empty result lists may be omitted where absence means empty. Counts remain with
their data. An unavailable or incomplete check is different from an empty result
and is disclosed through its state or notice. In particular, a missing support
warning does not certify evidence as current when some citation checks failed.
Source passages are indexed snapshots, not live file reads.

`fetch_stats` keeps exact totals while paging its groups. Follow `cursor` with
the same query and workspace selection; a data
change between pages retires the cursor. A page holds at most 100 groups and
as many as fit the reply. An unfinished count reports `complete: false` and
its reason instead of partial totals. If an optional report cannot fit, a
notice names it so you can request it separately.

With a `measure`, the reply adds `measure`: the operation, the number it read,
its `value` over every counted record, and how many `records` that was. Each
group then carries a `value` beside its count, and groups run from the largest
value down. A measure reads only the kinds of record that carry its number, so
`totals` names those kinds alone. A `browse` listing ordered by
a number shows that number on each item.

A grouped or measured count can end with `next` when copying its `where` and a
group's key into `browse` would list other records: a client name also matches
longer names that begin with it, a week is a span of days, a document group
holds only passages, and a link value belongs inside a link condition. The
entry's `browse` query lists one group shown on the page, or with a `measure`
what it measured, and its `reason` gives the rules for writing the query for
another group. A listing keeps every condition the count applied, so a group
of a field the count already filters, such as a size group under a size
condition, gets one only where its value can only narrow that condition. A null
group no condition selects, such as memory saved outside any workspace, is
counted but cannot be listed. The entry is left out when it would not fit
beside the groups.

`named_file` searches the files named in memory, using the last completed
scan. Results distinguish `clear` matches from `possible` matches, so an agent
can investigate an uncertain name without treating it as certain. A match is
clear only when a path in the memory names exactly one file; a bare file name
is possible even when its workspace holds one such file, because the memory
may mean a file of that name elsewhere. Add `named_file_match: clear` or
`possible` to list either part of a file count. Grouped file counts include
both numbers and run from the most clear matches down; a memory naming the same
file several times counts once, with a clear match taking precedence.

`files_checked_at` gives the oldest file check used. `checks_published_at`
says when the code name check behind a file filter or `code_references:
flagged` was published, even when nothing matched. A `files_unchecked`
notice counts memories that need a completed check, including fresh saves.
These memories are not proof that a file is absent. Without a completed scan,
the request returns retryable `file_checks_unavailable`. A file name matching
several paths returns `ambiguous_name` with paths to choose from.

Each evidence item keeps `recorded_at` and `time_basis`, even when a reply is
full. Owned memory uses its save date; an imported section uses its source-written
date, or a labelled local recording date when that is unavailable. A passage uses
its own date, its file's date, or when that revision was first indexed. File and
heading views use the file date; imported whole files use a verified local
recording of their exact bytes, labelled `recorded`. `first_indexed` is an
observation date, not a claim about when a source was written. `recent_context`
keeps the change's `activity_at` separately. Related inspection bodies retain
their exact strings, with `body_dates` keyed by the same IDs.

Required dates, note counts, correction, support and origin facts remain visible.
Every reply that shows a memory with notes carries `annotations` with their `total`,
and a memory without notes carries none; except in `explore_link`, which gives
only the `total`, `annotations.hint` appears while some notes are not shown, and
`inspect` lists every note. When a reply has space, it can
add whole notes (recall and browse), compact correction context,
origin labels, selected browse text or nearby source context. Explicitly requested
sections keep priority. Automatic additions do not change ranking, selected IDs,
saved text or edit tokens.

Recall treats the notes it shows as evidence, inside the same size limit as the
passages. Each memory starts with a preview of up to two whole notes. When a reply
is too large, notes on results 11 to 20 are left out first and passages are
shortened next; a note on one of the first ten results is left out only when no
passage text remains to shorten. A note is shown whole or not at all.

Recall returns at most twenty results. When more ranked results met the relevance
threshold, the reply carries `cursor` and its `recall_limit_reached` notice counts
them ("at least" when every ranked candidate qualified). Sending the cursor back with
the same arguments returns the next ones, ranked from 21 and each an excerpt; no
search runs again. Each held result is checked as it stands at that moment: a memory
is read again, so its revision and notes are current, and a passage must still be
indexed in a workspace the request reads. A memory that was retired or is no longer
readable, or a passage no longer indexed there, is left out and counted in a
`ranked_results_left_out` notice, and the page fills from the results after it. The
last page carries `ranked_results_exhausted` and no cursor. Reading a page changes
nothing that is held, so a cursor sent again, for example after a lost reply, reads
its page again. The running service holds the results for 15 minutes after their last
page, or less when many newer results are held; after that the cursor is refused as
`cursor_expired`, and after a restart of the service as `cursor_stale`. While an
update runs, a cursor is refused with the update's retryable refusal.

`more` lists available sections that were omitted; it is not a set of object-key
counts. Follow it where the tool takes optional parts: `include` on `inspect`,
`include` inside the `browse` query and `reports` inside the `fetch_stats` query.
`include: []` makes no
explicit expansion request, but still permits useful automatic detail. Diagnostic
hashes, raw scores and delivery logs require their `include` sections even in a
small reply. Inspecting any retained memory directly returns its own full body,
including wording a correction replaced, without `include` or a continuation.
`include=["bodies"]` adds the wording of every other memory in its correction
history; those records can also be inspected directly by their own IDs. A known
empty source
neighborhood adds no context block; a failed lookup is reported as unknown.

## Select records and follow their evidence

The [tool reference](mcp-tools.md) describes each read. This section adds what
holds across them.

`browse` is the first choice for exact selection and chronology. To trace a
topic's saved versions from the oldest:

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

- **An empty listing is not absence.** It carries a `no_match` notice that
  suggests changes to the query.
- **Where selectors go.** Browse and statistics take `id_prefix`,
  `recorded_from` and `recorded_to` inside `where`; recall takes them at the
  top level.
- **Dates.** Date bounds are inclusive local calendar days from 1601-01-03
  through 9999-12-28. Times show in local time to the second, with the offset
  in force at that moment, a source's timestamps included; a date written
  without a time shows as written. `time_precision: "day"` means no time within
  that day is known. These dates say when text was written, not when an event
  it mentions happened.
- **Suggested next calls.** Read replies end with `next`: up to three calls, each
  with its `reason`. An entry that serves several items leaves their `id` out
  for you to add. Recall's first entry can be a listing that keeps the date
  bounds, record kinds and workspace selection; that listing needs the chosen
  words, not the meaning of the question.
- **Sizes.** `size` counts a record's own text in characters, from where any
  title or heading frame its source added ends.
- **Known ids keep their scope.** Inspecting a document or passage by id checks
  enabled-workspace access and agent-memory consent; it does not narrow the id
  to the request's current workspace.

### Mentions and citations

Ids written in an owned memory body or active note are mentions: `mem_`, `imp_`,
`corp_` and `doc_`, followed by 8 to 64 lowercase hexadecimal characters. Prose
and inline code count; code blocks, comments and front matter do not. A mention
resolves among visible targets when read, an ambiguous prefix is refused, and a
mention does not follow a replacement. Cite only what a claim rests on, and
write the id of a memory it replaces or only names as a mention: a citation to
a retired memory reads `gone`, and the correction itself records the
replacement.

When `support` flags a citation, check the source, then repair it with
`update_citations`:

| Status | Repair |
|---|---|
| `changed`, and the source still supports the claim | Renew it by its edge id, binding it to the source as it reads now |
| `moved` | Edit it in place by its edge id, with the target and quotes it should have now |
| `gone`, because the source no longer exists | Remove it |
| The claim is wrong | Correct the memory instead |

A repair block cuts a path longer than 160 bytes and marks it
`target_path_truncated` or `moved_to_truncated`; `inspect` shows the path whole.
The store keeps the citations a correction added without recording whether each
was carried over or named in the request, and does not keep the ones it
dropped: `correct_memory`'s reply is the only place those two lists appear.
Inspecting a correction by its `corr_` id counts a memory the read cannot open
rather than naming it, and a correction none of whose memories opens is not
found. An undone correction keeps its id, its dates and the memories it
restored; its reason and a removed replacement are gone.

### Notes

A note carries no citations: it points at a memory, passage or document by
writing its id, and evidence for a claim belongs in the memory's own citations.
Editing a note overwrites its text and withdrawing deletes it; neither keeps the
earlier text. Its `note_id`, which recall and browse previews also show, names
it for an edit or a withdrawal. Notes stay on a retired memory and return with
it when the correction is reverted. On imported memory, a note survives a
heading change and is deleted when its passage's words change or the passage
goes.

### Code references

A memory's code references are the file paths, code names and command flags its
text mentions. Daecore tracks them for owned memories only; an imported memory
is kept by its agent and has none.

- **What counts.** Daecore's own record ids and plurals of capitals in prose,
  such as `RFCs`, count only when the memory calls or indexes them. A test
  selector such as `tests/test_x.py::test_y` names only its file. A path
  outside every enabled workspace is set aside until one holds it, and scans
  never expand `~`.
- **When a reference is flagged.** `support.code_references.missing` counts
  references present after the memory was saved and absent across complete
  workspace scans for at least 24 hours; `since` is the latest disappearance. A
  reference still present in another registered workspace does not qualify,
  and unknown coverage, such as an interrupted scan, cannot establish absence.
- **Timing.** Scans run hourly while Daecore runs, so a warning can arrive later
  than 24 hours. Each check publishes its results whole, and every view shows
  the last published results until the next, through a restart too.
- **What to do.** Check the current code before deciding the claim is outdated.
  `inspect` with `include: ["code_references"]` lists each reference and its
  workspaces. A correction clears the warning and starts new observations for
  its replacement; a note alone does not. The warning changes neither ranking
  nor tier. `browse` with `where: {"code_references": "flagged"}` lists every
  flagged memory, and `fetch_stats` counts them.

### Review queues

`health` reads its two review queues only when `include` names them, and
`daecore memory health` shows both:

- **`code_references`** counts the flagged memories, references missing
  everywhere for less than a day, references awaiting a check
  (`awaiting_check`) since the memory's text was saved, undone or released
  from a hold, and those the last check found inconclusive (`inconclusive`),
  because a file being saved could hold them. `health` shows the first five
  flagged memories, most recently missing first, and says `complete: false`
  until the first check publishes. `daecore memory health` also counts the
  references out of view: what the checks can see changed in a way that could
  hide them. `daecore memory health -v` and `health` with `telemetry` count the
  references no registered workspace ever held (`not_tracked`), which are never
  a problem; `telemetry` also counts those out of view (`out_of_view`).
- **`citations`** counts visible current citations whose support is changed,
  gone, probably moved or unresolved, meaning the cited target is missing or
  hidden from this reader, as when its source or workspace is disconnected;
  check access before removing the citation. Pending evaluation is separate.
  `health` gives the
  first five memories holding them, owned first, worst first, then newest, each
  with the repair its worst citation needs, and its `next` names the `browse`
  call that lists them all; `daecore memory health -v` lists every one.

These counts describe indexed support, not verified truth. While a forget is due
but not yet applied, both leave citations out rather than read memory it will
erase, and `health` names the queue it could not read.

## Follow corrections without treating old wording as current

| Situation | What the reply means |
|---|---|
| A was replaced by B, then B by C | A's immediate `replaced_by` and resolved `current_id` are different facts. Follow the reported history route for intermediate decisions. |
| Several inputs were merged | Each relationship belongs to its correction event. A merge is not presented as one linear chain. |
| A was withdrawn without a replacement | A remains inspectable history but has no current replacement. |
| The visible history is bounded or incomplete | Counts, `older_history`, the resolution state and continuation distinguish what was shown from what is known. No intermediate record is mislabeled as the current conclusion. |
| An accidental correction was canceled | Its detour disappears from effective lineage. A replacement created by that correction is deleted and cannot be inspected; minimal cancellation audit remains. |

Ordinary recall excludes retired bodies. Graph walks can reach retained retired memories, and explicit
history requests can return retained old bodies with their state. An old ID in a
citation or a correction notice does not make its wording current. Citations are
not silently redirected to a replacement. A correction's reason is prose and
cites nothing; a citation's repair handle names the memory whose body holds it.

Workspace names describe origin, not restrictions on shared memory or proof
that two sources independently verified a claim. Diagnostic hashes describe
identity, not factual reliability.

## Copy reviewed-state tokens exactly

`mem_` identifies content. `memory_revision` identifies the saved instance and
the editable state the agent reviewed. Notes, citations and corrections can
change that state while leaving the body and `mem_` ID unchanged. Reads do not
invalidate it. Deleting an instance and deliberately saving the same wording
again produces a new reviewed state despite reusing the content ID.

For example, inspect A, review its wording and copy its `memory_revision` into its
`correct_memory` target. If another agent adds a note before the write, the token
no longer matches and the correction refuses without applying it. Read A again,
consider the note, then decide whether the correction still makes sense. A merge
carries one token per target; an existing replacement needs its own token too.
Citation and note revisions additionally identify the particular part being
edited. Never shorten, manufacture or automatically refresh these tokens
without reviewing the changed evidence.

`updated_at`, shown when it differs from `created_at`, is the time of the
memory's last recorded action, including a recall that returned it for
lifecycle credit. Adding a note or changing citations leaves it unchanged. It
is not an edit time: compare `memory_revision` to learn whether the state you
reviewed changed.

## Distinguish a new decision from undo

A real A → B → A decision uses a new `correct_memory` correction (`replace` or
`merge`) with a new reason and date. Exact A wording reuses its content ID and
retained notes/citations, without pretending they were freshly verified. Include
the still-current replacement among the correction's targets. If no current
replacement remains, inspect the
withdrawal and use exact `remember` wording with explicit `readopt`, its
`retirement_revision` and a new reason. Ordinary duplicate saves cannot revive it.

`revert_correction` only cancels an accidental correction. It takes the
correction ID, not a memory ID or explanation. It refuses if deleting the newly
created replacement would break saved links/citations or discard later authored
work, or if required dependency checks cannot finish. Such a refusal names up to
five pieces of that work in `blockers`, with `blockers_total`, and `next` offers
the forward correction instead. Merely reading the
replacement does not block undo. Reused records are preserved and return to their
prior state. A mistaken revert needs a new correction; revert does not undo itself.
See [memory behavior](../architecture/memory.md#correct-the-claim-that-is-already-saved).

## Recover a lost response or continue a read

Within the replay window, retry the identical mutation arguments. A committed
retry does not apply the change again, except a code reference acknowledgment
or its withdrawal, which runs again on the present state. `retry.replayed` and
`retry.result_availability` distinguish the recorded result from current state;
old receipt tokens are not newly verified tokens. After the window, inspect
current state before deciding on another write. An unsupported old argument,
including a removed revert reason, is refused rather than silently rewritten.

Pass a continuation back with the same reference and requested sections.
Changed state, access or incompatible continuation data requires a fresh read.
Do not concatenate pages from different observations or substitute a new
same-looking memory. Documents page by exact character offset; retained memory
bodies currently remain whole, including an oversized historical body alone.
That whole-body behavior still needs qualification through each installed host.
Server byte checks do not prove what a host delivers to its model.

Cancellation and permanent-forget decisions survive supported restore, while
preserving their different rules. A device transfer applies the receiving
device's own decisions and carries none from the exporting device. They cancel saved instances,
not all future statements with identical wording. Recovery publishes the exact
source snapshot it checked, then ordinary refresh can observe later edits.
See [storage and recovery](../architecture/storage.md).
