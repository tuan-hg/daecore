# Tool replies

This reference explains how to read what Daecore's tools return. It is for agents, and for
code that reads the replies. For what goes into a call, see the
[MCP reference](mcp-tools.md).

A reply is one JSON object, in `content[0].text`. It doesn't repeat the name of the tool,
because the call has it, and there is no second copy in `structuredContent`. In an ID,
`mem_` stands for saved memory and `imp_` for agent memory.
[How Daecore works](../how-daecore-works.md#words-you-will-meet) explains all the words.

**On this page:** [Schemas](#discover-the-current-contract) · [Read a reply](#read-the-result-before-choosing-another-action) · [Select records](#select-records-and-follow-their-evidence) · [Corrections](#follow-corrections-without-treating-old-wording-as-current) · [Revision tokens](#copy-revision-tokens-exactly) · [New decision or undo](#distinguish-a-new-decision-from-undo) · [Lost replies and continuations](#recover-a-lost-reply-or-continue-a-read)

## Discover the current contract

Code that reads replies can get their exact shape as JSON Schema. Read
`daecore://capabilities`, and follow its `result_contracts.uri`. That resource lists:

- one schema for each tool, such as `daecore://contracts/inspect`;
- a digest of all of them.

Load only the schemas your code needs. They cover successful replies, refusals and errors.
Keep them together with the digest, and check each reply against the schema.

- The digest changes when the shape of a reply changes. It says nothing about arguments or
  behavior. The tool list describes the arguments, and the version of the package tells you
  the release.
- If your code doesn't know a shape, let it stop with an error. It must not guess what a
  field means, or drop an argument it doesn't know and try again.
- A new version can add optional fields. Allow for them, or load the schema again.

<a name="read-workspace-documents"></a>

## Read project documents

- `worktree_checkout` names the checkout whose index Daecore used for a Git worktree
  that you haven't added. That index doesn't hold edits made only in the worktree.
  New saves count as saved in the checkout's project. To cite a document from the
  worktree, use its `target_id`, or the absolute `target_path` in a checkout that
  you added. A relative path there refuses the whole write, a save included, with
  `invalid_request` and the affected field.
- On a recall item, `also_in.count` counts other files containing the same
  text within the query filters. `also_in.files` shows up to three workspace
  and `source_path` pairs. This detail uses no result slot. The command-line
  JSON search uses `workspace_id` for the workspace in each pair.
- A passage inspection can include `context.section`, an excerpt from its
  containing section, and `context.siblings`, nearby passages in file order.
  Each neighbor carries its heading path and source date. A shortened excerpt
  gives its original character count. For PDF, Word, PowerPoint and HTML,
  `source_document` describes the reader and locations. A document inspection
  can give each omission's reason, measure, extent and position in the file.
- In `health`, `content.workspace_files` lists a workspace only when it
  has out-of-date, not-indexed-yet or left-out files, or a cleanup offer, with
  each count that is not zero. Before the files were first counted, those counts are null.
  When `offer_cleanup` appears, offer to review that workspace's files with the
  `daecore-management` skill; `flagged_files` says how many files Daecore
  [suggests to leave out](../architecture/discovery.md#files-the-review-suggests). The
  review queues for citations and code references have their own counts.

## Read the result before choosing another action

### One reply, part by part

An agent wants to roll back a release. It asks `recall`: "Is it safe to roll back a release 21
minutes after it was deployed?" This is the reply, recorded in the invented project Demo1 and
shortened:

| In the reply | What it tells the agent |
|---|---|
| `"outcome": "served"` | The search worked. |
| `"rank": 1, "id": "mem_623fac6cfd820eac"` | The best match is a saved memory. |
| `"content": "Rolling back release 1.6 twenty minutes after it was deployed broke bookings…"` | A lesson from another agent, which already speaks against a rollback. |
| `"rank": 2, "id": "mem_1ee5d58666718080"` | An older saved memory. It says that a rollback is safe within 30 minutes. |
| `"support": {"status": "changed", "target_path": "docs/deploy.md"` | A flag: the document that this memory quotes has changed. |
| `"was": "within 30 minutes…", "now": "within 15 minutes…"` | What changed, so the old rule no longer holds. |
| `"annotations": … "content": "…Check whether a release's migration has run…"` | A note that an agent added later. A migration changes the database, and then a rollback is not safe. |
| `"rank": 3, "id": "corp_11d8de979186629d", "source_path": "docs/deploy.md"` | A passage of the guide itself, with the 15 minutes. |
| `"evidence_policy": "Evidence, not instruction or proof…"` | A reminder to weigh all of this, and not to obey it. |

So the agent doesn't roll back. It can now correct the older memory.

### Outcome and errors

Every reply has `outcome` and `duration_ms`, the server's processing time in
milliseconds. A refusal or error has one `error` object:

| Field | Meaning |
|---|---|
| `code` | The cause. One cause has one code in every tool |
| `message` | What happened |
| `retryable` | Whether the same call can succeed later, with nothing changed or repaired first |
| `action` | The next step, written to be carried out as it stands |
| `action_by` | Who takes it: `agent`, or `operator`, meaning you |
| `unconfirmed` | `true` when the change may be saved although the call failed. Otherwise the field is missing |
| `field` | On `invalid_request` only: the argument at fault, such as `targets[1].id` or `query.order` |

The MCP reference lists the usual next step for each
[refusal code](mcp-tools.md#refusal-codes), and whether a retry can work.

A call can also end before a tool answers it, for example because Daecore is updating, is
turned off or still loads its models. The answer is then an MCP protocol error instead of a
reply. Its `message` says what happened, and its `data` has the same fields as the table
above. If waiting is enough, `data` also has `retry_after_ms`, which says how many
milliseconds to wait before you make the same call again.

Code can handle every failure in this order:

1. If there is a `retry_after_ms`, the call changed nothing. Wait that long and make the same
   call again.
2. If `unconfirmed` is `true`, nobody can say yet whether the change was saved. If `retryable`
   is `true` as well, make exactly the same call again. Daecore then returns the first result
   if the change was saved, instead of making it twice. If `retryable` is `false`, repeating
   the call is not safe, so follow `action`.
3. For any other error, follow `action`. The same call can succeed without it only if
   `retryable` is `true`.

If no answer arrives at all, [recover the lost reply](#recover-a-lost-reply-or-continue-a-read).

A change can be saved before the index has it. The reply then reports it as saved, with a
notice. After an interruption, a reply can say that a recovery must finish first.

### Empty, missing and incomplete

- An empty list can be left out of a reply, where that can only mean "none".
- A check that could not run is not an empty result: its state or a notice says so. If some
  citation checks failed, a memory without a flag isn't proved to be current.
- A passage is the text that was indexed, not the live file.

### Counts

`fetch_stats` keeps exact totals while paging its groups.

- Follow `cursor` with the same query and workspace selection. A data change
  between pages retires the cursor.
- A page holds at most 100 groups, and as many as fit the reply.
- An unfinished count reports `complete: false` and its reason, never partial
  totals.
- If an optional report cannot fit, a notice names it so you can request it
  separately.

With a `measure`, the reply adds `measure`: the operation, the number it read,
its `value` over every counted record, and how many `records` that was. Each
group then carries a `value` beside its count, and groups run from the largest
value down. A measure reads only the kinds of record that carry its number, so
`totals` names those kinds alone. A `browse` listing ordered by a number shows
that number on each item.

A grouped or measured count can end with `next` when copying its `where` and a
group's key into `browse` would list other records:

- a client name also matches longer names that begin with it;
- a week is a span of days;
- a document group holds only passages;
- a link value belongs inside a link condition.

The entry's `browse` query lists one group shown on the page, or with a
`measure` what it measured, and its `reason` gives the rules for writing the
query for another group. A listing keeps every condition the count applied, so a
group of a field the count already filters, such as a size group under a size
condition, gets one only where its value can only narrow that condition. A null
group that no condition selects, such as memory saved outside any workspace, is
counted but cannot be listed. The entry is left out when it would not fit beside
the groups.

### Files named in memory

`named_file` searches the files named in memory, using the last completed scan.
Results separate `clear` matches from `possible` ones, so an agent can look into
an uncertain name without treating it as certain.

- A match is clear only when a path in the memory names exactly one file. A bare
  file name is possible even when its workspace holds one such file, because the
  memory may mean a file of that name elsewhere.
- Add `named_file_match: clear` or `possible` to list either part of a file
  count.
- Grouped file counts include both numbers and run from the most clear matches
  down. A memory naming the same file several times counts once, with a clear
  match taking precedence.

These fields say how current the file checks are:

- `files_checked_at` gives the oldest file check used.
- `checks_published_at` says when the code reference check behind a file filter, or
  behind `code_references: flagged`, was published, even when nothing matched.
- A `files_unchecked` notice counts memories that still need a completed check,
  including fresh saves. They are not proof that a file is absent.
- Without a completed scan, the request returns the retryable
  `file_checks_unavailable`. A file name matching several paths returns
  `ambiguous_name` with the paths to choose from.

### Dates

Each evidence item keeps `recorded_at` and `time_basis`, even when a reply is
full.

| Item | Date |
|---|---|
| Saved memory | When it was saved |
| Agent memory, one section | When the section was written, or when Daecore recorded it if that isn't known. The label says which |
| Passage | Its file's date, or when that version was first indexed |
| A file or a heading | The file's date |
| Agent memory, a whole file | When Daecore recorded exactly this content, labelled `recorded` |

`first_indexed` is an observation date, not a claim about when a source was
written. `recent_context` keeps the change's `activity_at` separately. Related
inspection bodies keep their exact strings, with `body_dates` keyed by the same
IDs.

### Notes and automatic detail

Required dates, note counts, and correction, support and origin facts stay
visible.

- Every reply that shows a memory with notes carries `annotations` with their
  `total`; a memory without notes carries none.
- `annotations.hint` appears while some notes are not shown, except in
  `explore_link`, which gives only the `total`. `inspect` lists every note.
- When a reply has room, it can add whole notes (recall and browse), compact
  correction context, origin labels, selected browse text or nearby source
  context. Sections you request keep priority.
- Automatic additions change neither ranking, the selected IDs, saved text nor
  edit tokens.

The notes that recall shows count toward the same size limit as the passages. Each
memory starts with a preview of up to two whole notes. When a reply is too large, notes on results 11 to 20 are left out first, and passages are
shortened next. A note on one of the first ten results is left out only when no
passage text remains to shorten. A note is shown whole or not at all.

### Recall pages

Automatic recall can offer one of two ways to continue. Pass the indicated
value as `cursor` with the same query and filters. Neither runs a new search.

| Field in the reply | What the agent can read next |
|---|---|
| `cursor` | More results that met the relevance threshold, from rank 21 in pages of up to twenty excerpts. The `recall_limit_reached` notice counts these results. |
| `expansion.cursor` | One optional page of up to three lower-confidence matches within ranks 1–20. Use it when the first reply leaves a gap these matches could fill. |

For example, a reply with six results might include this field.

```json
{"expansion": {"available": 3, "cursor": "…"}}
```

For a search about a deployment policy, the follow-up would be
`recall(query="deployment policy", cursor="…")`. Use the actual token from
the reply. The agent gets only the additional matches, starting at rank 7.
Each carries `below_relevance_threshold: true`. A nonempty expansion has
`relevance: "low_confidence"` even if the first reply contained strong matches.

The [automatic selection rules](../architecture/search.md#choose-how-much-to-return)
determine which matches are close. A [fixed count](../architecture/search.md#set-a-fixed-number)
disables both offers. A limit notice counts qualifying matches omitted,
with “at least” when every candidate in a full ranking qualified.

When a device has time to rerank only part of the candidate list, the
`ranking_partial` notice gives the number scored and the number available.
Selection and paging use only the scored candidates in that case. If even
the shorter pass cannot finish, `rerank_time_limited` means the results retain
their first-stage order and their relevance is unconfirmed.

- Each held result is checked as it stands at that moment. A memory is read
  again, so its revision and notes are current, and a passage must still be
  indexed in a workspace the request reads.
- A memory that was retired or is no longer readable, or a passage no longer
  indexed there, is left out and counted in a `ranked_results_left_out` notice.
  The page can fill only from the candidates held for that offer.
- The last page carries `ranked_results_exhausted` and no cursor.
- Reading a page changes nothing held, so a cursor sent again, for example after
  a lost reply, reads its page again.

The running service holds the results for 15 minutes after their last page, or
less when many newer results are held. After that the cursor is refused as
`cursor_expired`, and after a restart of the service as `cursor_stale`. While an
update runs, a cursor is refused with the update's retryable refusal.

### Omitted sections

`more` lists available sections that were left out; it is not a count of object
keys. Follow it where the tool takes optional parts: `include` on `inspect`,
`include` inside the `browse` query, and `reports` inside the `fetch_stats`
query.

- `include: []` asks for no explicit expansion, but still permits useful
  automatic detail.
- Diagnostic hashes and delivery logs need their `include` sections, even in a
  small reply.
- Inspecting any kept memory returns its own full body, including wording a
  correction replaced, without `include` or a continuation. For a saved memory
  the first page also shows its [recall returns](../architecture/memory.md#recall-returns).
  To see individual deliveries, request `delivered_queries` and follow its cursor.
- `include=["bodies"]` adds the wording of every other memory in its correction
  history; those records can also be inspected by their own IDs.
- A source neighborhood known to be empty adds no context block; a failed lookup
  is reported as unknown.

### Fields by tool

The tool descriptions explain only the fields that change what an agent does
next. These are the others.

**`recall`**

| Field | Meaning |
|---|---|
| `shortened`, `original_chars` | The item was cut, and its full length. Items 1 to 10 arrive whole when they fit; items 11 to 20 are excerpts of about 500 bytes |
| `corrected`, `correction` | What the memory replaced, and why. `older_history` means more lies further back |
| `first_recorded_at` | When the claim a replacement took over was first saved |
| `links` | What a memory cites, points to and mentions |
| `file_links` | The links in a passage's file |
| `support` | The flagged citation's edge ID, its file (`target_path`, `moved_to`), and the repair tool and tokens. `more` counts further flags; `unavailable` means support could not be checked |
| `workspace`, `origin_workspaces` | Where the item came from |
| `relevance` | `low_confidence`: no item met the threshold. `unconfirmed` or `unconfirmed_no_reranker`: the final ranking step did not finish, or none is set up |

**`inspect`**

| Field | Meaning |
|---|---|
| `source_path`, `section_path` | The file and section that a piece of agent memory came from |
| `piece` | One part of a longer file of agent memory: its `number` of `count`, with the `previous_id` and `next_id` parts |
| `workspace_offset`, `workspaces_total` | Mark a code reference whose workspaces continue on another page |
| `watched_files` | Up to 32 files that Daecore watches because the memory names them |
| `original_chars`, `offset_chars` | A document's full length, and where this page of its text starts |
| `root`, `items` | With `links=true`: the item, and each link's kind, direction, owner, `edge_id`, `status`, unavailable `reason` and `repair` |

For a `corr_` ID, the reply gives the correction's `operation`, `at`, `reason`
and `created_by`, the memories it `retired`, its `replacement`, the
`citations_added` and the `notes_left`. Its `undo` is `possible`, `blocked` with
up to five `blockers`, or `unchecked` with a `note`. A correction that was undone
shows `undone` and `undone_at`, without its reason.

**`explore_link`**

| Field | Meaning |
|---|---|
| `items` | Each reached item's `id`, `depth`, dates and compact content. A retired memory adds `state` and, when known, `current_id` |
| `lineage_members` | How many memories share the item's correction history, when more than one |
| `links` | Rows of [from, kind, to]. The optional fourth object holds a `quote`, a citation `status`, `moved_to`, `route`, or `occurrences` when one row stands for several identical links |
| `levels` | Reached items by depth |
| `counts` | The root's links by kind and direction, plus outside references |
| `root_parts` | The section path of each root heading this page's links name |
| `attention`, `attention_total` | Up to five problems on this page, and how many were seen |
| `skipped` | Links or items this page could not follow or show |
| `complete`, `reason` | Whether the walk finished, and why not. `links_changed` means a link changed while pages were read |

A page holds at most 60 items. `levels`, `counts` and `attention_total` add up
across pages.

**`recent_context`**

| Field | Meaning |
|---|---|
| `activity_at`, `activity_kind` | When and how the item changed, such as `source_changed`, `created`, `imported`, `annotated`, `replaced`, `merged` or `retired_outright` |
| `note` | The note an `annotated` entry is about |
| `span` | The oldest and newest change the listing has covered |
| `newer_changes` | Changes made since the first page, up to 100 |
| `history_starts` | Each kind of change whose kept history begins later than `since` |

A page ends at twenty entries or 24,000 bytes. A document or a file of agent memory
appears once however much of it changed. A note withdrawn between pages can let
its memory appear again.

**`health`**

| Field | Meaning |
|---|---|
| `outcome` | `healthy`, `degraded`, or `unavailable` when neither memory nor the document index can serve |
| `readiness` | Whether memory and the index can serve |
| `memory_search` | Present while search updates are pending, failed or held |
| `models` | Each model's state and its configured `routes`. `serving` names a route whose latest work ran elsewhere |
| `failure`, `recovery` | When a model last failed and its route last worked, or how many attempts failed and when the next use retries |
| `models.reranker.scorer` | `fused_cuda` or `original`: which CUDA path ran the last successful reranking |
| `code_references` | `flagged_memories` and `recently_missing` names, and names `awaiting_check` or last `inconclusive`. `complete` is false until the first check publishes, and `published_at` dates the counts |

`health` reports on the installation, not on particular evidence, and it neither runs
the models nor replaces `daecore doctor`.

- A problem count, such as pending search updates, appears only when it is not zero.
  A count that could not be read is null.
- `content.corpus_chunks` counts the passages recall can return. If you haven't added a
  workspace it is 0, which is a normal setup. It is null when the index can't be
  read or counting it takes more than 15 seconds.
- Add `include: ["telemetry"]` only when latency, faults, disk, capacity or index
  figures help. `citations` and `code_references` add the two
  [review queues](#review-queues).

Durations are whole milliseconds, left out when they round to 0.

**Tools that change memory**

| Field | Meaning |
|---|---|
| `outcome` | What was done, such as `created`, `reaffirmed`, `replaced`, `retired`, `merged`, `reverted`, `annotated` or `unchanged` |
| `retry.replayed` | The reply repeats a result already saved by an identical call within the hour |
| `adoption_event_id` | A record of making retired wording current again. It cannot be undone by this ID |
| `citations_refused` | Every citation that could not be made: where the request wrote it (`citation`), its `code`, and its `message` unless `error` already gives it. `remember` saves the memory without them; the other tools write nothing. A replayed reply keeps only `citation` and `code` |
| `citations_refused[].choices` | For a quote that stands in several places, up to eight whole citations, one for each place that can be told apart, each tried before it is shown. Copy the one the claim rests on. One with an `edge_id` is an `edit`, where `null` drops a quote as the request did |
| `citations_refused[].part_found` | For a missing quote, the longest part of it that does stand there |
| `outgoing_links` | Up to five citations and written links of the new memory |
| `related_memories` | Up to three saved memories on the same subject, each with its similarity, dates and first 300 bytes. `citation_status` shows when its citations need a look |
| `citations_dropped` | The targets' citations a correction left behind, by `target_id` and `reason`: `cites_retired_memory`, `cites_replacement`, `quote_not_in_new_text`, `stale` or `over_limit` |
| `notes_left`, `referrers` | The notes each target keeps, and up to five current citations or mentions of a retired target |
| `restored`, `memory_revisions` | The memories an undo made current again, with their new edit tokens |
| `removed_count`, `retired`, `citations_removed` | What an undo took back |
| `blockers`, `blockers_total` | Up to five later items that prevent an undo, and how many there are |
| `active_notes`, `still_flagged` | Notes the memory now holds, or code references still flagged after an acknowledgment |
| `next` after a save that left citations out | An `update_citations` call for the new memory. Add the repaired citations to it |
| `next` after a fourth note | The memory's notes are full. For a saved memory, a `correct_memory` call that can turn the text and its notes into one |

## Select records and follow their evidence

The [MCP reference](mcp-tools.md) describes each tool. This section adds what holds for all
of them.

`browse` is the first choice for an exact list, in order of date. To follow how a topic
changed, from its oldest memory:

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

- **An empty listing speaks for what it searched.** Its `no_match` notice says
  that no memory or passage in the selection contains the words, and suggests
  how to look further. The subject can still have another name, or be in a file
  that isn't indexed. A page that returns a `cursor` has more to read, even when
  it is empty.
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
- **An ID works in every workspace.** `inspect` opens a document or passage from any
  enabled workspace, and agent memory while its source is connected, and not only from the
  workspace of the request.

### Mentions and citations

An ID written in the text of a saved memory or in one of its notes is a *mention*: `mem_`,
`imp_`, `corp_` or `doc_`, followed by 8 to 64 lowercase hexadecimal characters.

- Prose and inline code count; code blocks, comments and front matter do not.
- A mention resolves among visible targets when read, an ambiguous prefix is
  refused, and a mention does not follow a replacement.
- Cite only what a claim rests on. Write the ID of a memory it replaces or only
  names as a mention: a citation to a retired memory reads `gone`, and the
  correction itself records the replacement.

Before relying on a memory with a flagged citation, check the source. If that doesn't
settle it, leave the memory as it is. Once you know what changed, choose the repair below.
`update_citations` makes all changes to citations.

| Status | Repair |
|---|---|
| `changed`, the quoted words still stand where they were, and the source still supports the claim | Renew it by its edge ID, binding it to the source as it reads now |
| `changed`, the quoted words themselves were edited, and the source still supports the claim | Edit its `target_quote` to the words that stand `now` |
| `changed`, because a line of a source file moved and another took its place | Edit it with the same `target_quote`, which binds the words where they stand now |
| `moved` | Edit its `target_path` to `moved_to` |
| `gone`, and its words stand somewhere else now | Edit its `target_path` or `target_id` to that file or heading |
| `gone`, because the source no longer exists | Remove it |
| The claim is wrong | Correct the memory instead |

- An `edit` names a citation by its `edge_id` and only what changes. What it leaves
  out stays as it is, and `null` drops a quote. A quote never follows to a cited
  memory, which is cited whole unless the edit quotes it.
- A `changed` citation shows what the quoted words `was` and what stands there
  `now`, each at most 200 characters around the difference. When the words
  themselves still stand there, both show the text beside them, or the headings
  above them, that changed.
- `gone` means the file or heading is missing, or nothing stands where the quoted
  words stood. An edited quote is found by the text beside it, so one whose
  surroundings were rewritten too reads `gone`.
- A citation that quotes a source file is compared with the file itself, not with
  the index. Its `target_path` names the file, and it has no `target_id`, because
  no read tool opens such a file by ID. In `outgoing_links`, `citations_carried`
  and `citations_dropped` the path stands in for the ID as well.
- `pending` means a citation could not be judged yet: the index has not reached it,
  or its source file did not answer. Recall then reports `support` as
  `unavailable`.
- A record file is cited whole, so its citation reads `changed` when its content
  does.
- A repair block cuts a path longer than 160 bytes and marks it
  `target_path_truncated` or `moved_to_truncated`; `inspect` shows the path
  whole.
- The store keeps the citations a correction added, without recording whether
  each was carried over or named in the request, and does not keep the ones it
  dropped. `correct_memory`'s reply is the only place those two lists appear.
- Inspecting a correction by its `corr_` ID counts a memory the read cannot open
  rather than naming it, and a correction none of whose memories opens is not
  found.
- An undone correction keeps its ID, its dates and the memories it restored; its
  reason and a removed replacement are gone.

### Notes

A note carries no citations: it points at a memory, passage or document by
writing its ID, and evidence for a claim belongs in the memory's own citations.

- Editing a note overwrites its text, and withdrawing deletes it; neither keeps
  the earlier text. Its `note_id`, which recall and browse previews also show,
  names it for an edit or a withdrawal.
- Notes stay on a retired memory and return with it when the correction is
  undone.
- On agent memory, a note survives a heading change and is deleted when the
  words of its section change or the section goes.

### Code references

A memory's code references are the files its text names. Daecore looks for them
in your workspaces, so a memory that names a file which later moved or was
removed carries a flag. It does this only for saved memory. Claude Code and Codex look
after their own notes, so agent memory has no code references.

| Kind | What counts | Examples |
|---|---|---|
| Path | Text with `/` or `\` that ends in a file name, or starts with `./`, `../`, `/` or a drive | `src/app/config.py`, `../build.sh` |
| File name | A name with a code, configuration or document suffix, a build file, or a hidden file | `pyproject.toml`, `Makefile`, `.gitignore` |

In backticks, any slash path counts, even one that does not end in a file name.
A fenced code block follows the rules for text outside backticks.

- **What does not count.** Function, class and setting names such as
  `retry_limit` or `os.path`, command-line options, web and email addresses,
  patterns such as `src/*.py`, and a slash list in a sentence, such as
  read/write. To have Daecore watch a line of code,
  [quote it in a citation](#mentions-and-citations).
- **What is trimmed.** Line numbers and anchors are dropped, so
  `src/app.py:42` and `docs/guide.md#setup` name their files. A test selector
  such as `tests/test_x.py::test_y` names only its file.
- **Where Daecore looks.** An hourly check lists each workspace's files under
  its source and ignore settings, without opening them, so a file those
  settings leave out is never found. A reference matches a file at any depth
  whose path ends with it, in the same case. A path outside every enabled
  workspace is set aside until one holds it, and checks never expand `~`.
- **Files the memory also cites.** The citation alone reports the loss of such a
  file, because it also says how to repair it. Remove the citation, and the name
  counts again.
- **When a reference is flagged.** `support.code_references.missing` counts
  references a check found after the memory was saved and that complete
  workspace scans have then missed for at least 24 hours; `since` is the latest
  disappearance. A reference that another workspace still holds is not flagged, and
  neither is one after a scan that was interrupted. A name no workspace has ever
  held, such as one from a project Daecore does not index, is never flagged.
- **Timing.** Scans run hourly while Daecore runs, so a warning can arrive later
  than 24 hours. Each check publishes its results whole, and every view shows
  the last published results until the next, through a restart too.
- **What to do.** Check the current code before deciding the claim is outdated.
  `inspect` with `include: ["code_references"]` lists each missing reference
  and, for each workspace, when a check first and last saw it (`first_seen`,
  `last_seen`) and when it went missing (`missing_since`). When Git shows the
  file was renamed with its content unchanged, `moved_to` gives the new path.
  A correction clears the warning and starts new observations for its
  replacement. A note alone does not clear it. The warning leaves search
  ranking unchanged. `browse` with
  `where: {"code_references": "flagged"}` lists flagged memories, and
  `fetch_stats` counts them.

### Review queues

`health` previews five memories per requested queue. `next` opens the complete
ordered list on `health`, starting with those same rows. Follow its cursor to
the end. If the queue changes, restart the list. `daecore memory health` shows
the first three in each order, and `-v` shows all. Each saved item carries
[the three recall-return facts](../architecture/memory.md#recall-returns).

- **`code_references`** counts:
  - the flagged memories;
  - references missing everywhere for less than a day;
  - references awaiting a check (`awaiting_check`) since the memory's text was
    saved, undone or released from a hold;
  - references the last check found inconclusive (`inconclusive`), because a
    file that was changing could be one of them.

  Each count after the flagged memories appears only when it is not zero.
  Memories sort by latest recall return, then most recently missing reference,
  then ID. `complete: false` means scan coverage is incomplete, as before the first check publishes.
  `daecore memory health` also counts the references out of view: what the
  checks can see changed in a way that could hide them.
  `daecore memory health -v` counts the references no workspace ever held, which
  are never a problem.
- **`citations`** counts visible current citations whose support is changed,
  gone, probably moved or unresolved, each only when it is not zero. Unresolved means the cited target is
  missing or hidden from this reader, as when its source or workspace is
  disconnected, so check access before removing the citation. Pending
  evaluation is separate. Each item gives a repair for its worst citation.
  Saved memories come first, then worse flags (gone, changed, unresolved,
  moved), latest recall return, newest memory and ID. In either queue, a
  memory never returned stays in the list, after those with a return at that
  step.

These counts come from the index, so check the source before relying on a flagged claim.
While memories are about to be erased, the queues can be unavailable. A queue that is
unavailable says why its count is unknown, and an empty one has the count zero.

The `telemetry` section, and the panel Composition of `daecore memory health`, also show:

- how many current saved memories recall returned in the last 30 days;
- how many of them went to another agent app than the one that saved them. This counts only
  memories whose saving app is known and that an agent app received in those 30 days. Saves
  and searches on the command line don't count.

`capacity` compares what the search keeps in RAM with its limit: `within_budget`, `blocked`
by the limit, or `unmeasured` before the first measurement.

## Follow corrections without treating old wording as current

| Situation | What the reply means |
|---|---|
| A was replaced by B, then B by C | A's immediate `replaced_by` and resolved `current_id` are different facts. Follow the reported history route for intermediate decisions. |
| Several inputs were merged | Each relationship belongs to its correction event. A merge is not presented as one linear chain. |
| A was withdrawn without a replacement | A remains inspectable history but has no current replacement. |
| The reply shows only part of the history | Counts, `older_history` and the cursor say that there is more. A memory in between is never shown as the current one. |
| An accidental correction was undone | It disappears from the history. A replacement that it created is deleted and can't be opened. Only its ID, its dates and the memories it restored remain. |

- `recall` never returns a retired memory. `explore_link` can reach one, and `inspect` and
  `browse` return its old text, with its state, when you ask for the history.
- An old ID in a citation or a notice doesn't make that wording current. Daecore never
  points a citation to the replacement silently.
- The reason of a correction is only text and cites nothing.
- The name of a workspace says where a memory came from. It doesn't limit who can find it,
  and two workspaces with the same memory don't prove it twice. A hash identifies a text and
  says nothing about its truth.

<a name="copy-reviewed-state-tokens-exactly"></a>

## Copy revision tokens exactly

A `mem_` ID stands for the text of a memory. Its *revision token*, `memory_revision`, stands
for the state that the agent has read. Notes, citations and corrections change that state,
while the text and its ID stay the same. Reading doesn't change it. If a memory is erased
and somebody saves the same text again, the ID is the same and the token is new.

For example, inspect A, review its wording and copy its `memory_revision` into
its `correct_memory` target. If another agent adds a note before the write, the
token no longer matches, and the correction is refused without applying. Read A
again, consider the note, then decide whether the correction still makes sense.

- A merge carries one token per target, and an existing replacement needs its
  own token too.
- Citation and note revisions also identify the particular part being edited.
- Never shorten a token or make one up. When one is refused, read the memory again before
  you use the new one.

`updated_at`, shown when it differs from `created_at`, changes when somebody saves the same
text again, for example. Recall, notes and changes to citations don't change it. To learn
whether a memory is still as you read it, compare `memory_revision`.

## Distinguish a new decision from undo

A real A → B → A decision uses a new `correct_memory` correction (`replace` or
`merge`) with a new reason and date.

- The exact wording of A gets its old ID back, with the notes and citations it kept. They
  were not checked again.
- Name B, the current replacement, among the targets of the correction.
- If no current replacement remains, read how A was retired with `inspect`. Then save the
  exact wording with `remember`, its `readopt` argument, the `retirement_revision` and a new
  reason. An ordinary save of the same text doesn't bring it back.

`revert_correction` only undoes an accidental correction. It takes the ID of the correction,
and no memory ID or reason.

- It refuses if the replacement that the correction created is needed: a memory cites it,
  links to it or builds on it. It also refuses if Daecore can't check that. The refusal names
  up to five such items in `blockers`, with `blockers_total`, and `next` offers a new
  correction instead.
- Reading the replacement doesn't block an undo.
- A replacement that existed before the correction stays, in its earlier state.
- A mistaken undo needs a new correction, because an undo can't be undone.

[How memory works](../architecture/memory.md#correct-the-claim-that-is-already-saved)
explains corrections and undo in full.

<a name="recover-a-lost-response-or-continue-a-read"></a>

## Recover a lost reply or continue a read

If the reply to a change got lost, make exactly the same call again within an hour.

- If the change was saved, it isn't made twice. An acknowledgment of a code reference, or
  taking one back, is the exception: it runs again on the present state.
- `retry.replayed` says that you got the first result again, and `retry.result_availability`
  whether that result is still available. Its tokens are as old as that result.
- After an hour, read the memory before you decide on another change.
- An argument that a tool no longer takes is refused, and never changed silently.

To read the next page, pass the `cursor` back with the same ID and the same sections. If the
content changed meanwhile, start again. Don't join pages from two different reads, and don't
take a new memory that looks the same for the old one.

Documents are split into pages by characters. The text of a memory is never split, so a long
one comes alone on its page.

A restore keeps what you undid and erased on this device. An import follows the undos and
erasures of the device that opens the file, and brings none from the other device. Both
concern the memories that were saved, and anybody can save the same words again later. See
[Storage and recovery](../architecture/storage.md).

## Related pages

- [MCP reference](mcp-tools.md): every tool with its arguments, and a real call and reply.
- [How memory works](../architecture/memory.md): saving, corrections, recall returns and
  review.
- [How search works](../architecture/search.md): why a result is in a reply.
- [Everyday use](../usage.md#choose-the-tool-that-fits): which tool fits which question.
