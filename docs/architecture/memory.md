# How memory works

Daecore keeps saved memory separately from the search entries used to find it.
The saved record holds the text, its origin and its history; the search entry
helps retrieve that record alongside documents. This separation matters when a
save succeeds before search catches up, a correction retires old wording, or an
imported source disappears. This page follows those transitions. The
[MCP reference](../reference/mcp-tools.md) describes the tools and their exact
arguments.

**On this page:** [Save](#save-information-worth-retaining) · [What a save checks](#what-a-save-checks) · [Publication](#commit-the-record-before-publishing-it) · [Corrections](#correct-the-claim-that-is-already-saved) · [Recall returns](#recall-returns) · [Review queues](#review-flagged-memories) · [Agent memory](#keep-agent-memory-connected-to-its-source)

## Save information worth retaining

`remember` saves information useful in future sessions: facts about people and
places, preferences, events and plans, decisions and verified findings. The
agent that reads it later has none of the conversation, and may first see only
its opening sentence in a list. A good memory:

- opens with the fact or decision itself, in words someone would search for;
- holds one fact or decision, usually in three to five sentences, so it can be
  corrected without retiring unrelated information;
- says who it concerns, why, and when it applies or stops applying;
- keeps what someone reported apart from what was independently verified;
- gives a restriction its reason and scope, so later agents do not apply it too
  widely.

Consider this hypothetical decision: **“Keep the last successful site build
until a replacement passes its checks, so a failed build does not remove the
working site.”** It contains a choice and its reason, so it can stand on its own
when a future question asks why a failed build left the previous site available.

A session transcript, an unfinished proposal or an unrelated collection of facts
is a poor substitute for that focused record. Memory is not a task log either:

- The progress, status and next steps of work in hand stay in its own record,
  such as version control or a plan document. A defect about to be fixed is
  saved once, when the fix has been checked.
- A value another readable source keeps current, such as a version number in
  code, is better named than copied, because a copy goes stale unnoticed.
- Work is named by its date and what changed, not by a commit hash, which tells
  a later reader nothing and does not survive rewritten history.

## What a save checks

The write tool validates the body and any citations before saving, and refuses
rather than silently changing what it was given.

- **Length.** New text, from `remember` or a correction, must fit one search
  passage of the embedding model: 1,024 tokens with the default model, counted
  as the model reads it. Longer text is refused with its token count; split it
  into one memory per claim, or keep the longer material in a source document.
  A memory saved before this limit stays readable and correctable, and an exact
  repeat of it is still accepted. If the model's tokenizer is missing, the save
  asks you to finish setup or repair the models.
- **Citations.** A citation of a document, a passage, a source file or an
  imported memory must quote the words the claim rests on, as
  [citations preserve what was cited](documents.md#citations-preserve-what-was-cited)
  explains. A citation of a saved memory may cite it whole.
- **Attribution.** The record can carry the originating workspace and the known
  client and model; unknown attribution stays unknown. The workspace is
  provenance: a decision saved from one workspace is not restricted to it.

Exact content determines an owned memory's identity. Newline encoding and a
leading byte-order mark are normalized for that identity, while case,
indentation and other spacing remain significant.

**Repeats and retries.** A new save of the same current content reuses the
record and records a reaffirmation; it does not create a separate copy for
another workspace. With the same host runtime, arguments and workspace, an
identical tool call within the one-hour retry window replays its earlier
committed result without writing again, and sessions of the same host runtime,
such as Claude Code, share that replay scope. If the saved result has since
changed, the reply says that this retry wrote nothing and shows the current
state, naming the correction and its reason when a correction caused the
change. An unavailable result stays redacted. `origin_workspaces` in recall and
inspection can name several workspaces that saved the same text; that
attribution is not independent evidence that the claim is true.

**Similar memories.** Similarity can suggest nearby memories, but it never
merges a new body into one of them or rejects it as redundant: a valid, distinct
body is saved even if similar content exists. After the save commits, the reply
lists up to three saved memories whose cosine similarity is at least 0.40,
looked up for at most eight seconds. Each one whose citations recall would flag
shows its `citation_status`, so a memory whose evidence changed is not taken as
settled. When the lookup fails or runs out of time, the saved memory stands and
a notice says so. Treat the suggestions as possible relationships, not a
correction decision.

**Retired wording.** Remembering the exact text of a retired record does not
revive it. Outside the retry window it is refused with `memory_retired`, naming
the record, its replacement and the responsible correction where available.
Inspect the replacement and decide whether to correct it or undo an accident. If
no current replacement remains, `remember.readopt` can deliberately adopt the
exact wording again, with the reviewed `retirement_revision` and a new reason.
Ordinary duplicate saving cannot do this, and changing the wording only to get
past the refusal does not resolve the conflict.

## Commit the record before publishing it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/saving-dark.svg">
  <img src="../../assets/diagrams/saving-light.svg" alt="A save commits the record, its history and its search task together. The reply gives its ID for immediate inspection. The worker updates the index so searches can rank the memory. A failed index update is retried and the save stands. The reply can also list up to 3 indexed memories with cosine similarity of at least 0.40." width="886">
</picture>

The memory engine makes the stored change under the writer lock. The record, its
history events, the citations supplied with the save and the durable follow-up
work are committed together. The exact record is read again inside that
boundary, so an insert, forget or correction that landed first decides the
write. If saving fails, the tool reports the failure rather than claiming a
save. A write waits for a busy store as long as its call allows, and only then
returns a retryable result.

A successful save does not promise that the record is already in the ranked
search results. The save queues its search publication, bound to that record and
content revision. The task is stored with the record, not held in memory, so the
background worker resumes it after a restart.

To read a new save immediately, give its ID to `inspect`. Once the worker
adds the record to the index, `recall` and `daecore search` can rank it
alongside other matches. The related memories in a `remember` reply are
existing indexed memories similar to the new one. They help the agent
check for overlap. When that check produces a usable vector, Daecore
can start indexing the save while it finishes preparing the reply.
The reply can arrive before the worker finishes.

During a full refresh, Daecore can keep adding memories to the index
you are searching while it builds the replacement. This requires a working
index with the same embedding settings. Before switching, Daecore checks
the updated memories against the saved records, including corrections and
removals. If it cannot account for an index change, it keeps the current
index. Saves made during the switch stay queued for the selected index.

## Follow a publication failure

Suppose the build decision is saved, then the search index cannot accept its
update. The publication worker keeps the outstanding task instead of undoing
the saved record or acknowledging work that did not finish. It marks publication
complete only after the index change succeeds. A later attempt can safely repeat
the work if the index change completed but its acknowledgement did not.

Different failures are retried differently. Waiting for a key, a lock or model
preparation does not use up the failure budget of work that keeps failing on one
record, and the queue uses delays and attempt counts rather than a tight retry
loop. A persistent failure therefore needs diagnosis: "saved" does not promise
that every later publication attempt will succeed. Use the reported status and
the [troubleshooting guidance](../troubleshooting.md) instead of saving slightly
different copies to force them into search.

Readers defend the same boundary. A ranked memory must still match an eligible
saved record, including its current text, so an older index entry cannot bring
back a retired memory, an import whose consent was revoked or a changed body. If
the memory store cannot be read, search can report memory as unavailable while
still returning usable document evidence; it never treats the index copy alone
as proof that a memory is still eligible.

## Correct the claim that is already saved

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/corrections-dark.svg">
  <img src="../../assets/diagrams/corrections-light.svg" alt="An agent corrects a saved memory with a reason. The replacement becomes the memory recall returns, the earlier version is kept and linked in its history with the reason, and the correction can be undone. A correction can also retire a memory without a replacement or merge several into one." width="542">
</picture>

If the build policy changes, saving a new, unrelated memory would leave both
claims looking current. `correct_memory` states the change explicitly:

| Operation | What it does |
|---|---|
| `replace` | Retires an owned record with a reason and provides its replacement body |
| `retire` | Retires the record without a replacement |
| `merge` | Records one combined statement and retires the named inputs together |

The replacement is new text or, as `replacement`, a memory that is already
saved. An agent often saves a new decision before it finds the memory that
decision overturns. Naming the saved memory links the two, so the older memory's
history leads to the current one. A retirement records no such link: when its
reason names a current memory, the reply says how to make that memory the
replacement instead. New text that an existing memory already holds is refused,
so an existing memory takes over only when the agent names it.

Retirement keeps the earlier text and its correction history for inspection,
while excluding the record from current recall. It is distinct from permanent
[erasure](../erasure.md). Correction and adoption reasons are trimmed, then
refused if empty or longer than 256 characters.

A replacement stays out of ordinary search until the correction commits. The
engine rechecks every named memory under the writer lock, then commits the
changed records, the correction events and the search updates they need
together. A failure before that commit never exposes an unfinished replacement
as current.

`merge` is for owned records that really are duplicates or fragments of the
same fact. Similarity hints can help find candidates, but they do not decide
that a merge is justified: if one memory states a deployment policy and another
explains an exception to it, keeping the distinction may be more accurate than
combining them into a broader claim.

### Revision tokens

Memory reads return a `memory_revision` token with the text or state they
observed. Copy it into `correct_memory`, `annotate_memory` or
`update_citations`:

- Each `correct_memory` target carries its own token, and an existing memory
  named as the `replacement` carries its token the same way. The
  writer checks them all before applying any part of the change; a missing or
  stale token needs another read and a new decision.
- Notes and citations carry their own revision tokens, which identify the part
  being edited. A note is current state on its memory: an edit overwrites it, a
  withdrawal deletes it, and no event records either.
- A content-based `remember` is a separate assertion and needs no token.

Reading and delivery leave tokens valid; authored changes, corrections and undo
advance them.

- **Restore.** Restoring a checkpoint invalidates earlier tokens even if the
  text is identical. A failed restore that returns the exact prior installation
  keeps them.
- **Another device.** A memory added from another device gets a fresh token; an
  exact match keeps the token it already has on this device.
- **Retries.** An identical retry keeps its original receipt and reports
  changed state separately. Outside the one-hour replay window, repeating a
  citation edit needs the memory's current token; the edit's old citation token
  still identifies the change already applied, so it is not applied twice.

A bare memory id reads the retained instance now; pass `memory_revision` to
`inspect` to require a state you observed earlier. Tokens protect the reviewed
state, not the truth of its claims or the currency of outside evidence.

### Citations carried by a correction

With `citations` left out, a correction carries over the targets' citations
that still resolve, keeping their original evidence bindings, so changed support
still reads `changed` instead of appearing newly verified. A citation bound to
quoted words carries over only when the new body holds those words exactly once.
These are dropped:

- citations to records the correction retires;
- quoted citations whose words are gone from the new body;
- stale citations, and citations beyond the remaining capacity.

The reply lists `citations_carried`, and `citations_dropped` with each one's
reason. An unreadable citation index produces a retryable failure instead of
silently dropping support.

Pass a citation list to choose the replacement's support explicitly, or `[]` to
carry none. An existing memory reused as the replacement keeps its own citations
and reserves their places before anything is carried over. If its body or a note
already cites a record the correction retires, the correction is refused with
that citation's edge, so it can be removed first. Review the support for the new
claim even when the citations were carried successfully.

### Undo a correction

`revert_correction` cancels an accidental correction:

- If the correction created its replacement, undo removes that saved instance
  completely: it cannot be inspected or revived by an older backup or transfer.
- The originals return to their earlier states, and a minimal undo fact remains.
- An existing replacement is kept; one that was deliberately made current again
  returns to its earlier retired state.
- The cancelled correction's reason, and the citations attached to that reason,
  are removed from history. Its audit keeps the correction id, the dates and the
  states restored, so an old reason cannot expose a deleted replacement.

Undo takes no reason and does not expire. The engine refuses an undo that would
break saved links or citations, delete later authored work, or rely on an
incomplete dependency check; reading alone never blocks it. The check reads only
the memories, histories and indexed files that name or cite the replacement,
which the store's reference index finds. It runs before any write has to wait,
and again while the undo holds the write lock. Later accidental corrections may
need to be undone first; genuine later decisions must remain. Recovery applies
the same checks before publishing restored or transferred memory. An accepted
undo that was interrupted finishes forward, and ordinary writes wait until
recovery finishes.

### Return to an earlier decision

When a genuine decision returns from B to A, make a new correction with its own
reason and date. Exact wording reuses A's content-derived id and dated context
while keeping the decisions in between. Revert remains the separate operation for
cancelling an accident; if a revert was itself a mistake, make a new correction,
because there is no undo of an undo.

Making A current again needs a correction that targets its still-current
replacement: the engine will not silently withdraw B when an unrelated C is
replaced with A. If no current replacement remains, a deliberate
`remember.readopt` records a new adoption instead. It keeps A's dated notes and
citations, including support warnings; unchanged evidence can resolve again, but
that does not verify the citing claim. Readoption is available through `remember`
in MCP and the core API, not as a command-line save option.

### Add a note instead

Use `annotate_memory` to add a condition, qualification or warning to an
accurate memory.

- Notes leave the body, search ranking and recall returns unchanged.
- They can be added to owned or imported memory; a document passage must be
  corrected at its source.
- A memory has a bounded number of active notes. Editing or withdrawing a note
  uses its revision, so another writer's change is not silently overwritten.
  Citation edits likewise use their own revision token and leave the body
  unchanged.
- When you replace or merge a memory, its notes stay with the original
  wording. You can read them with `inspect`. The correction reply counts them
  in `notes_left`. If a note matters to the new decision, include that detail
  in the replacement or add a new note.

## Recall returns

The first page of `inspect` shows three facts for each saved memory:

| Field | What it measures |
|---|---|
| `last_returned_by_recall` | The latest recorded reply that listed this memory at ranks 1 through 20, or null if none did. |
| `times_returned_by_recall` | How many such replies listed it. A reply that listed it twice counts once. |
| `distinct_returns` | How many confident replies listed its exact current wording as a confident result at ranks 1 through 10, at least 24 hours after its previous distinct return. |

A delivered result at ranks 1 through 20 counts, even when its relevance is
unconfirmed. Command-line search returns at most ten. An
[optional expansion](../reference/mcp-results.md#recall-pages) counts only
when Daecore sends the additional results. Offering the page adds nothing.
Those extra matches are below the confidence threshold, so they never add
a distinct return. Results after rank 20 and exact reads such as `browse`
and `inspect` add nothing to these totals.

Daecore records the return after writing the reply. An interrupted recording can
leave a gap. Earlier versions recorded only confident replies, and earlier
distinct returns keep the spacing rules in effect at the time. A delivery tells
you what Daecore wrote, not whether the app used it.

Each saved memory has its own history on this device:

- A correction that creates new wording starts at zero; a correction into an
  existing memory keeps that memory's returns. Moving memories between devices
  follows the same rule.
- A recall leaves the memory's wording, revision and `updated_at` unchanged.
- Imported agent memory has no recall-return facts.

To list saved memories that recall has never returned, use `browse` with
`query: {"where": {"times_returned_by_recall": {"max": 0}}}`. Add
`"include": ["record_facts"]` inside `query` to see the facts on each row.
With `fetch_stats`, group by `recall_returns_to_client` to count memories per
asking app; a memory returned to two apps appears in both groups. For
individual replies, include `delivered_queries` in `inspect` and follow its
cursor.

## Review flagged memories

A memory can carry two kinds of flag: a citation whose source changed, moved, is
gone or cannot be resolved, and a code name it mentions that has disappeared
from the workspace. Before relying on a flagged memory, check the source or the
code. If the evidence contradicts the memory, correct it. If the evidence
confirms the memory, repair the citation or acknowledge the missing code
references. Leave the memory unchanged if the check is inconclusive. Follow
the same steps for any other flagged memory you choose to review.

On a review pass, work both queues in order:

- **Citations.** Saved memories come before imported ones, then the worst flag
  (gone, changed, unresolved, moved), the latest recall return, the newest
  memory and the id.
- **Code references.** The latest recall return, then the most recently missing
  reference and the id.

In both, memories recall has never returned follow those it has. See
[review queues](../reference/mcp-results.md#review-queues) for the previews and
how to reach the last item.

## Keep agent memory connected to its source

Daecore syncs agent memory from the dedicated memory locations of the supported
hosts. This is separate from indexing your workspace documents and from reading
host instruction files, skills or conversation logs. Synced records keep their
provider and source identity; they mirror the source's content and have no
recall-return facts. The [integration guide](../integrations/README.md) lists
which hosts can sync.

Import reads are bounded and validate the source files. Unsafe or unreadable
inputs, oversized bodies and invalid text are reported, and a file that changed
while it was parsed is not accepted as a stable read. Parsing maps the source
into memory records, which then reach search through the same durable
publication queue.

Imported dates describe a section's text, not the first time Daecore imported
its file:

- At the sync that first sees a section's text, the section takes the source
  file's write time, and later syncs keep that date while the section's bytes
  stay unchanged, even when another section changes.
- Changed section text takes the newly observed write time.
- Recall, browse and date filters use this date as `recorded_at` with
  `time_basis: "source_written"`; the record's local creation time stays
  separate.
- An import without a source write time falls back to its local recorded time
  and says so; a date in the prose is never used instead.

A sync tells absence from a failed scan. An unavailable folder or an unreadable
route is not enough evidence to withdraw everything that used to be there.
Positive evidence of removal, or repeated readable absence with the required
separation, withdraws the matching synced records. A partial scan reconciles
only the routes it actually covered, and the evidence of absence is saved with
each scan, so a missing source is never confused with an empty result caused by
a read failure.

A withdrawn record is deleted, as the passages of a deleted file are. Its notes,
its history and the evidence of its absence go with it, and it leaves search. If
the same text returns to the same source file, it is imported again as a new
record without the old notes. A citation another memory made to the deleted
record stays with that memory and is flagged as unresolved, so the claim can be
re-cited or corrected.

Consent is checked again whenever imported evidence is selected, so revoking it
excludes the source even while older search entries still exist. To change an
imported claim, edit the original memory file and let sync reconcile it;
replacing or merging owned memory does not take over that source's content. A
local note can qualify the imported claim without rewriting it. Removing a
synced record is a separate operation with its own checks, never an automatic
result of a host that is temporarily unreachable.

[Documentation index](../README.md) · [How search works](search.md)
