# How memory works

Daecore keeps saved memory separately from the search entries used to find it.
The saved record holds the text, its origin and its history; the search entry
helps retrieve that record alongside documents. This separation matters when a
save succeeds before search catches up, a correction retires old wording, or an
imported source disappears. This page follows those transitions. The
[MCP reference](../reference/mcp-tools.md) describes the tools and their exact
arguments.

**On this page:** [Save](#save-information-worth-retaining) · [Corrections](#correct-the-claim-that-is-already-saved) · [Recall returns](#recall-returns) · [Review queues](#review-flagged-memories)

## Save information worth retaining

`remember` saves information useful in future conversations: user facts and
preferences, events and plans, decisions and verified findings. Preserve who it
concerns, when it applies and its source. Distinguish what someone reported from
what was independently verified. Each memory should hold one fact or decision
so it can be corrected without retiring unrelated information.

Consider this hypothetical decision: **“Keep the last successful site build
until a replacement passes its checks, so a failed build does not remove the
working site.”** It contains a choice and its reason, so it can stand on its own
when a future question asks why a failed build left the previous site available.
This is one use of memory. A session transcript, unfinished proposal or unrelated
collection of facts is a poor substitute for that focused record. Memory is not a
task log either: the progress, status and next steps of work in hand stay in its
own record, such as version control or a plan document, and a value another
readable source keeps current, such as a version number in code, is better named
than copied, because a copy goes stale unnoticed. Work is named by its date and
what changed, not by a commit hash, which tells a later reader nothing and does
not survive rewritten history.

The write tool validates the body and any supplied citations before saving.
Memory has a content-size limit measured in UTF-8 bytes; an oversized body is
refused, not silently shortened. Split a large finding into coherent records or
keep the longer material in a source document. The saved record can carry the
originating workspace and known client or model attribution. Unknown attribution
stays unknown. The workspace is provenance: saving the decision from one
workspace does not restrict its later use to that workspace.

Exact content determines an owned memory's identity. Newline encoding and a
leading byte-order mark are normalized for that identity, while case,
indentation and other spacing remain significant.

A new save action with the same current content reuses the record and records a
reaffirmation. With the same host runtime, arguments and workspace, an identical
tool call within the retry window replays its earlier committed result, without
writing again. Sessions of the same host runtime, such
as Claude Code, share that replay scope. If the saved result has since changed, the reply
states that this retry wrote nothing and shows its current state, naming the
correction and reason when a correction caused the change. An unavailable
result stays redacted. Exact content does not create a separate copy for another
workspace. Optional `origin_workspaces` in recall and inspection names multiple
workspaces that saved that text; this attribution is not independent evidence
that the claim is true.

Similarity can suggest nearby memories, but it cannot silently merge a new body
into one of them or reject it as redundant. A valid, distinct body is saved even
if similar content exists. Nearby memories are looked up only after the save
commits, for at most eight seconds; when the lookup fails or runs out of time,
the saved memory stands and a notice says so. Review the suggestions as possible relationships,
not an automatic correction decision.

Remembering the exact text
of a retired record does not revive it. Outside the retry window it is refused
with `memory_retired`, naming the record, replacement and responsible correction
where available. Inspect the replacement and decide whether to correct it or
undo an accident. If no current replacement remains, exact wording can be
deliberately adopted again through `remember.readopt`, with the reviewed
`retirement_revision` and a new reason. Ordinary duplicate saving cannot do this;
changing wording only to bypass the refusal does not resolve the conflict.

## Commit the record before publishing it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/saving-dark.svg">
  <img src="../../assets/diagrams/saving-light.svg" alt="A save commits the record, its history and its search task together, and the reply gives its id. A background worker then updates the index; until it does, recall can show the memory as pending, outside the ranked results. If the index refuses the update, the task is kept and retried rather than undoing the save. The reply also lists up to 3 saved memories whose cosine similarity is at least 0.40, looked up after the save, so the agent can decide whether one states the same fact; nothing is merged automatically." width="886">
</picture>

The memory engine performs the stored change under the writer lock. Creation,
its history events, citation changes supplied with the save, and the durable
follow-up work are committed together. The exact record is read again inside
that boundary, so an insert, forget or correction that landed first decides the
write. If persistence fails, the tool reports that failure rather than
claiming a save. A write waits for a busy store as long as its call allows
and only then returns a retryable result.

A successful save does not promise that the record is already in the ranked
search results. The save queues its search publication, bound to the specific
record and content revision. The obligation is stored with the record, so it is not merely an in-memory
callback that disappears when the process stops. The background worker can
resume outstanding work from the durable queue.

For the build decision, this creates an ordinary intermediate state: the record
exists, but its search entry is still pending. Recall can expose a matching
recently saved record separately as `pending`, outside the ranked results. That
small addition is bounded and does not turn all unpublished memory into a
second ranking. Use the returned identity to inspect the saved record when you
need to check the write itself, and distinguish that check from proving normal
search publication has finished.

## Follow a publication failure

Suppose the build decision is saved successfully, then the search index cannot
accept its update. The publication worker retains the outstanding obligation
instead of undoing the saved record or acknowledging work that did not finish.
It marks publication complete only after the corresponding index operation
succeeds. A later attempt can repeat work safely if the index change completed
but acknowledging it in the queue did not.

Different failures have different retry treatment. Waiting for a key, a lock or
model staging does not consume the same failure budget as repeatedly failing
work on a particular record. The queue uses delays and attempt tracking rather
than an unconditional tight retry loop. A persistent failure therefore needs
diagnosis; “saved” is not a guarantee that every later publication attempt will
succeed. Use the reported status and
[troubleshooting guidance](../troubleshooting.md) instead of repeatedly saving
slightly different copies to force them into search.

Readers also defend the boundary. Ranked memory must still match an eligible
saved record, including its current text. Retirement, revoked import consent or
a changed body cannot be bypassed by an older index entry that has not yet been
removed. If the memory store cannot be read, search can report memory as
unavailable while still returning usable document evidence. It does not treat
the index copy alone as sufficient proof that a memory remains eligible.

## Correct the claim that is already saved

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/corrections-dark.svg">
  <img src="../../assets/diagrams/corrections-light.svg" alt="An agent corrects a saved memory with a reason. The replacement becomes the memory recall returns, the earlier version is kept and linked in its history with the reason, and the correction can be undone. A correction can also retire a memory without a replacement or merge several into one." width="542">
</picture>

Memory reads return a `memory_revision` token alongside the observed text or
state. Copy it into `correct_memory`, `annotate_memory` or `update_citations`;
each `correct_memory` target carries its own token. Reusing an existing
replacement also needs its token as `replacement_revision`. The writer checks
these observations together before applying any part of the change. Missing
or stale tokens require another read and a new decision. Notes and citations
also carry their own revision tokens, which identify the specific part being
edited. A note is current state on its memory: an edit overwrites it, a
withdrawal deletes it, and no event records either.

A content-based `remember` call is a separate assertion and needs no prior
token. Ordinary reading and delivery leave tokens valid; authored changes,
corrections and undo advance them. Restoring a checkpoint invalidates earlier
tokens even if the text is identical. Adding a memory from another device gives
it a fresh token. An exact match keeps its token on this device.

A failed restore that returns the exact prior installation preserves its
tokens. An identical retry preserves its original receipt and reports changed
state separately. Outside the one-hour replay window, citation-history recovery
requires a current parent token; its old citation token still identifies the
applied delta without repeating it. A bare memory ID reads the retained instance now; optionally
pass `memory_revision` to `inspect` to require a previously observed state.
These tokens protect the reviewed state, not the truth of its claims or the
currency of external evidence.

If the build policy changes, a new unrelated memory would leave both claims
looking current. `correct_memory` expresses the replacement explicitly: `replace`
retires an owned record with a reason and provides its replacement body, and
`retire` retires the record without replacing it. Retirement preserves the
earlier text and correction history for inspection while excluding that record
from current recall. It is distinct from permanent [erasure](../erasure.md).

A replacement is kept out of ordinary search until the correction commits. The
engine rechecks all named participants under the writer lock, then commits the
changed records and correction events together. A failure before that commit
must not expose an unfinished replacement as current. The transaction also
queues the necessary search updates.

With omitted `citations`, the
correction carries the targets' citations that still resolve. It keeps their
original evidence bindings, so changed support still reads `changed` instead
of appearing newly verified. A citation bound to quoted words carries only when
the new body holds those words exactly once. Citations to records the
correction retires, quoted citations whose words are gone, stale citations and
citations beyond the remaining capacity are dropped; the reply lists
`citations_carried`, and `citations_dropped` with each one's reason. An
unreadable citation index produces a retryable failure instead of silently
dropping support.

Supply a citation list to choose the replacement's support explicitly, or `[]`
to carry none. An existing memory reused as the replacement keeps its own
citations and reserves their slots before any carry-over. If its body or a note
already cites a record the correction retires, the correction is refused with
that citation's edge, so it can be removed first. Review support for the new
claim even when the citations were carried successfully.

`merge` handles owned records that really are duplicates or fragments of the
same fact. It records the combined statement and retires the named inputs
together, preserving their history. Similarity hints can help identify
candidates, but they do not decide that a merge is justified. If one passage
states a deployment policy and another explains an exception, keeping the
distinction may be more accurate than combining them into a broader claim.

`revert_correction` cancels an accidental correction. If that operation
created its replacement, undo removes that saved instance completely: it cannot
be inspected or revived by an older backup or transfer. The originals return
to their prior states, and a minimal undo fact remains. An existing replacement
is preserved; one that was deliberately reactivated returns to its earlier
retired state. Undo takes no reason and has no arbitrary expiry time.
The canceled correction's original reason and the citations attached to that
reason are removed from history. Its audit keeps the correction ID, dates and
the states restored, so an old reason cannot expose a deleted replacement.

The engine refuses an undo that would break saved links or citations, delete
later authored work, or rely on an incomplete dependency check. Reading alone
does not block it. The check reads only the memories, histories and indexed
files that name or cite the replacement, which the store's reference index
finds, and runs before any write has to wait; it runs again while the undo
holds the write lock. Later accidental corrections may need to be undone first;
genuine later decisions must remain. Recovery applies these same checks before
publishing restored or transferred memory. An interrupted accepted undo finishes
forward, and ordinary writes cannot proceed until recovery finishes.

When a genuine decision returns from B to A, make a new correction with
its own reason and date. Exact wording reuses A's content-derived ID and dated
context while preserving the earlier decisions. Revert remains the separate
operation for canceling an accident. If a revert was itself mistaken, make a
new correction; there is no undo-of-undo operation.

Reactivating A requires a correction that targets its still-current
replacement. The engine will not silently withdraw B when an unrelated C is
replaced with A. If no current replacement remains, deliberate `remember.readopt`
records a new adoption instead. It preserves A's dated notes and citations,
including support warnings; unchanged evidence can resolve again, but this does
not verify the citing claim. Readoption is available through core/MCP `remember`,
without additional CLI save flags. Correction and adoption reasons are trimmed,
then refused if empty or longer than 256 characters.

Use `annotate_memory` when the core claim still stands but needs an additional
condition, qualification or warning. Notes leave the body,
search ranking and recall returns unchanged. They can be added to owned or imported
memory; a document passage must be corrected at its source. Notes have a bounded
active set, and editing or withdrawing an existing note uses its revision
information so another writer's change is not silently overwritten. Citation
edits likewise use their own revision token and leave the body unchanged.
A note describes the wording it was written against, so superseding or merging
a memory leaves its notes on the retired memory, where inspection still shows
them. The correction reply counts them in `notes_left`; fold what still holds
into the replacement or add it to the replacement as a new note.

## Recall returns

The first page of `inspect` shows three facts for each saved memory:

| Field | What it measures |
|---|---|
| `last_returned_by_recall` | The latest recorded reply that listed this memory at ranks 1 through 20, or null if none did. |
| `times_returned_by_recall` | How many such replies listed it. A reply that listed it twice counts once. |
| `distinct_returns` | How many confident replies listed its exact current wording as a confident result at ranks 1 through 10, at least 24 hours after its previous distinct return. |

A completed first-page reply from recall or command-line search can count even
when its results were unconfirmed. Command-line search returns at most ten.
Cursor pages and exact reads such as `browse` and `inspect` add nothing to
these facts. Recording happens after the reply is written. An interrupted
recording can leave a gap. Earlier versions recorded only confident replies,
and earlier distinct returns retain the spacing rules in effect at the time.
A delivery tells you what Daecore wrote, not whether the app used it.

Each saved memory has its own history on this device. A correction that
creates new wording starts at zero. A correction into an existing memory
keeps that memory's returns. The same rule applies when moving memories
between devices. A recall leaves the memory's wording, revision and
`updated_at` unchanged. Imported agent memory has no recall-return facts.

To list saved memories that recall has never returned, use `browse` with
`query: {"where": {"times_returned_by_recall": {"max": 0}}}`. Add
`"include": ["record_facts"]` inside `query` to see the facts on each row.
With `fetch_stats`, group by `recall_returns_to_client` to count memories per
asking app. A memory returned to two apps appears in both buckets. For
individual replies, include
`delivered_queries` in `inspect` and follow its cursor.

## Review flagged memories

Before relying on a memory with a support flag, check the source or code.
Correct the memory if the evidence shows it wrong. If it holds, repair its
citation or acknowledge missing code references as appropriate. An
inconclusive check leaves the memory unchanged. The same check applies if an
agent chooses to repair another flagged memory it encounters.

On a review pass, work both queues in order. The citation queue puts saved
memories before imported ones, then sorts by worst flag (gone, changed,
unresolved, moved), latest recall return, newest memory and ID. The code
reference queue sorts by latest recall return, most recently missing reference
and ID. At the recall-return step, memories never returned follow those with
a return. See [review queues](../reference/mcp-results.md#review-queues) for
the previews and how to reach the last item.

## Keep agent memory connected to its source

Daecore syncs agent memory from connected sources in the supported hosts' dedicated
memory locations. This is separate from indexing your workspace
documents and from reading host instruction files, skills or conversation
logs. Mirrored records retain their provider and source identity. They are
mirrors of source content and have no recall-return facts.
See the [integration guide](../integrations/README.md) for the supported host
connections.

Import reads are bounded and validate the source files. Unsafe or unreadable
inputs, oversized bodies and invalid text are reported; a file changed during
parsing is not accepted as a stable read. Parsing maps source content into
memory records, which then use the durable publication queue to reach search.

Imported dates describe the section's text, not the first time Daecore imported
its file. At the sync that first sees that text, the section takes the source
file's write time. Later syncs carry that date while the section's bytes stay
unchanged, even when another section changes. Changed section text takes the
newly observed file write time. Recall, browse and date filters use it as
`recorded_at` with `time_basis: "source_written"`. The record's local creation
time remains separate. An import without a source write stamp falls back to its
local recorded time and says so; a date in the prose is not substituted.

Reconciliation distinguishes absence from a failed scan. An unavailable
directory or an unreadable route is not enough evidence to withdraw everything
that used to be there. Positive evidence of removal, or repeated readable
absence with the required separation, can withdraw the corresponding mirrored
records. A partial scan only reconciles the routes it actually covered. The
evidence of absence is saved with each scan, preserving the distinction
between a missing source and an empty result caused by a read failure.

A withdrawn mirror is deleted, as the passages of a deleted file are. Its
notes, its history and the evidence of its absence go with it, and it leaves
search. If the same text returns to the same source file, it is imported again
as a new record without the old notes. A citation that another memory made to
the deleted mirror stays with that memory and is flagged as unresolved, so the
claim can be re-cited or corrected.

Consent is checked again when imported evidence is selected. Revoking it can
exclude the source even while older search entries still exist. To change an
imported claim, edit the originating memory source and let synchronization
reconcile it; owned-memory replacement and merge operations do not take over
that source's content. A local annotation can qualify the imported claim
without rewriting it. Removing a stored mirror is a separate operation with
its own checks, not an automatic consequence of a temporarily unreachable host.

[Documentation index](../README.md) · [How search works](search.md)
