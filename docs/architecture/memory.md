# How memory works

When an agent saves a memory, Daecore stores it first and then adds it to search. So
you can open a new memory by its ID before a search finds it. When a memory is
corrected, the old text leaves search but stays in the history.

This page follows a saved memory through its life: how it is saved, corrected, returned
to agents and reviewed. The last section covers agent memory, the synced copy of the notes
that Claude Code and Codex keep for themselves. The
[MCP reference](../reference/mcp-tools.md) lists the tools and their arguments.

**On this page:** [Save](#save-information-worth-retaining) · [What a save checks](#what-a-save-checks) · [Publication](#commit-the-record-before-publishing-it) · [Corrections](#correct-the-claim-that-is-already-saved) · [Recall returns](#recall-returns) · [Review queues](#review-flagged-memories) · [Agent memory](#keep-agent-memory-connected-to-its-source)

## Save information worth retaining

Agents save with `remember`. It is meant for what a later session needs: facts about
people and places, preferences, events and plans, decisions, and findings that were
checked.

The agent that reads a memory later has none of the conversation, and may first see
only its opening sentence in a list. A good memory:

- opens with the fact or decision itself, in words someone would search for;
- holds one fact or decision, usually in three to five sentences, so it can be corrected
  without retiring unrelated information;
- says who it concerns, why, and when it applies or stops applying;
- keeps what someone reported apart from what was checked;
- names where its author looked, if it says that something doesn't exist;
- gives a restriction its reason and scope, so later agents don't apply it too widely.

For example: **"Keep the last successful site build until a replacement passes its
checks, so a failed build does not remove the working site."** It holds a choice and its
reason. When someone later asks why a failed build left the previous site available, it
answers on its own.

**What belongs elsewhere:**

- **Progress and next steps** of work in hand stay with that work, such as in version
  control or a plan. A defect that is about to be fixed is saved once, when the fix has
  been checked.
- **A value that another source keeps current,** such as a version number in code: name
  the source, because a copy goes out of date unnoticed.
- **Commit hashes:** name work by its date and what changed. A hash tells a later reader
  nothing and doesn't survive rewritten history.
- **Whole transcripts and unfinished proposals:** save the decision that came out of
  them.

## What a save checks

Daecore checks the text and its citations before it saves. If the text is wrong, it
refuses and says why. It never changes the text by itself.

- **Length.** New text, from `remember` or a correction, must fit one search passage of the embedding model: 1,024 tokens
  with the default model. Longer text is refused with its token count. Split it into one
  memory per claim, or keep the long material in a document. If the model's tokenizer is
  missing, the save asks you to finish setup or repair the models.
- **Citations.** A citation of a document, a passage, a source file or agent memory
  must quote the words the claim rests on. See
  [what a citation preserves](documents.md#citations-preserve-what-was-cited). A saved
  memory can be cited whole.
- **A citation that fails its check** doesn't cost the memory. `remember` saves the text
  with the citations that hold. The reply names each one it left out, says why, and gives
  the call that adds it once it is repaired. If no citation can be checked at that moment,
  for example because the index can't be read, nothing is saved and the agent retries. A
  list of citations that Daecore can't read, or a relative path from a Git worktree that
  you haven't added, still refuses the whole save.
- **Who saved it.** The record can name the workspace, the agent app and the model. What
  isn't known stays unknown. The workspace says where a memory came from and doesn't
  limit where it is used.

### Saving the same text again

Daecore recognizes a memory by its exact text. Case, indentation and other spacing
count; line endings and an invisible mark at the start of a file don't.

- **The text is already saved.** The save confirms the existing memory and makes no
  copy, also from another workspace. `origin_workspaces` in recall and inspection can
  then name several workspaces. That doesn't make the claim more likely to be true.
- **The same call is sent again within an hour.** With the same agent app, arguments and
  workspace, it returns the earlier result and writes nothing. All sessions of one app
  share this. If the memory has changed
  since, the reply says so, shows how it stands now, and names the correction that
  changed it. A result that is no longer available stays hidden.
- **The text belongs to a retired memory.** Unless it repeats a call from that hour, the
  save is refused with `memory_retired`,
  which names the memory, its replacement and the correction where it can. Read the
  replacement, then correct it or undo the correction. Changing a few words to get past
  the refusal only leaves two memories that disagree.

If a retired memory has no current replacement, `remember.readopt` can bring back the
exact text on purpose. It needs the `retirement_revision` that you reviewed and a new
reason.

### Similar memories

After a save, the reply lists up to three saved memories that are similar, with a cosine
similarity of at least 0.40. The agent decides whether they repeat or contradict the new
one. Daecore never merges them, and never refuses a memory because a similar one exists.

A listed memory whose citation is flagged shows its `citation_status`, so that nobody
takes it for settled. The lookup takes at most eight seconds. If it fails or
runs out of time, the new memory stays saved and a notice says what happened.

## Commit the record before publishing it

A save happens in two steps: the memory is stored, and then search learns about it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/saving-dark.svg">
  <img src="../../assets/diagrams/saving-light.svg" alt="A save commits the record, its history and its search task together. The reply gives its ID for immediate inspection. The worker updates the index so searches can rank the memory. A failed index update is retried and the save stands. The reply can also list up to 3 indexed memories with cosine similarity of at least 0.40." width="886">
</picture>

**Stored together.** The memory, its history, its citations and the task that adds it to
search are committed at once. Just before that, Daecore reads the current state again,
so a save, correction or erasure that landed first decides the outcome. A save
waits for a busy store as long as its call allows, and then says that you can try again.
If a save fails, the reply says so.

**Added to search.** A background worker takes the task and updates the index. The task
is stored with the memory, so it survives a restart. The reply can arrive before the
worker finishes, so to read a new memory at once, give its ID to `inspect`. After that, `recall`
and `daecore search` can find it.

**During a full refresh,** Daecore can keep adding memories to the index you search while
it builds the new one, if the index works and has the same embedding settings. Before it
switches, it checks the memories in the new index against the saved ones, including
corrections and removals. If it can't account for a change, it keeps the current index.
Saves made during the switch wait for the index that is chosen.

## Follow a publication failure

If the index can't take an update, the memory is still saved. Suppose the build decision
is stored and then the index refuses it. The worker keeps the task, and marks it done
only after the index has changed. If it stops in between, it can safely do the work
again.

Waiting for a key, a lock or a model doesn't count as a failure. Work that keeps failing
on one memory is tried again after longer pauses and a limited number of times, so it can
need your help. Follow the reported status and
[troubleshooting](../troubleshooting.md). Saving the memory again in other words doesn't
fix the cause.

**Search never trusts the index alone.** A memory in the results must match a saved
record with the same text. So an old index entry can't bring back a retired memory, an
earlier wording, or agent memory that you disconnected. If the memory store can't be read,
search returns documents only and says that memory is unavailable.

## Correct the claim that is already saved

When a decision changes, the agent corrects the memory instead of saving a second one.
Otherwise both would look current.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/corrections-dark.svg">
  <img src="../../assets/diagrams/corrections-light.svg" alt="An agent corrects a saved memory with a reason. The replacement becomes the memory recall returns, the earlier version is kept and linked in its history with the reason, and the correction can be undone. A correction can also retire a memory without a replacement or merge several into one." width="542">
</picture>

`correct_memory` has three operations:

| Operation | What it does |
|---|---|
| `replace` | Retires a memory, with a reason, and puts another in its place |
| `retire` | Retires a memory without a replacement |
| `merge` | Retires several memories and puts one combined statement in their place |

A retired memory leaves recall, but its text and history stay readable. That is different
from [erasing](../erasure.md) it. A reason is required, here and for `readopt`, and holds at
most 256 characters.

- **The replacement** is new text or, as `replacement`, a memory that is already saved.
  Agents often save a new decision before they find the one it overturns. Naming the
  saved memory links the two, so the history of the old one leads to the current one.
- **New text that another memory already holds** is refused. The agent must name that
  memory as the replacement.
- **Retiring** makes no such link. If the reason names a current memory, the reply says
  how to make it the replacement.
- **Merging** is for true duplicates and fragments of one fact. Similar isn't the same:
  a policy and an exception to it are usually clearer as two memories.

All parts of a correction are saved together. If it fails, nothing changes, and an
unfinished replacement never shows up in search.

### Revision tokens

A revision token stops an agent from overwriting a change it hasn't seen. Reading a
memory returns its `memory_revision`. The agent sends that token with `correct_memory`,
`annotate_memory` or `update_citations`, and Daecore refuses the change if the memory is
no longer in that state. The agent then reads it again and decides anew.

- In a correction, every target carries its own token, and so does a saved memory named
  as the `replacement`. All are checked before anything changes.
- Notes and citations have their own tokens, for the part being edited.
- `remember` needs no token, because it adds a statement of its own.

Changes, corrections and undo give a memory a new token. Reading and recall don't.

| Situation | Token |
|---|---|
| A backup was restored | Earlier tokens stop working, even if the text is the same |
| A restore failed and put everything back | Tokens stay valid |
| A memory came from another device | It gets a new token, or keeps this device's token if the same memory was already here |
| The same call is sent again | It returns its original receipt, and reports a changed state separately |

After the one-hour window for repeated calls, repeating a citation edit needs the
memory's current token. Daecore still recognizes the edit from its old citation token and
doesn't apply it twice.

An ID alone reads the memory as it is now. Pass `memory_revision` to `inspect` to require
the state you saw before. A token proves that nothing changed, not that the claim is
true.

### Citations carried by a correction

Without `citations`, a correction keeps the citations that still fit. Each keeps the
words it quoted, so one whose source has changed still reads `changed` and doesn't look
newly checked. A citation with quoted words carries over only if the new text holds those
words exactly once.

These are dropped:

- citations of memories that the correction retires;
- quotes whose words are gone from the new text;
- citations whose source is gone, and any beyond the limit.

The reply lists `citations_carried` and `citations_dropped`, with a reason for each. If
the citations can't be read, the correction fails and can be tried again; none are lost
silently.

To choose the support yourself, pass a list, or `[]` for none. A saved memory used as the
replacement keeps its own citations first. If its text or a note cites a memory that the
correction retires, the correction is refused and names that citation, so you can remove
it. Even when citations carried over, check that they support the new claim.

### Undo a correction

`revert_correction` cancels a correction made by accident. It needs no reason and never
expires.

- The original memories return to their earlier state.
- A replacement that the correction created is removed completely. No backup or import
  brings it back.
- A replacement that already existed stays. If the correction had made it current again,
  it goes back to being retired.
- The history keeps that a correction was undone, with its ID, dates and restored states,
  but not its reason or that reason's citations.

Daecore refuses an undo that would break saved links or citations, delete later work, or
rest on an incomplete check. Reading the replacement never blocks it. If later accidental
corrections build on this one, undo those first. Later real decisions stay.

The check looks only at the memories, histories and indexed files that name or cite the
replacement. It runs before any write has to wait, and again while the undo holds the
write lock. An accepted undo that is interrupted is completed later, and other writes
wait for it. Restored and transferred memory goes through the same checks.

### Return to an earlier decision

If you decided A, then B, and now A again, that is a new decision, so make a new
correction from B to A with its own reason and date. The wording of A becomes current
again, and the decisions in between stay in the history.

Undo is only for accidents, and there is no undo of an undo: if an undo was a mistake,
make a new correction.

- The correction must target B, the current replacement. Replacing an unrelated memory C
  with A is refused, because Daecore won't withdraw B silently.
- If no current replacement remains, use `remember.readopt`. It keeps A's notes and
  citations, with their warnings. It is available through MCP and the core API, and not
  in the command line.

### Add a note instead

If a memory is right but needs a condition or a warning, add a note with
`annotate_memory`.

- A note changes neither the text nor its place in search, and it doesn't count as a
  recall return.
- Saved memory and agent memory can have notes. Correct a document in its file.
- The number of active notes on a memory is limited. Editing a note overwrites it and
  withdrawing it deletes it, without a record in the history. Both need the note's own
  token, so nobody overwrites another's change unseen.
- When a memory is replaced or merged, its notes stay with the old wording, where
  `inspect` shows them. The reply counts them in `notes_left`. If one still matters, put
  it into the replacement or add it again.

## Recall returns

Daecore counts how often recall has returned each saved memory, so you can see which ones
it brings back. The first page of `inspect` shows three facts:

| Field | What it measures |
|---|---|
| `last_returned_by_recall` | The latest recorded reply that listed this memory at ranks 1 through 20, or null if none did |
| `times_returned_by_recall` | How many such replies listed it. A reply that listed it twice counts once |
| `distinct_returns` | How many confident replies listed its exact current wording as a confident result at ranks 1 through 10, at least 24 hours after its previous distinct return |

**What counts:** a result at ranks 1 through 20 that was delivered, even an unconfirmed
one. The extra matches of an [optional page](../reference/mcp-results.md#recall-pages)
count only when Daecore sends them, and never as a distinct return, because they are below
the confidence threshold. Command-line search returns at most ten.

**What doesn't:** results after rank 20, and exact reads such as `browse` and `inspect`.

Daecore records a return after it wrote the reply, so an interruption can leave a gap. The
numbers say what Daecore sent, not whether the agent used it.

- Each device counts for itself.
- New wording from a correction starts at zero. An existing memory used as the replacement
  keeps its numbers. Moving memories between devices follows the same rule.
- A recall changes neither the wording, the revision nor `updated_at`.
- Agent memory has no such numbers.

To list saved memories that recall has never returned, use `browse` with
`query: {"where": {"times_returned_by_recall": {"max": 0}}}`. Add
`"include": ["record_facts"]` inside `query` to see the numbers on each row.

To count memories per asking app, group `fetch_stats` by `recall_returns_to_client`. A
memory returned to two apps appears in both groups. To see single replies, include
`delivered_queries` in `inspect` and follow its cursor.

## Review flagged memories

Daecore flags a memory when something it rests on has changed. It can't tell whether the
memory is still right, so an agent or you must check. There are two kinds of flag:

- **A citation** whose source changed, moved, is gone or can't be found.
- **A file named in the text** that has disappeared from the workspace.

Read the source or the code, then:

| What you find | What to do |
|---|---|
| The memory is wrong | Correct it |
| The memory is right | Repair the citation, or acknowledge the missing file |
| You can't tell | Leave it as it is |

To review everything, work through both lists in their order:

- **Citations:** saved memory before agent memory, then the worst flag (gone, changed,
  unresolved, moved), the latest recall return, the newest memory and the ID.
- **Code references:** the latest recall return, then the most recently missing reference
  and the ID.

In both, memories that recall has never returned come after those it has. See
[review queues](../reference/mcp-results.md#review-queues) for how to read them to the
end.

## Keep agent memory connected to its source

Claude Code and Codex keep notes for themselves in files. Once you connect them, Daecore
syncs these files as agent memory, so that every connected agent can find what they say.
The files stay in charge, and agent memory follows them.
[Working with agent memory](../agent-memory.md) shows how to connect them.

Sync reads only the apps' memory folders. Your project documents are indexed separately,
and instruction files, skills and conversation logs aren't read here.

- **To change agent memory,** edit the original file and let sync pick it up. You can add
  a note to it in Daecore, but correcting a saved memory doesn't change the file.
- **When you disconnect a source,** its text leaves search at once, even while old index
  entries exist.
- **A file that can't be read safely,** is too large, holds invalid text or changes while
  it is read is reported and not taken over.

<a name="dates-of-synced-memory"></a>

### Dates of agent memory

The date belongs to a section's text, not to the first sync of its file:

- A new section takes the file's write time. It keeps that date until its own text
  changes, even when another section changes.
- A changed section takes the new write time.
- Recall, browse and date filters use this date as `recorded_at`, with
  `time_basis: "source_written"`. When Daecore made its copy is recorded separately.
- Without a write time, the section has the time when Daecore first recorded it, and the
  reply says so. A date written in the text is never used.

### When a file disappears

A folder that can't be reached isn't a deleted folder. Daecore removes a text from agent
memory only after clear evidence that it was deleted from its source, or after the folder was
readable several times, far enough apart, without it. A partial scan decides only about
the part it read.

The notes on that text, and its history, go too. If the same text returns to the same
file, it syncs as new, without the old notes. A saved memory that cited it keeps the
citation, flagged as unresolved, so that an agent can cite something else or correct the
claim.

An agent app that can't be reached for a while never causes this. To remove agent memory
from Daecore yourself, disconnect its source.

## Related pages

- [How search works](search.md): how a question finds a memory.
- [Documents and indexing](documents.md#citations-preserve-what-was-cited): how Daecore
  checks what a memory cites.
- [Tool replies](../reference/mcp-results.md): how agents read and edit memories.
- [Working with agent memory](../agent-memory.md): connecting it, and what Daecore reads.
- [Erasing memory](../erasure.md): removing a memory for good.
