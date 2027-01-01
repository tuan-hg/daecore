# How search works

Your agent asks Daecore a question in ordinary words, and `recall` returns the
passages most likely to answer it, from your documents and saved memories together.
Each passage names its source. Daecore doesn't write an answer: your agent reads the
passages and decides what they mean.

Every question goes through four steps:

1. **Scope:** which documents and memories the question can see.
2. **Candidates:** two searches, by meaning and by words, find up to 50 passages.
3. **Reranking:** a model reads each candidate together with the question and puts
   the best ones first.
4. **Selection:** Daecore decides how many of them to return.

This page follows those steps, then explains what a short, empty or weaker reply
tells you. For an exact phrase, a date range or a count, use an
[exact read](#use-exact-reads-for-exact-questions) instead. The reference of
[`recall`](../reference/mcp-tools.md#recall) lists its arguments.

**On this page:** [Scope](#start-with-an-evidence-question) · [Filters](#narrow-a-search) · [Candidates](#build-one-candidate-ranking) · [Reranking](#rerank-when-the-selected-profile-supports-it) · [Selection](#choose-how-much-to-return) · [Reading results](#read-the-result-as-evidence) · [Failures](#follow-a-failure-through-the-same-flow) · [Exact reads](#use-exact-reads-for-exact-questions)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/search-dark.svg">
  <img src="../../assets/diagrams/search-light.svg" alt="A question covers the project documents of its workspace and all memory, is searched by meaning and by words, fused into one order of up to 50 candidates. The reranker scores the full list or a shorter prefix when time allows. With calibrated scores, results at 75% or higher are kept, up to 20, with a minimum of 3 when available. Within that limit, recall can include up to 2 close matches and offer up to 3 more on request. Without usable scores, up to 10 return unconfirmed." width="914">
</picture>

## Start with an evidence question

Take this question: **"Why does a failed build leave the previous site available?"**
A document in your project might describe how the site is deployed, while a saved
memory explains why it was built that way. One `recall` searches both, so you don't
need to know which one holds the answer. The reply says which passages are documents
and which are memories.

**Documents come from one workspace by default.** Daecore takes the folder the agent
works in and picks the workspace that contains it, or the innermost one when a workspace
lies inside another. A request can name other workspaces, or search all enabled ones.

**Memories come from everywhere.** A memory records the workspace it was saved in, but
every project can find it.

### When no workspace matches

If Daecore can't tell which workspace a request belongs to, it leaves documents out
and still searches memory. The reply says so and names the workspaces the request
could choose. So when a passage is missing, check the reply's workspace and notices
before you change the question.

- If you haven't added any workspace, memory is all there is to search, and the reply
  has nothing to report.
- A workspace name that is unknown or ambiguous is refused.

[Adding project documents](../project-documents.md) covers how to add a workspace and
choose its files.

### Git worktrees

A linked Git worktree that you haven't added can use the index of its main checkout.
Daecore first checks three things: the worktree points to that checkout, the checkout
points back to the same worktree, and the root of the checkout is a workspace that is
enabled and available. A clone with the same remote, or a copied `.git` file, doesn't
pass.

- A verified worktree inside another project still uses its own main checkout, unless
  the workspace around it is disabled or unavailable.
- A worktree that you add as a workspace gets its own index entries.
- Using the main checkout's index changes nothing about which files are discovered,
  watched or indexed.

## Narrow a search

Agents can limit a search by date, kind and workspace. You don't need to know the
arguments: ask "What did we decide about backups last week?", and your agent can set the
dates.

| Narrow by | `recall` | `browse` | `daecore search` |
|---|---|---|---|
| Date | `recorded_from`, `recorded_to` | The same, or `recorded_within` for a span such as the past week | No |
| Kind: saved memory, agent memory or documents | `id_prefix` | `id_prefix` | `--type` |
| Workspace, for documents only | `workspaces` | `workspaces` | `-w`, `--all` |
| Exact words | No | `contains` | No |
| Who saved a memory | No | `created_by` | No |
| File path or format | No | `source_path`, `format` | No |
| Current or retired | No | `state` | No |
| How often recall returned it | No | `times_returned_by_recall` | No |

`recall` ranks what is left by relevance. `browse` lists every match, and its
[reference](../reference/mcp-tools.md#browse) has more filters.

- **Dates** mean when something was recorded, not a date in its text. See
  [what a date means](#what-a-date-means).
- **The number of results** isn't an argument. Daecore decides it, or you
  [set a fixed number](#set-a-fixed-number).

## Build one candidate ranking

Two searches look for candidates at the same time, and Daecore merges their results
into one list.

- **By meaning:** finds passages that say the same thing in other words, such as one
  about "keeping the last successful release".
- **By words:** finds passages that use the same terms, such as the name of a build
  step.

Documents and memories share the list. Neither has places reserved for it.

**Only eligible evidence can enter.** Before the list is cut to size, Daecore checks each
memory against the saved record. It leaves out a retired memory, agent memory whose
source is no longer connected, a damaged memory that is held out of search, and any
whose text no longer matches its record. That way an ineligible memory never takes
the place of an eligible passage.

### What to put in a question

Ask one question of at most about 80 words, with the names, dates and conditions that
matter. The two models that read it take at most 128 tokens each and count them differently.
Search refuses a longer question before it starts, and reports the measured length and
the limit.

Two questions joined by `?` are also searched one by one, beside the original. A shared
question stays whole, and so does a phrase joined by "and": "When and why did the build policy change?" is never searched as
a bare "When".

### How each lane finds its candidates

A *lane* is one of the two searches. Both read only eligible texts: in scope,
past the memory checks above, and each exact text once. These checks come before any limit, so a filter never runs
over a list that was already cut short.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/candidates-dark.svg">
  <img src="../../assets/diagrams/candidates-light.svg" alt="Inside the candidate stage. The question is searched in up to 3 forms, and both lanes read only the eligible texts: in scope, current, one per exact text. The meaning lane compares a 768-bit sign code of every eligible text with the query, keeps the 3,200 to 16,384 closest, rescores those with their stored vectors and passes on its best 50 for each form. The word lane takes the first 32 distinct words of each form, reads the keyword index, which is stored encrypted, scores every eligible match with exact BM25 and passes on its best 50 for each form. Fusion merges the lists by rank into one order of up to 50 candidates." width="914">
</picture>

The question is searched in up to three forms: itself and at most two subquestions.
Each lane passes on its best 50 texts for each form.

**The meaning lane scans every eligible text, then rescores a shortlist.**

1. Each indexed text has a sign code: one bit for each of its embedding's 768
   dimensions, set when that value is positive. A code takes 96 bytes.
2. The scan counts the bits that differ between the query's code and the code of every
   eligible text, which is the Hamming distance. A
   [compiled kernel](https://github.com/tuan-hg/daecore/blob/main/core/src/hamming.rs)
   does this for all query forms in one pass and skips no eligible text.
3. The closest texts form a shortlist: 3,200 while fewer than 250,000 texts are
   eligible, 6,400 below 2.5 million, 12,800 below 25 million and 16,384 beyond.
4. The shortlist is scored again by cosine similarity against each text's stored
   vector, which keeps one signed byte per dimension and a scale.

This lane is approximate, because a one-bit code is coarser than the vector it stands
for. A text whose code falls outside the shortlist is never scored again, and
reranking can't bring it back. The codes stay in a memory cache that shrinks when the
device is short of memory. That slows a search but never changes the result.

**The word lane scores every match exactly.**

1. Each form contributes its first 32 distinct words. Chinese and Japanese put no
   spaces between words, so a run of their characters counts as its overlapping pairs,
   here and in the index: `数据库` becomes `数据` and `据库`. A question can then match
   a word inside a longer run.
2. The keyword index is a [Tantivy](https://github.com/quickwit-oss/tantivy) index. Its
   files are pages inside Daecore's encrypted storage, and its file list commits with
   the passages it indexes, so no plaintext search file exists on disk.
3. Every eligible text that holds a query word is scored with BM25, which rewards rare
   words and discounts long texts. The
   [scorer](https://github.com/tuan-hg/daecore/blob/main/core/src/scoring.rs) skips a
   text only when its best possible score can't reach the current cutoff, so each score
   and rank equals that of a full pass.

This lane searches all eligible texts on its own. The meaning lane's shortlist never
restricts it. The index also records the rule that split its words. When an update
changes that rule, Daecore splits the stored text again in a copy of the index, so a
workspace whose folder is missing keeps its passages.

### How the two lists become one

Daecore combines the lists by position, a method called reciprocal rank fusion. It
never compares a word score with a meaning score. A text that is high in both lists
gains support from each. The result is called the *fusion order*.

Fusion keeps at most 50 texts, because the next step is the expensive one. It chooses
them in two steps:

1. The first 25 texts of the shared order take the first 25 places.
2. The other 25 places go to the remaining texts the lanes passed on, compared again
   with their places further down each lane's list: to the 1,000th by words and the
   200th by meaning. This comparison gives more weight to agreement between the lanes
   than to a high place in one.

The second step helps a passage that both lanes found but one placed just past its
best 50. For example, a text that is 45th by words and 60th by meaning gets nothing for
its 60th place in the first step. In the second step both places count. A text that
neither lane passed on is never added.

The same text can occur in several places, and it is ranked once. If one of those
places is a memory that is no longer eligible, the text can still appear through a
document that holds the same words. The retired memory itself doesn't come back.

## Rerank when the selected profile supports it

A reranker reads each candidate together with the question and scores how well they
fit. It scores documents and memories in one pass, so both compete for the same places.
It changes only their order.

If the reranker can't score the candidates, the reply keeps the fusion order and
says why. You can also turn reranking off with the environment variable
[`DAECORE_RERANK_MODE`](../reference/environment.md#troubleshooting). The reply
distinguishes that choice from a failure.

### When the device is slow

Reranking shares the request's time limit, at most 30 seconds for an agent app's call.
Before each batch, the reranker estimates from this device's own speed whether the rest
will finish in time, and stops before a batch that would not.

| What fits in the time | What you get |
|---|---|
| All 50 candidates | The full ranking |
| Only the top 25 | A ranking of those 25. The reply says how many were read, and candidates 26 to 50 are never shown |
| Not even 25 | The fusion order, unconfirmed. The reply says that the device was too slow |

A slow device isn't a fault, so this doesn't count against the reranker's health.

### When a model is loading or fails

- **Still loading.** The service can refuse the request and say when to try again,
  while the model keeps loading.
- **The query embedder fails on the GPU.** If the index approves a CPU copy of the same
  model for queries, that copy loads in the background and takes over the search by
  meaning, and `health` names the CPU route. Until it is ready, or without an approved
  copy, only the word lane runs, with a notice. The GPU takes over again once it works.
- **The reranker fails on the GPU and can't recover.** The CPU copy of the same model
  scores the same candidates, once it has loaded and if the request has time left.
  Otherwise the reply keeps the fusion order and reports the failure.

Results in fusion order, or from the word lane alone, may be weaker than a full
ranking.

### CPU, CUDA and Vulkan

The profile that setup chose decides which model runs where. A GPU profile doesn't put
every task on the GPU: indexing, reading the question and reranking can be placed
differently.

- **CPU:** the CPU reranks too, with a relevance estimate measured on its own scores.
  It is much slower, as [limitations](../limitations.md) describes.
- **CUDA:** both models run a version of their graph that combines operations to go
  faster, or the original graph when that version can't load. `health` names the one
  the reranker used.
- **Vulkan:** the reranker always runs a corrected version, because the GPU runtime
  misreads which words the original graph should ignore at some passage lengths. If
  that version's file is missing or damaged, the reply keeps the fusion order and
  reports the failure.

**How the embedding model saves GPU memory and time.** On a GPU, its largest table,
which holds the first vector of every token, stays in the model file. The model reads
only the rows a text needs, and the vectors are the same as with the whole table in GPU
memory.

With CUDA, its faster version does most of the work in half precision, so numbers take
half the space and the card computes them faster. The vectors differ slightly from the
original graph's, and one index can hold both kinds. Each time the model loads, the
card first computes a short text whose vector Daecore knows. The original graph runs
instead on a card that gets a wrong result, on one that is slow in half precision
(GTX 10 or older), and when the faster version's file is missing or damaged.

## Choose how much to return

The [selector](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/prefix_selection.py)
decides how many of the ranked passages to return. A clear question can bring three,
and a broad one up to 20. It never changes their order, runs no extra model and learns
nothing from your use.

It turns each reranker score into an estimated probability that the passage is useful
evidence. Then it takes results from the top until one falls below 75%, within a
ceiling of 20. These results have at least 75% estimated relevance. The selector fills
a short selection to 3 if that many candidates exist. It can then include close
matches, returning at most 20 ranked items.

| Situation | Starting results |
|---|---|
| Scores and calibration are usable | The leading results at 75% or higher, up to 20 |
| Fewer than three clear 75% | The first three, with the weaker ones marked below the threshold |
| Fewer than three candidates exist | Those candidates; an empty list stays empty |
| No usable calibrated scores | Up to ten results in the existing order, marked unconfirmed |
| The same, and the query embedder did not run | Up to three, marked unconfirmed |

*Calibration* is the measured link between a score and that probability. Each one
belongs to one exact model, runtime and search pipeline, so no other can borrow it.
Scores are unusable when their calibration is missing or doesn't match, when ranking
was degraded, or when reranking is off.

The minimum of three keeps a reply from shrinking to one result when the top score
improves, and the ceiling of 20 limits context size.

### What 75% means

The 75% figure is a selection threshold, not a measure of accuracy. It estimates how
relevant a passage is to the question, under the labeling rules used to measure it. It
says nothing about whether the passage is true or new, or whether the reply is
complete.

Several passages can repeat one fact. And when nothing useful exists, a question can
still receive the best of what there is.

### Close matches

In automatic mode, Daecore can include results just below the threshold when their
scores stay close together.

- The first reply includes up to 2 close matches. Each carries
  `below_relevance_threshold: true` in MCP.
- If more close matches remain, `recall` can offer up to 3 more on request. To get
  them, pass [`expansion.cursor`](../reference/mcp-results.md#recall-pages) as `cursor`
  with the original search arguments.

**The five-point rule** decides what is close. Each additional result must score at
least 50% and drop by at most 5 percentage points from the result just above it.
Daecore stops at the first result that fails either check.

In this example, the first reply shows six results:

| Rank | Estimated usefulness | Delivery | Reason |
|:---:|:---:|:---:|:---:|
| 1 | 96% | First reply | Meets the 75% threshold |
| 2 | 89% | First reply | Meets the threshold |
| 3 | 82% | First reply | Meets the threshold |
| 4 | 76% | First reply | Meets the threshold |
| 5 | 74% | First reply | First close match |
| 6 | 72% | First reply | Second close match |
| 7 | 71% | Optional page | First additional match |
| 8 | 68% | Optional page | Second additional match |
| 9 | 65% | Optional page | Third additional match |
| 10 | 41% | Excluded | Optional page full |

The rule starts at rank 5, where the score falls only two points, from 76% to 74%.
Rank 10 would fail even with room on the optional page: its score falls 24 points and
is below 50%.

The starting results, automatic additions and optional matches together stay within
the first 20 ranks. Fixed counts and unconfirmed rankings add no close matches. CLI search
caps the selected list at 10. It offers no extra page.

### Unconfirmed results

Reranking scores at most 50 candidates, or 25 on a device too slow for all 50 within
the time limit. Without usable scores, the reply marks its selection unconfirmed.

Unconfirmed selection returns up to 10 eligible candidates, retaining a valid
reranker's order when one exists and using fusion order otherwise. When the query
embedder did not run, so keyword matching alone found them, it returns up to 3.
Unconfirmed replies can add a [recall return](memory.md#recall-returns).

### Fitting the reply

The chosen passages then have to fit the reply's size limit. For MCP, the first ten
arrive whole when there is room, and each later one as an excerpt of about 500 bytes.

If that is still too much, Daecore shortens lower ranks first. It protects the leading
ranks up to a cap for each item, and every chosen passage keeps at least a short
excerpt. Nothing is swapped, reordered or summarized. If even the frame of the reply
can't fit, Daecore reports an error.

A cut falls between whole words where it can, and a long unbroken run such as a URL is
shown in part. `shortened` and `original_chars` mark what is missing, and `inspect`
reads the stored passage in full.

`recall` has no argument for the number of results. When more than 20 results qualify,
a `cursor` at the top level of the reply continues past them in the same ranking. See
[recall pages](../reference/mcp-results.md#recall-pages) for an example.

### Set a fixed number

By default, the rules above decide the count. To decide it yourself, set `results` in
the `[search]` table of the
[settings file](../configuring.md#installation-wide-tables) to a whole number from 3
to 20.

- Every reply shows that many of the leading results, in the same order. It shows fewer
  only when fewer were found.
- Results below 75% fill the remaining places and keep their mark. An unconfirmed
  ranking shows the full number too, still marked unconfirmed.
- The number is a cutoff, so the reply has no cursor or expansion. It still counts the
  results past the number that met the threshold.
- `daecore search` shows at most 10, even when the number is higher.

A fixed number makes the size of each reply predictable. In exchange, a narrow question
can bring weak results, and a broad one can leave out relevant ones.

## Read the result as evidence

Each result says what kind of evidence it is, through the start of its ID:

| ID starts with | It is |
|---|---|
| `mem_` | A saved memory |
| `imp_` | Agent memory: a section of the notes that Claude Code or Codex keeps for itself |
| `corp_` | A passage of a document |

`id_prefix` limits a search to some of these kinds, before anything is ranked.

A document passage names its source, section and workspace. A memory can add when it was
recorded, what it corrected, its notes and the state of its citations. These details
often explain why two statements disagree. For example, a replacement memory points back
to the decision it corrected, while a document passage shows the procedure that still
needs checking.

**The same text appears once.** When several files hold identical text, `also_in`
counts the other files and names up to three. Later pages check which files hold the text
now. One different character is enough to keep two results separate.

**A result is a copy, not the live file.** Even `inspect` reads the stored passage. If
the deployment procedure may have changed since it was indexed, check the file with your
agent app's own tools. Correct a wrong statement in a document at its source, and a wrong
memory with the memory tools.

**A new memory may take a moment.** Search finds it once Daecore has added it to the
index. To read it at once, use `inspect` with the ID that `remember` returned.
[How memory works](memory.md) explains how saving and indexing work.

## Follow a failure through the same flow

A failure in one step usually leaves a weaker reply, and the reply says so.

Suppose the reranker fails on the deployment question. The candidates stay in
fusion order. The selector returns up to ten of them, marked unconfirmed, and the reply
gives the reason.

It also suggests an exact listing in `next`, which keeps the dates, kinds and
workspaces of the question. Because an exact listing can't search by meaning, it looks
for up to four of the question's words: identifiers and distinctive spellings first,
then a name of several words such as Park Slope, then the longest topic words. If the
question holds a file path, the listing shows the memories that name that file instead.

| What fails | What happens |
|---|---|
| The reranker | Results in fusion order, marked unconfirmed |
| The memory store | Documents only. The reply says that memory could not be searched |
| The index | An error, and no results |
| The index and memory keep changing during the read, or too many searches run at once | An error that you can retry |

The last case exists because search reads index and memory at one matching moment. It
tries again when they change, and never mixes two states in one reply.

An error is not the same as a search that found nothing. And an empty or partial reply
doesn't prove that no evidence exists, so read its notices.

## Use exact reads for exact questions

Three tools read exactly what matches and rank nothing by relevance:

| Tool | Use it to |
|---|---|
| `browse` | List every record with certain words, dates or properties |
| `fetch_stats` | Count and group the same records |
| `inspect` | Read one record in full, by its ID |

### List with browse

`browse` is a full-text search over saved memories, their notes and document passages. Put
the words in the query's `where.contains`, and choose `all`, `any` or `phrase` in
`where.match`. Without `contains`, or with a blank one, there is no word filter.

- **Ordinary words** ignore case and accents. They match whole, so `job` does not find `jobs`.
- **Terms with `_`, `.`, `/` or `-`** match as a whole identifier. That finds one
  configuration key or path instead of every passage about the topic. Capitals inside a
  word don't make it an identifier.
- **A run of Chinese or Japanese characters** is one word here, unlike in recall, so
  `数据库` does not match `数据库连接`.

The newest records come first (`order: "newest_first"`). To follow how a topic changed, use
`order: "oldest_first"` and `where.state: "all"`: retired revisions show `retired_at`
and, when present, `replaced_by`. The
[browse reference](../reference/mcp-tools.md#browse) lists every option.

**Pages.** A page can be short or empty while more remains, because each read does a
limited amount of checking and some records may be unreadable. To get everything, follow
the returned cursor with the same options. If a cursor is refused, start the listing
again.

**Nothing found.** Unlike recall, a complete listing can show that words are missing. Its
reply then says that none of the records it searched contains them, and what to try next.
The thing itself can still have another name. If nothing turns up, the reply asks the agent
to say so instead of answering with something similar.

### What a date means

Each record has a `recorded_at` date, and `time_basis` says where it comes from:

| Record | Date |
|---|---|
| Saved memory | When it was saved |
| Agent memory | When its section was written (`source_written`) |
| Document passage | The document's own date |
| A passage without one | `first_indexed`. It sorts last in both directions and falls outside date filters |

A date known only to the day has `time_precision: "day"` and sorts at local midnight.

`recorded_from` and `recorded_to` count whole local days, both ends included, in recall,
browse and statistics. For `browse` and `fetch_stats`, put them inside `where`. A date
that a memory mentions in its text doesn't count. A correction counts by the day it was
saved, so an end date also leaves out corrections and write-ups saved later. Recall then
says so in a `later_records_excluded` notice.

### Count with fetch_stats

`fetch_stats` counts all matching records, not a sample. `include: ["totals"]` adds the
exact size to a `browse` listing. Both report `complete: false` when a count could not
finish.

### Read one record with inspect

`inspect` returns the full text for an ID, and more details on request. A `doc_` file or
heading is read from its indexed text, in pages. See
[inspection and continuation](../reference/mcp-tools.md#inspect).

If an ID no longer works, `inspect` never offers similar content instead. It says what
is known, with the same code in every tool:

- `invalid_id`: text that is not an ID a read tool returns.
- `not_found`: nothing the reader can see has this ID, for example an erased memory, a
  passage that a reindex replaced, or a mistyped ID.
- `stale_id`: the ID still matched, but its passage was gone by the time it was read.
- `inspection_unavailable`: the passage can't be read for the moment, such as during a
  database error. Try again.

### Look at the past

Daecore keeps the history of its memories, and doesn't rebuild old files. `inspect`
shows what a memory replaced and why, with the earlier wording on request, and `browse`
lists the versions of a topic. For a question such as why the deployment policy changed,
read that history beside the sources it names. A missing history doesn't prove that
there never was a policy.

Exact reads don't change the numbers behind [recall returns](memory.md#recall-returns).

## Related pages

- [How memory works](memory.md): how memories are saved, corrected and reviewed.
- [Documents and indexing](documents.md): how files become passages.
- [Tool replies](../reference/mcp-results.md): how agents read each part of a reply.
- [Limitations](../limitations.md#search-and-models): what a search can miss.
- [Results look wrong or incomplete](../troubleshooting.md#results-look-wrong-or-incomplete):
  what to check first.
