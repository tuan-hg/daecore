# How search works

Daecore's relevance search brings indexed documents and saved memories into one
ranking. It returns passages with their sources, rather than composing an answer
from them. You can then inspect a passage, check the live source, or follow its
links. This page follows that route and explains what a short, empty or degraded
reply actually tells you. See the [MCP reference](../reference/mcp-tools.md#recall)
for the current arguments and response fields.

For exact words, metadata selection or chronology, start with `browse`; for
counts and groups, use `fetch_stats`. Relevance search answers a different need:
which evidence is most likely to help with a question whose wording may differ
from the source.

**On this page:** [Scope](#start-with-an-evidence-question) · [Candidates](#build-one-candidate-ranking) · [Reranking](#rerank-when-the-selected-profile-supports-it) · [Selection](#choose-how-much-to-return) · [Reading results](#read-the-result-as-evidence) · [Failures](#follow-a-failure-through-the-same-flow) · [Exact reads](#use-exact-reads-for-exact-questions)

The route a relevance search takes, which the sections below follow:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/search-dark.svg">
  <img src="../../assets/diagrams/search-light.svg" alt="A question is scoped to the workspace documents and all memory, searched by meaning and by words, fused into one order of up to 45 candidates. The reranker scores the full list or a shorter prefix when time allows. With calibrated scores, results at 75% or higher are kept, up to 20, with a minimum of 3 when available. Within that limit, recall can include up to 2 close matches and offer up to 3 more on request. Without usable scores, up to 10 return unconfirmed." width="914">
</picture>

## Start with an evidence question

Consider a hypothetical question: **“Why does a failed build leave the previous
site available?”** A workspace document might describe the deployment sequence,
while a saved memory explains the decision behind it. Calling `recall` with that
question can search both kinds of evidence together. You do not need to know
which contains the answer first. The result still distinguishes a document
passage from an owned or imported memory, so you can judge each in context.

The request first establishes which documents are in scope. By default, the
working directory attached to that request selects the deepest matching
registered workspace unless a linked Git worktree sits deeper. Each caller
can also select other registered workspaces or all enabled workspaces.
A memory's workspace records where it came from.
The memory stays searchable from other projects.

An unregistered Git worktree can use its main checkout's index. Daecore checks
that the worktree points to an enabled, available checkout registered at its
root and that the checkout points back to the same worktree. A clone with
the same remote or a copied `.git` file cannot establish that link. This
choice leaves discovery, file watching and indexing unchanged. Inside another
project, a verified worktree still uses its own main checkout. A disabled or
unavailable containing workspace blocks this automatic selection. A separately
registered worktree has its own index entries.

If the request cannot resolve a usable workspace, Daecore does not quietly search
every document. It excludes the document lane and reports the unresolved scope,
naming the enabled workspaces the request could select; eligible global memory
can still be searched. With no workspace registered, memory alone is the setup,
so there is no scope to report. An explicit unknown or ambiguous
workspace name is an invalid selection. For the example question, a missing
deployment passage may therefore reflect scope rather than relevance. Check the
reply's workspace and notices before broadening a query. Workspace registration
and source selection are covered in [settings](../configuring.md).

## Build one candidate ranking

Search reads a stable view of the published index. For memory results, it also
checks the saved records that those index entries represent. A retired record,
an imported record without current consent, a record temporarily held out of
search, or an index entry whose text no longer matches its record cannot qualify
as current memory evidence. These checks happen before the final candidate
limit. They are not a cleanup pass that merely removes bad results after those
results have displaced eligible ones.

The first search stage combines meaning and words. A query embedding supports
semantic matching against indexed text, while lexical search finds matching
terms. Conservative query splitting can add subquestions at clear question
boundaries, such as two questions joined by `?`. It keeps the original question,
does not split every phrase joined by “and,” and keeps a shared question whole:
“When and why did the build policy change?” is searched as one question, never
with an extra search for a bare “When.” For the deployment example, semantic
matching can find wording about retaining a successful release, while lexical
matching can help with the specific words used in a build procedure.

Each model reads a bounded query: the query embedding takes 128 tokens including
its task prefix, and a configured reranker has its own 128-token query window.
Their tokenizers can count the same text differently. Aim for one question of
at most about 80 words; search refuses an overlong question before searching,
reporting the measured length and the limit. Shorten it while keeping the names,
dates and conditions that matter, or split independent questions.

### How each lane finds its candidates

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/candidates-dark.svg">
  <img src="../../assets/diagrams/candidates-light.svg" alt="Inside the candidate stage. The question is searched in up to 3 forms, and both lanes read only the eligible texts: in scope, current, one per exact text. The meaning lane compares a 768-bit sign code of every eligible text with the query, keeps the 3,200 to 16,384 closest, rescores those with their stored vectors and passes on its best 50 for each form. The word lane takes the first 32 distinct words of each form, reads the keyword index, which is stored encrypted, scores every eligible match with exact BM25 and passes on its best 50 for each form. Fusion merges the lists by rank into one order of up to 45 candidates." width="914">
</picture>

Both lanes read only eligible texts. Workspace scope, memory eligibility and the
merging of identical text apply to each text before either lane limits anything.
A filter therefore never runs over a list that was already cut short, where every
eligible match could have been lost to texts outside the scope.

The question is searched in up to three forms: itself and at most two
subquestions. Each lane passes on its best 50 texts for each form.

**The meaning lane scans every eligible text, then rescores a shortlist.**

1. Each indexed text has a sign code: one bit for each of its embedding's 768
   dimensions, set when that value is positive. A code takes 96 bytes.
2. The scan counts the bits that differ between the query's code and the code of
   every eligible text. That count is the Hamming distance. A
   [compiled kernel](https://github.com/tuan-hg/daecore/blob/main/core/src/hamming.rs)
   computes it for all query forms in one pass, and no eligible text is sampled
   or skipped.
3. The closest texts form a shortlist: 3,200 while fewer than 250,000 texts are
   eligible, 6,400 below 2.5 million, 12,800 below 25 million and 16,384 beyond.
4. The shortlist is rescored by cosine similarity against each text's stored
   vector, which keeps one signed byte per dimension and a scale.

This lane is approximate. A one-bit code is coarser than the vector it stands
for, so a text whose code falls outside the shortlist is never rescored, and
later reranking cannot recover a passage that never reaches its candidate pool.
The codes are kept in a memory cache that shrinks when the host is short of
memory. That slows a search; it never changes the result.

**The word lane scores every match exactly.**

1. Each form contributes its first 32 distinct words. Chinese and Japanese put
   no spaces between words, so a run of their characters counts as its
   overlapping pairs, here and in the index: `数据库` becomes `数据` and `据库`.
   A question can then match a word inside a longer run.
2. The keyword index is a [Tantivy](https://github.com/quickwit-oss/tantivy)
   index. Its files are stored as pages inside Daecore's encrypted storage and
   its file list commits with the passages it indexes, so no plaintext search
   file exists on disk. The index records the rule that split its words. After an
   update changes that rule, Daecore splits the text stored in a copy of the
   index again, so a workspace whose folder is missing keeps its passages.
3. Every eligible text that holds a query word is scored with BM25, which
   rewards rare words and discounts long texts. The
   [scorer](https://github.com/tuan-hg/daecore/blob/main/core/src/scoring.rs)
   skips a text only when its best possible score cannot reach the current
   cutoff, so each score and rank equals that of a full pass.

The word lane searches all eligible texts on its own; the meaning lane's
shortlist never restricts it.

Each of these searches contributes an ordered list. Reciprocal rank fusion
combines their positions into a shared order, without treating a lexical score
as though it were a semantic score. Text that appears in more than one useful
ranking can gain support from each.

Fusion keeps at most 45 texts, which bounds the pool before the more expensive
reranking stage. It chooses them in two steps:

1. The first 25 texts of the shared order take the first 25 places.
2. The other 20 places go to the remaining texts the lanes passed on, compared
   again with their places further down each lane's list: to the 1,000th by words
   and the 200th by meaning. This comparison gives more weight to agreement
   between the lanes than to a high place in one.

The second step helps keep a passage that both lanes found but one placed just
past its best 50. A text that is 45th by words and 60th by meaning gets nothing
for its 60th place in the first step. In the second step both places count. A
text that neither lane passed on is never added.

Documents and memory share that pool; each does not receive a reserved quota
that must be filled regardless of the question.

The index separates a piece of text from the places where it occurs. This lets
search rank shared text while retaining its source references. Memory eligibility
still applies to the memory occurrence. If that occurrence is ineligible but
the same ranked text also has a valid document occurrence, the document can
remain evidence. That substitution preserves the ranked text; it does not admit
an unrelated passage or treat the retired memory as current.

## Rerank when the selected profile supports it

When enabled and available, a reranker scores the candidate passages against the
question together. This is a single pass over the combined document and memory
pool, so the two kinds of evidence compete in the same final ordering. The
reranker changes the order of the passages. If it cannot score them, search
returns candidates in fusion order and reports why.

Reranking shares the request's time limit, at most 30 seconds for an agent
app's call. Before each batch the reranker estimates how long the remaining
candidates will take at the speed this device has shown, and stops before a batch
that would run past the limit. When all 45 candidates cannot finish in time, it
reranks only the top 25 of the first-pass order, keeping any scores it already
has, and the reply says how many it read: the selection below then chooses only
among those 25, so candidates 26 to 45 are never shown. When even 25 cannot
finish, results keep the fusion order, unconfirmed, and the reply says the device
was too slow rather than that a model failed. Neither case counts against the
reranker's health, since the same device ranks the same way the next time.

CPU and GPU profiles determine which inference tasks run on which devices. The
CPU profile reranks on the CPU too, with a relevance mapping measured on the
CPU's own scores; it is much slower, as [operating limits](../limitations.md)
describe. A profile with GPU support can place corpus embedding, query embedding
and reranking differently; selecting a GPU profile does not mean every task runs
on the GPU. With CUDA, the reranker runs a version of its graph that combines
operations to go faster, or the original graph when that version cannot load;
`health` names the one that ran. With Vulkan, it always runs a corrected version,
because the GPU runtime misreads which words the original graph should ignore at
some passage lengths. If that version's file is missing or damaged, results keep
the fusion order and the reply reports the failure. Configuration also permits
reranking to be turned off. That is a different condition from an enabled
reranker failing during a request, and the reply says which one happened.

On a GPU, the embedding model leaves its largest table, which holds the first
vector of every token, in the model file. It reads only the rows a text needs,
and the vectors are the same as with the whole table in GPU memory.

With CUDA it also runs a faster version of its graph. That version combines
operations and does most of the work in half precision: the numbers take half the
space, and the card computes them faster. The vectors differ slightly from the
original graph's. In a test with 970 questions, search found about as many useful
passages, also in an index that holds vectors of both kinds.

Each time the model loads, the card first computes a short text whose vector
Daecore knows. The original graph runs instead on a card that gets a wrong
result, on one that is slow in half precision (GTX 10 or older), and when the
faster version's file is missing or damaged.

Each model also has its own boundary during a request:

- **Warm-up.** While a required search component is still loading, the service
  can refuse the request with retry guidance while warm-up continues outside it.
- **Query embedding.** If the configured query embedder fails on the GPU and the
  served index approves a CPU copy of the same model for queries, that copy
  loads in the background and semantic search continues on it; health then names
  the CPU route. Until it is ready, or without an approved copy, lexical search
  proceeds with the original query and a notice. The configured route takes over
  again once it serves.
- **Reranking.** If the GPU reranker fails and cannot recover, the CPU copy of
  the same model scores the same candidates with its own relevance mapping, once
  it has loaded and only when the request has time left for that slower pass,
  under the same time limit as any reranking pass.
  Otherwise the request keeps fusion order and reports the failure.

Neither fusion order nor lexical search alone establishes that the surviving
ranking is as strong as the fully available path.

## Choose how much to return

The final ranking is a candidate list, not the reply. A separate
[selector](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/prefix_selection.py)
decides how many leading results to return and never reorders them. It is a small
score calculation after reranking: it makes no extra model call and learns nothing
from your use.

With suitable reranker scores and matching calibration data, the selector converts
each score into an estimated probability that the passage is useful evidence. It
first takes results from the top until one falls below 75%, within a ceiling of 20.
These results have at least 75% estimated relevance. The selector fills a short
selection to 3 if that many candidates exist. It can then include close
matches, returning at most 20 ranked items.

| Situation | Starting results |
|---|---|
| Scores and calibration are usable | The leading results at 75% or higher, up to 20 |
| Fewer than three clear 75% | The first three, with the weaker ones marked below the threshold |
| Fewer than three candidates exist | Those candidates; an empty list stays empty |
| No usable calibrated scores | Up to ten results in the existing order, marked unconfirmed |
| The same, and the query embedder did not run | Up to three, marked unconfirmed |

Scores are unusable when calibration is unavailable or incompatible, ranking
is degraded or reranking is turned off. The reply distinguishes a deliberate
choice to turn off reranking from a failure.

The minimum of three keeps a reply from shrinking to one result when the top score
improves, and the ceiling of 20 limits context size.

**Close matches.** In automatic mode, Daecore can include results just below
the threshold when their scores stay close together.

- The first reply includes up to 2 close matches. Each carries
  `below_relevance_threshold: true` in MCP.
- If more close matches remain, `recall` can offer up to 3 more on request.
  The starting results, automatic additions and optional matches together
  stay within the first 20 ranks. Fixed counts and unconfirmed rankings skip
  this check. CLI search caps the selected list at 10. It offers no extra page.

In this example, the first reply shows six results. The agent can request
ranks 7–9 together if the first six leave a question open.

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

**The five-point rule** applies only after Daecore selects the starting results.
Each additional result must score at least 50% and drop by at most 5 percentage
points from the result just above it. Daecore stops at the first result that
fails either check.

Here, the rule starts at rank 5. The score falls from 76% to 74%, only two
points, so Daecore includes it. Even with room on the optional page, Daecore
would stop at rank 10. The score falls 24 points from 65% to 41%, below the
50% minimum.

To request the optional page, pass [`expansion.cursor`](../reference/mcp-results.md#recall-pages)
as `cursor` with the original search arguments.

The 75% figure is a selection threshold, not a measure of accuracy. The estimate
describes passage relevance under the labeling rules used to fit the mapping. It
does not establish truth, novelty, answer completeness or that an agent will use
the passage. Calibration also cannot supply missing evidence or remove repetition:
several passages may repeat one fact, and a question with no useful evidence may
still receive the best available material.

Each mapping belongs to one exact model, runtime and search pipeline, so it is not
a generic conversion that can be carried over to unrelated scores. A different
model or provider cannot borrow it.

Reranking scores at most 45 candidates, or 25 on a device too slow for all 45
within the time limit. Unconfirmed selection returns up to 10 eligible
candidates, retaining a valid reranker's order when one exists and using
fusion order otherwise. When the query embedder did not run, so keyword
matching alone found them, it returns up to 3. Unconfirmed replies can
add a [recall return](memory.md#recall-returns).

MCP `recall` has no result-count argument. A top-level `cursor` continues
through qualifying results beyond rank 20. An `expansion.cursor` opens the
optional close matches. Both reuse the original ranking.
See [recall pages](../reference/mcp-results.md#recall-pages) for an example.

The composer then fits the selected passages into the response budget. For MCP,
the first ten results arrive whole when space permits and each later one as an
excerpt of about 500 bytes. Beyond that budget it shortens lower ranks first,
protecting the leading ranks up to a per-item cap while retaining a minimum
excerpt for each selected item. Identities and order stay unchanged. Cuts
prefer whole words near the bound, and a long unbroken run
such as a URL is shown in part rather than dropped; `shortened` and
`original_chars` disclose missing text, and `inspect` reads the stored passage
in full.
The composer does not run another search, rerank the survivors, summarize their
meaning, or silently replace a selected item with something easier to fit. If
even the required response framing cannot fit, it returns an explicit
composition failure.

### Set a fixed number

The rules above decide the count by default. To decide it yourself, set
`results` in the `[search]` table of the
[settings file](../configuring.md#installation-wide-tables) to a whole number
from 3 to 20.

- Every reply shows that many of the leading results, in the same order. It
  shows fewer only when fewer were found.
- Results below 75% fill the remaining places and keep their mark. An
  unconfirmed ranking shows the full number too, still marked unconfirmed.
- The number is a cutoff, so the reply has no cursor or expansion. It still counts the
  results past the number that met the threshold.
- `daecore search` shows at most 10, even when the number is higher.

A fixed number makes the size of each reply predictable. In exchange, a narrow
question can bring weak results, and a broad one can leave out relevant ones.

## Read the result as evidence

Each item's id distinguishes owned memory (`mem_`), imported memory (`imp_`) and
source passages (`corp_`). `id_prefix` selects those kinds before ranking.
Document passages identify their source, section and workspace; memory can add
recording dates, correction details, annotations and citation status. These
fields help explain why two apparently conflicting statements may differ. For example, a
replacement memory can point back to the decision it corrected, while a
document passage locates the procedure that still needs checking. The excerpt
alone need not contain that whole history.

When several files contain identical text, recall returns it once. `also_in`
counts the other eligible files and names up to three. On later pages, recall
checks which files in the selected workspaces contain that text now. This
applies to both saved memories and document passages. A difference of even
one character keeps two results separate.

The returned text comes from indexed snapshots and saved records. Even
`inspect` reads the stored passage, not the current file on disk. A source path,
date or hash does not establish that a claim remains current or is true. If the
deployment procedure has changed since indexing, check the file through your
host's file tools before relying on the excerpt. Correct a document claim at
its source; use memory correction tools for an owned memory.

A new memory can appear in search once Daecore adds it to the index.
To read it immediately, use the ID returned by `remember` with `inspect`.
The [memory guide](memory.md) explains how saving and indexing work.

## Follow a failure through the same flow

Suppose the deployment question reaches reranking and the reranker fails. The
already collected candidates remain in fusion order. The selector uses its
unconfirmed prefix rather than applying a confidence mapping to unsuitable scores.
The composer still preserves those selected identities, and the reply marks the
selection unconfirmed and reports its reason. You can inspect those passages and try
the suggested exact listing. Recall's `next` keeps its date bounds, record kinds
and workspaces, but reduces the question to an all-words search of up to four
terms: its identifiers and distinctive spellings, else a name of several words
such as Park Slope, else its longest topic words.
A file path in the question instead selects the memories that name that file.
Browse cannot filter by the question's meaning. A
plausible passage in either reply is evidence to check, not proof that better
evidence was absent.

If the search index fails, the service reports the problem and returns no
ranked matches. If only the memory store is unavailable, search can still
return documents and report that memory could not be searched. This differs
from a successful search that found no matches.

Concurrent changes are another boundary. Search ties index results to a matching
view of memory and retries when those views change during the read. Repeated
changes or a busy read pool produce explicit retryable failures rather than a
mixture of revisions presented as one stable result. Always read the error's
retry guidance and the reply's notices. An empty or partial reply, by itself,
does not prove that no relevant evidence exists.

## Use exact reads for exact questions

If you already know a phrase, identifier or date range, use `browse` first.
It matches text and metadata without relevance ranking; a question in words is
for semantic recall. Literal words go in the query's `where.contains`, with
`where.match` choosing `all`, `any` or `phrase`. An omitted, null or blank `contains` adds no
word filter. Ordinary words ignore case and accents; terms containing `_`, `.`,
`/` or `-` use whole-identifier matching. Internal capitals alone do not make an
identifier. That difference matters when looking for a particular configuration
key or path instead of any passage about the same
topic. A run of Chinese or Japanese characters is one word here, unlike in
recall, so `数据库` does not match `数据库连接`. The
[browse reference](../reference/mcp-tools.md#browse) specifies the matching
options.

Exact results are paged with `order: "newest_first"` by default. To follow how a
topic changed, use `order: "oldest_first"` and `where.state: "all"`: retired
revisions show `retired_at` and, when present, `replaced_by`.

`recorded_at` has a `time_basis`: owned memory uses when it was saved, imported
memory when its section's text was written (`source_written`), and a passage its
document's date. A passage without such a date shows `first_indexed`,
sorts last in both directions and falls outside date bounds. A date known only
to the day carries `time_precision: "day"` and sorts at its local midnight.
Recall, browse and statistics use the same inclusive local-day bounds,
`recorded_from` and `recorded_to`; those bounds belong inside `where` for the
exact tools. Dates mentioned in a
memory's prose do not change its recorded date, and replacement wording counts by
the day it was saved. An end date therefore also leaves out replacements and
write-ups saved later, which recall's `later_records_excluded` notice says.

A continuation can remain even after a short or empty page, because confirmation
work is bounded and some records may be unreadable. Continue using the returned
cursor and unchanged options when you need the complete result. A stale cursor
requires restarting the read; the service does not silently continue against a
different collection. Notices about unreadable records limit any completeness
claim.

`fetch_stats` counts and groups the same filtered population without sampling a
ranked reply. Browse's `include: ["totals"]` adds the listing's exact size when
needed. Both expose `complete: false` when a count cannot finish; a partial read
does not establish a complete total.

`inspect` looks up a returned identity for full text and optional details. A
`doc_` file or heading is read from its indexed text, in bounded pages; memory's
optional related `bodies` page separately from its own whole body. See
[inspection and continuation](../reference/mcp-tools.md#inspect). Exact inspection
does not replace a stale identity with similar content. Each refused identity
names what is known, with the same code in every tool:

- `invalid_id`: text that is not an id a read tool returns.
- `not_found`: an id or prefix that names nothing the reader can see, such as an
  erased memory, a passage a reindex replaced or a mistyped id.
- `stale_id`: an id that still matched, but whose passage was gone by the time it
  was read.

A passage that cannot be read for the moment, such as during a database error,
is refused as `inspection_unavailable` with a retry, never called stale. These
exact reads leave recall-return facts unchanged.

Finally, earlier states are read from retained history, not reconstructed.
`inspect` shows what a memory replaced and why, with the earlier wording on
request, and `browse` with retired revisions included lists a topic's versions
oldest first. Neither searches an earlier corpus or rebuilds old source files.
For a question about why the deployment policy changed, read that history
alongside the sources it names, keeping missing history distinct from evidence
that the policy never existed.

[Documentation index](../README.md) · [How memory works](memory.md)
