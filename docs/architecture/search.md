# How search works

Daecore's relevance search brings indexed documents and saved memories into one
ranking. It returns passages with their sources, rather than composing an answer
from them. You can then inspect a passage, check the live source, or follow its
links. This page follows that route and explains what a short, empty or degraded
reply actually tells you. See the [MCP reference](../reference/mcp-tools.md#recall)
for the current arguments and response fields.

## Start with an evidence question

Consider a hypothetical question: **“Why does a failed build leave the previous
site available?”** A workspace document might describe the deployment sequence,
while a saved memory explains the decision behind it. Calling `recall` with that
question can search both kinds of evidence together. You do not need to know
which contains the answer first. The result still distinguishes a document
passage from an owned or imported memory, so you can judge each in context.

The request first establishes which documents are in scope. By default, the
working directory attached to that request selects the deepest matching
registered workspace. This is request-specific: the directory that originally
started the daemon does not become everyone's search scope. You can explicitly
select other registered workspaces or all enabled workspaces when the question
requires that breadth. A memory's workspace records where it came from; it does
not confine that memory to searches from the same directory.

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
boundaries. It keeps the original question and does not split every phrase
joined by “and.” For the deployment example, semantic matching can find wording
about retaining a successful release, while lexical matching can help with the
specific words used in a build procedure.

Each model reads a bounded query: the query embedding takes 128 tokens including
its task prefix, about 98 English words, and the reranker 128 query tokens.
Search refuses a question longer than either window reads whole, saying how far
to shorten it, rather than ranking a shortened question.

Dense candidate search first compares compact sign codes, then rescores a bounded
shortlist using quantized vectors. This is approximate: later reranking cannot
recover a passage that never reaches its candidate pool.

Each of these searches contributes an ordered list. Reciprocal rank fusion
combines their positions into a shared order, without treating a lexical score
as though it were a semantic score. Text that appears in more than one useful
ranking can gain support from each. The candidate pool is bounded before the
more expensive reranking stage. Documents and memory share that pool; each does
not receive a reserved quota that must be filled regardless of the question.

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
reranker changes that ordering; it does not rewrite the passages. If it cannot
produce usable scores, search retains the fusion order and reports the
degradation instead of discarding otherwise usable candidates.

CPU and GPU profiles determine which inference tasks run on which devices. The
CPU profile deliberately serves fusion order without a reranker. A profile with
GPU support can place corpus embedding, query embedding, reranking and
classification differently; selecting a GPU profile does not mean every task
runs on the GPU. Configuration also permits reranking to be disabled. These are
different conditions from an enabled reranker failing during a request, and the
response should be read with that distinction in mind.

Model loading also has a request boundary. While a required search component is
still warming, the service can refuse the request with retry guidance while
warm-up proceeds outside it. A failed reranker can instead permit search using
the fusion fallback. Query embedding has its own degradation path: when that
path is usable, lexical search proceeds with the original query and a notice.
Neither fallback establishes that the surviving ranking is as strong as the
fully available path.

## Choose how much to return

The final ranking is a candidate list, not the reply. A separate selector takes
an unchanged prefix of that list. With suitable reranker scores and matching
calibration data, it estimates passage relevance and keeps the leading results
that clear its threshold, subject to a fixed return ceiling. Calibration must
match the model, runtime and search pipeline being used. It is not a generic
conversion that can be carried over to unrelated scores.

There is also a small fallback size. If too few leading candidates clear the
threshold, the selector can still return that small prefix, marking the weaker
items as below the threshold. If calibration is unavailable or incompatible, the
ranking lacks the required healthy scores, or the profile runs no reranker,
nothing estimates relevance: the selector returns a deeper prefix in the existing
order, marked unconfirmed, and names a profile without a reranker apart from a
failure, since that is its normal state. If fewer candidates exist, only those
candidates can return. An empty candidate list stays empty. Search does not
invent filler to reach a target size.

Reranking scores at most 50 candidates. With valid calibration, recall keeps the
leading candidates with at least 75% estimated relevance, returning at most 20
ranked items. It fills a short selection to 3 if that many candidates exist;
without calibrated reranking it returns up to 10 candidates in fusion order.
CLI search caps the selected list at 10.

The MCP `recall` request has no result-count argument. A longer query does not
request more results, and changing `focus` does not change selection. Neither
interface's returned list is an exhaustive count of everything in the store;
use an exact search or count when completeness matters.

The composer then fits the selected passages into the response budget. For MCP,
it shortens excerpts without changing their selected identities or order.
Shortening is disclosed, and `inspect` can retrieve the stored passage in full.
The composer does not run another search, rerank the survivors, summarize their
meaning, or silently replace a selected item with something easier to fit. If
even the required response framing cannot fit, it returns an explicit
composition failure.

## Read the result as evidence

Each item carries an identity and enough source information to investigate it.
Document passages identify their source and section; memory can add recording
dates, correction details, annotations and citation status. These fields help
explain why two apparently conflicting statements may differ. For example, a
replacement memory can point back to the decision it corrected, while a
document passage locates the procedure that still needs checking. The excerpt
alone need not contain that whole history.

The returned text comes from indexed snapshots and saved records. Even
`inspect` reads the stored passage, not the current file on disk. A source path,
date or hash does not establish that a claim remains current or is true. If the
deployment procedure has changed since indexing, check the file through your
host's file tools before relying on the excerpt. Correct a document claim at
its source; use memory correction tools for an owned memory.

The optional `focus` makes the same evidence easier to read for a particular
purpose, such as a decision, constraint or procedure. It changes neither source
wording nor ranking. Classification labels describe the kind of content a
passage appears to contain; they do not certify it. Missing current
classification is unknown, not proof that a passage lacks a particular role.
Repeating an otherwise identical query under different focuses therefore does
not explore a new search space.

A just-saved memory may also appear separately as `pending` while its search
entry is being published. This is a bounded addition based on matching pending
memory, outside the ranked list. It does not receive a search rank or become a
substitute for the ranked candidates. The distinction lets you see relevant
recently saved text without pretending that indexing and normal relevance
selection have already completed. The [memory deep dive](memory.md) explains
that publication boundary.

## Follow a failure through the same flow

Suppose the deployment question reaches reranking and the reranker fails. The
already collected candidates remain in fusion order. The selector uses its
small fallback rather than applying a confidence mapping to unsuitable scores.
The composer still preserves those selected identities, and the reply reports
the degraded or unconfirmed selection. You can inspect those passages and try
the suggested exact lookup. A plausible passage in this reply is evidence to
check, not proof that better evidence was absent.

A search-index failure is more restrictive. The read service cannot manufacture
a ranked list from a failed index read. It reports the problem; a separately
available pending memory may still be shown. Conversely, if the memory store
cannot be read but the document index is usable, search can retry the document
lane without pretending that memory was searched successfully. “No eligible
memory,” “no indexed memory yet” and “memory unavailable” remain different
states, with different implications for your next step.

Concurrent changes are another boundary. Search ties index results to a matching
view of memory and retries when those views change during the read. Repeated
changes or a busy read pool produce explicit retryable failures rather than a
mixture of revisions presented as one stable result. Always read the error's
retry guidance and the reply's notices. An empty or partial reply, by itself,
does not prove that no relevant evidence exists.

## Use exact reads for exact questions

If you already know a phrase, identifier, date range or returned identity, an
exact read is often a better next step than another semantic question. `browse`
matches text and metadata without relevance ranking. Ordinary words are matched
without case, accent or punctuation distinctions; compound identifiers retain
their whole-identifier matching rule. That difference matters when looking for
a particular configuration key or path instead of any passage about the same
topic. The [browse reference](../reference/mcp-tools.md#browse) specifies the
matching options.

Exact results are paged in recorded-time order, newest first by default, not
sorted by similarity. To follow how a topic changed, ask for the oldest first
and include retired memory revisions: each one then says when it stopped being
current and which memory replaced it. A continuation can remain even after a short or empty page, because confirmation
work is bounded and some records may be unreadable. Continue using the returned
cursor and unchanged options when you need the complete result. A stale cursor
requires restarting the read; the service does not silently continue against a
different collection. Notices about unreadable records limit any completeness
claim.

`fetch_stats` counts the same filtered population without sampling a ranked
reply, and `inspect` looks up a returned identity for its full text and
optional details. Exact inspection does
not replace a stale identity with similar content: a stale-id response asks you
to obtain a current one. These reads do not award the lifecycle credit that a
qualifying completed recall response can earn for owned memory.

Finally, earlier states are read from retained history, not reconstructed.
`inspect` shows what a memory replaced and why, with the earlier wording on
request, and `browse` with retired revisions included lists a topic's versions
oldest first. Neither searches an earlier corpus or rebuilds old source files.
For a question about why the deployment policy changed, read that history
alongside the sources it names, keeping missing history distinct from evidence
that the policy never existed.

[Documentation index](../README.md) · [How memory works](memory.md)
