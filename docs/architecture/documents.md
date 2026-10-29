# Documents and indexing

A file becoming visible to Daecore is not the same as its content becoming
searchable. Discovery finds candidates, admission decides which discovered
content to keep, parsing extracts passages, and index publication makes a checked
result available. Document structure and written links travel with those
passages. This page follows an edited guide through that path and explains
where a failure leaves the earlier index intact. For everyday commands, start
with [ongoing use](../usage.md).

## Workspace identity comes first

The workspace registry associates an identity with a root directory. A build or
file update resolves that workspace's effective sources and policy before
touching its rows in the shared index. The workspace identity participates in
document and passage identities, so equal relative paths in different roots do
not overwrite each other. Removing or moving a registered root also changes
which queued events may still act on it; a notification cannot recreate an old
registration.

Workspace selection scopes document results. Saved and imported memories remain
shared across the installation, even when they record an originating workspace.
The document pipeline therefore does not provide separate memory access rules
for each checkout. Source configuration and registration have different jobs:
the registry identifies the workspace; [settings](../configuring.md#workspace-sources-and-discovery)
describe what to read there. Agent memory consent has its own path and is not
implied by registering documents.

## Document formats share one admission path

The [shared format policy](https://github.com/tuan-hg/daecore/blob/main/src/daecore/document_formats.py)
defines automatic discovery for Markdown, text markup (reStructuredText,
AsciiDoc and Org), PDF, DOCX and PPTX, the same in every folder. Markdown
receives structural parsing; the other text markup forms
are read as plain text rather than through full language-specific renderers.
[Document formats](../reference/document-formats.md) lists the content
each provider extracts and its limits.

Plain `.txt` files, logs, HTML (`.html` and `.htm`), CSV, JSON, JSONL and NDJSON require declared
sources. Parser support does not automatically make a file eligible for directory
discovery. This distinction keeps copied text corpora, run logs, structured
datasets and other machine output from entering ordinary search merely because
the parser can read them.
Evaluation discovery remains narrower than reading an entire evaluation tree:
raw inputs, labels, captures and protected subtrees are excluded before content
classification. The [discovery owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/admission/discovery.py)
defines that boundary.

Document providers validate the captured file's format and extract its text before
the admission cascade samples it. They run in a separate process with a time
limit and an OS allocation limit. Original bytes and their identity remain
distinct from the generated text representation. No remote resources, macros
or scripts are executed.

## Declared sources and discovery take different routes

A declared source is an explicit selection: one file, or one folder with the
`files` lines it takes, plus parser options. Discovery considers the eligible
remainder through the admission rules. The repository's own ignore files, then
the installation and workspace ignore patterns, govern discovery; a declared
source answers only to its own `files` lines. Declaring a source also does not
override intrinsic filesystem safety boundaries. These differences are why
moving a rule between a source's `files` and the ignore settings can change
what is read.

Every pattern list in `daecore.toml` is matched as `.gitignore` lines by one
[matcher](https://github.com/tuan-hg/daecore/blob/main/src/daecore/ignore_policy.py):
ignore patterns from the workspace root, a source's `files` from its folder and
archive patterns from the workspace root. The
[path expansion code](https://github.com/tuan-hg/daecore/blob/main/src/daecore/parsers/__init__.py)
owns a source's walk, entering only the folders a `files` line can reach, with
containment and traversal errors. Keep overlapping source definitions
deliberate: per-file updates choose the first matching declared source. The
[configuration guide](../configuring.md) describes the pattern rules.

## Walking is bounded and reports completeness

Discovery and declared folder sources share the
[filesystem walker](https://github.com/tuan-hg/daecore/blob/main/src/daecore/filesystem_walk.py).
It preserves stable logical paths while handling platform path forms and
checking resolved containment. Version-control metadata and Daecore's own
mutable workspace state are intrinsic exclusions. A linked path outside the
authorized root must not become an indirect way to read another directory.
Ignore-policy negation cannot remove these intrinsic boundaries.

File and directory ceilings bound traversal effort. The result records whether
enumeration completed and why any relevant path could not be inspected. Reaching
a ceiling or losing access is not equivalent to finding no files. An incomplete
inventory can explain a failure but cannot justify publishing a complete
replacement. This protects against a misleading rebuild that deletes earlier
searchable material simply because a scan stopped before reaching it.

## Admission judges discovered content

The [admission cascade](https://github.com/tuan-hg/daecore/blob/main/src/daecore/admission/cascade.py)
first applies path and structural checks, then a selective inexpensive classifier,
then semantic scoring for the remaining uncertain candidates. The inexpensive
classifier can admit suitable knowledge-shaped content or abstain; it does not
exclude a file. Semantic scoring compares a bounded sample against shipped
examples of useful knowledge and disposable output. Confident unwanted content
can be excluded; uncertainty is retained and flagged for review.

An unavailable or failed semantic scorer also admits and flags rather than
silently discarding uncertain knowledge. This fallback concerns the content
decision, not permission to read an unsafe path or publish an incomplete capture.
Samples include bounded regions from a document rather than assuming the opening
lines represent everything. Exact decision reuse depends on matching content
and policy identities; a cached result is not permanent permission for later
bytes at the same filename.

## The build reads the bytes that were admitted

Admission can capture source bytes and bind them to a candidate inventory and
the chosen policy. The [build discovery owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/build/discovery.py)
freezes per-source membership and validates those copies. Parsing then reads
the captured inputs, not an unrelated later version fetched by filename. A
changed or unverifiable copy refuses the build. A source plan is not safely
reusable after its owned copies have been released.

PDF, HTML, DOCX and PPTX extraction shares one bounded decoder within a build.
Admission and parsing reuse a disk-backed result only for matching source bytes
and format. Each document keeps its own 30-second deadline. The memory limit
belongs to the decoder process, which is recycled after 32 inputs; a memory
limit or failure in a reused decoder counts only after a fresh decoder repeats
it. A document over its own limit stops only its decoder, and the next document
starts a fresh one. Exported setup plans retain raw copies and rederive their
projections in the receiving process.

Files can still change while a build runs, and such edits never stop it. A file
saved while it is captured is read once more; one still changing, or removed,
is left out of the snapshot. Edits made after the snapshot, including during
the approval prompt of `daecore add`, are drift: the build indexes its frozen
bytes and notes the drift. Publication reconciliation compares identities,
applies the later edits it can, and records unsettled work; successful pointer
replacement alone must not claim every later edit was included. When the
daemon starts watching a newly added workspace, it replays any edit made before
that watch existed, as it does for every workspace when it starts.
The [publication path](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/build/publication.py)
keeps completion evidence separate from merely finishing model computation.

## Shape detection chooses an extractor

The [automatic parser](https://github.com/tuan-hg/daecore/blob/main/src/daecore/parsers/auto.py)
uses extensions for record and plain-text formats, and structural evidence for
Markdown. It distinguishes dated entries, dated incidents, titled sections and
ordinary sections. Date-like text alone is insufficient for every dated shape;
the corresponding body structure matters. Low-confidence detection is exposed
in parser evidence. When detection abstains, the sections extractor provides a
broad fallback instead of dropping the file for lacking a recognized template.

Detection and extraction share one captured input. Text documents retain the
bytes needed for their text and outline; record inputs can use a leased disk
copy to avoid retaining the whole input in memory. The outcome carries input
identity, shape, disposition and record counts. Empty, unreadable, malformed,
skipped and parsed outcomes are distinguishable. Some of these are returned
outcomes rather than exceptions, so zero passages alone cannot establish that
reading succeeded.

Document projections enter the same sections parser. PDF pages and PowerPoint
slides become named sections; Word and HTML sections retain source-block
locations. Authored punctuation stays literal, so it cannot accidentally create
Markdown headings, links or hidden HTML. The projection retains the original
file hash, provider identity and explicit omissions alongside its text.

## Parsing has explicit resource limits

The [input-budget owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/input_budget.py)
bounds parser allocation, work, output, object counts and elapsed work. Capture
and retained build output have separate budgets. JSON input has an additional
size limit, and structured extractors bound their record handling. A file over
its own limit is left out as unsupported, with the exact limit recorded, rather
than published as a truncated replacement. A file over its input size is
identified by its size and never read. A shared budget, such as capture or
retained build output, stops the build and keeps the previous index. These
limits bound processing; they are not advice to trim important evidence until a
quality score improves.

Parsing also records non-clean outcomes in ingestion evidence and diagnostics.
A record extractor can report malformed or skipped records while emitting the
valid ones it handled. A returned unreadable or empty outcome is not the same
as a raised budget error. Read the per-file result through
[`daecore sources`](../reference/cli.md#daecore-sources) when investigating missing
content, rather than interpreting an overall chunk count as proof that every
selected file contributed all of its text.

## Sections and passages have different jobs

The [section extractors](https://github.com/tuan-hg/daecore/blob/main/src/daecore/parsers/builtin.py)
preserve useful title and heading context while splitting long bodies. A large
section can be divided at suitable subheadings or into bounded parts when no
such boundary is available. Structured records carry their identifying frame.
That framing is recorded explicitly so later passage splitting knows which
characters are context supplied by the parser and which are the source body.

The [passage geometry](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/geometry.py)
then checks the complete input against the selected tokenizer's envelope,
including template overhead. Oversized material becomes bounded passages;
overflow parents can retain the larger unit for reconstruction. The index records
the geometry and embedding contract it used. A per-file update refuses a
mismatched contract and calls for a rebuild instead of mixing incompatible
passage layouts or vectors in one searchable index.

## A document is more than its passages

The [document builder](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/document_projection.py)
creates one indexed document for a file that contributes passages. It binds the
document to the same parser input hash and text as those passages. Full, cold,
workspace and per-file build paths share this function. Text normalization and
UTF-8 byte positions let the stored text, outline, links and citation spans agree,
including when the original file has a byte-order mark or Windows line endings.

The [outline parser](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/outline.py)
recognizes Markdown headings and explicit anchors without treating fenced code
or front matter as document sections. It preserves deep headings and duplicate
anchors independently of passage cuts. A long section can produce several
search passages while remaining one outline section. Quoted or list-contained
headings contribute anchors inside their containing section; they do not become
ordinary top-level outline entries. Plain-text documents retain a whole-file
entry rather than invented headings.

Extracted documents store their extraction details separately from this Markdown
representation. Inspection can therefore identify the original PDF, HTML,
Word or PowerPoint source and its locations without presenting the projection
as the original file. Source edits replace the current projection; document
revision history remains source-owned.

An agent without file access can pass a returned `doc_` id to `inspect` to read
that indexed file or heading subtree as text. MCP pages stay within 24,000
rendered UTF-8 bytes; concatenate their `content` in `offset_chars` order and
use `cursor` as the next request's `cursor`. `original_chars` describes
the selected text's full length, and `shortened` marks a fragment. The cursor
binds the text revision: changed indexed text requires a restart rather than
joining fragments from different texts. The command line reads the same text whole.

This is indexed text, never an arbitrary path read or an extraction of the live
file. Records files such as CSV, JSON and logs have no whole-document text here;
they return `document_text_unavailable`, and their `corp_` passages remain the
text-inspection route. Exact reads still check workspace availability and import
consent. An archived snapshot is readable by known id and says `archived: true`.

## Written links are evidence, not filesystem instructions

The [link extractor](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/links.py)
records explicit Markdown, HTML and wiki links, plus supported path mentions.
It retains the written form and its position. Images and links inside code
blocks do not become ordinary outgoing links. Paths detected in plain prose
are stored but currently are not followed or counted by readers. Writing a
filename near a paragraph therefore does not guarantee a traversable relation.

Document providers carry [supported hyperlinks and anchors](../reference/document-formats.md#links-and-source-identifiers)
into this same graph. They retain the original file as the target; an internal
PDF page or PowerPoint slide link resolves to its indexed section. Unsupported
actions are reported as omissions and never executed.

Link resolution uses the reader's visible indexed documents and selected
workspace roots; it does not inspect arbitrary filesystem targets. Relative
paths, wiki names, folder pages and heading fragments have distinct matching
rules. Ambiguous targets remain ambiguous, unavailable targets remain unavailable,
and web links stay external. A target indexed later can become resolvable without
rewriting the source document's stored link. The
[resolver](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/resolution.py)
owns these choices.

## Citations preserve what was cited

A [document locator](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/locators.py)
records the document scope and path, heading context, quoted text where present,
and fingerprints of the file and cited region. It is written when the citation
is made, not silently rewritten after each edit. Heading matching can find
support after a heading rename by examining the words beneath it. Exact-text
fingerprints then distinguish unchanged support from changed surroundings or
missing text.

Quote matching tolerates differences in whitespace and line endings. The words
must still identify one span; an ambiguous match is refused with the matching
locations so the agent can choose more distinctive surrounding words. Stored
target bindings remain the evidence of what was cited, including when a memory
correction carries the citation to its replacement.

The resulting `current`, `modified` or `stale` status describes indexed evidence,
not the truth of the saved claim. The original file may have changed again
since indexing. A file citation, section citation and quoted passage cover
different amounts of text, so an unrelated edit need not have the same effect
on each. This is why preserving both document structure and passage identity
matters beyond ranking search results.

## Following one edited guide

Suppose you edit a registered static-site project's publishing guide. The
[watcher](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/watcher.py)
routes the notification to its workspace, filters irrelevant events and queues
the path. It rechecks that the workspace is still registered, enabled and
available before applying work. A discovered file is judged against the policy
used by the served index; it cannot inherit permission from an obsolete receipt
merely because the watcher saw its previous version.

The [mutation owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/corpus_mutation.py)
serializes the update against index publication. An unchanged content identity
can avoid repeated admission and writes. Changed bytes pass
through parsing and document construction; newly required passages are embedded
before the database write transaction begins. Deletion and unchanged-content
paths do not need to load an embedder simply to remove or retain existing rows.

Indexing never loads the facet classifier. Before projection, row preparation
assembles each logical section in fragment order and hashes its exact UTF-8
input. Every fragment, overflow parent and child passage carries that section's
digest. An edit to an earlier fragment refreshes the digest on surviving rows of
the same group, while preserving their unchanged text vectors. The separate
labeler uses those input identities to find work.

Document dates and their basis are also resolved during row preparation, once
per document with a shared Git state for the build. A file update refreshes the
date and basis on unchanged rows in the same transaction. Frontmatter `type:`
has no structured interpretation; text retained in a passage remains ordinary
source text.

## The file update commits together

The [delta updater](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/delta.py)
applies passage changes, the stored document, filtering metadata, ingestion
evidence and freshness updates within one database transaction. On an exception
inside that transaction, rollback preserves the previous file's searchable
state. For example, an error after writing the new document must not leave its
outline describing new text while the old passages are still served. Cache
invalidation belongs to the caller after a completed update.

A missing file removes only that workspace path's indexed document and passages,
subject to the discovered-source evidence checks. It does not erase saved
memories that cited the file. Affected citation statuses change in the same index
transaction. Cleanup of returned-result history is handed separately to the
memory store through durable work records, so a busy memory store need not undo
a completed document update. Citation status can show unavailable support without
rewriting the claim itself.

## Backpressure is visible work

Watcher queues have bounded capacity, debounce repeated events and distinguish
temporary contention from failures. Ordinary publication or resource pressure
can defer a path without spending the same retry budget as a failed update.
Repeated failures escalate to workspace recovery; paths that cannot settle are
recorded across restarts. Startup reconciliation and later rebuilds provide
catch-up beyond the live event stream. A running watcher is therefore not a
promise that every notification has already become searchable.

The [queue owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/watch_queues.py)
keeps blocked work visible rather than growing an unlimited in-memory backlog.
Model or passage-contract changes may require an explicit full refresh; they
cannot be repaired by retrying one file forever. Use the reported action and
the [indexing troubleshooting guidance](../troubleshooting.md) to distinguish
pending work from a completed rebuild. Resource limitations can also defer a
background rebuild while preserving the existing, potentially stale index.

## Settings changes are another input

The [configuration observer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/config_observer.py)
waits for unchanged bytes, parses and validates them, and secures the accepted
copy before queuing affected work. A valid intermediate save can still be
accepted; atomic editor saves avoid exposing that intermediate document. Invalid
settings do not become a new accepted configuration. Source or ignore changes
can require workspace or whole-index reconciliation, while other settings wait
for setup or daemon restart as the [settings page](../configuring.md) specifies.

## Reading completion and historical content

The index stores admission decisions, parser dispositions and publication
evidence alongside search data. These answer different questions: a file can
be eligible but unreadable, parsed but empty, or included in a checked snapshot
that still owes catch-up. `daecore sources`, status and Doctor expose the relevant
state. Compare that evidence with the selected workspace and live source before
concluding that a missing result is a ranking failure.

Archive configuration and conservative opening metadata can mark content as
historical. A status word in an example or later paragraph is insufficient.
Ambiguous or conflicting opening declarations do not mark a document historical
by themselves; path and configuration rules still apply. Browse and statistics
include archived passages only with `filters.archived: true`; a link walk needs
`history: true`, including when its root is archived. Walk items for extracted
documents carry `source_document` details and the recorded corpus state. For
useful source structure, see [writing retrievable documents](../usage.md#writing-retrievable-documents);
for how the resulting files and pointers are protected, continue with
[storage and recovery](storage.md).
