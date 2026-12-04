# Documents and indexing

A file becoming visible to Daecore is not the same as its content becoming
searchable. Discovery takes the eligible files, parsing extracts passages, and
index publication makes a checked result available. Document structure and written links travel with those
passages. This page follows an edited guide through that path and explains
where a failure leaves the earlier index intact. For everyday commands, start
with [ongoing use](../usage.md).

## Evidence for the source review

Discovery leaves out a text document when it has at least five non-empty
lines and at least 95 percent of them consist of at least 60 percent
unreadable tokens by character count. These tokens include long hexadecimal
runs, UUIDs, long base64-like runs, memory addresses and terminal escape
codes. Table rows count toward the total and are always treated as readable,
and so is a line that also holds three or more words, such as a checksum
with a short note. Declared sources, native documents and files explicitly included by a
`!` pattern in `daecore.toml` bypass the rule.

The encrypted index records the original file's SHA-256, the fingerprint of
each reader unit in source order after whitespace normalization, and file-wide text measurements.
A refresh that keeps a file's passages keeps this evidence with them.
`daecore sources --review` uses it to suggest files for inspection. Exact file
copies form groups of any size. A unit in more than 32 files cannot nominate a
pair for comparison. It still counts when another unit nominates the pair.
The report lists files where those common units make up at least 60 percent of
the file. An earlier modification time can identify an older version. When
the filenames match apart from their version numbers, those numbers must also
agree with the date order. The word count treats each letter of an unspaced
script as a word. Table rows, including CSV headers and multiline cells, are
exempt from the sentence and line-template checks.

Suggested lines follow the workspace's current declarations and discovery
rules. The review checks citations through linked project identities.
`daecore sources --test-ignore` can preview a registered workspace before
its index is serving. It reports the same file paths a build records.

Daecore counts distinct flagged files per workspace in the background.
`daecore status` and the agent's `health` tool show this count alongside
out-of-date, not-indexed-yet and left-out files. With the service stopped,
status counts files from the local index within its read deadline.
If one review count fails, its value is unknown. The daemon's health
observation records the affected workspace, error class and retry time.

Recall can show up to three other files containing the exact ranked text. Its
`also_in` count includes all distinct eligible workspace and path combinations,
with the displayed file excluded. Each continuation page checks those locations
again against the currently serving workspaces and the original date filter.

## Workspace identity comes first

The workspace registry associates an identity with a root directory. A build or
file update resolves that workspace's effective sources and policy before
touching its rows in the shared index. The workspace identity participates in
document and passage identities, so equal relative paths in different roots do
not overwrite each other. Removing or moving a registered root also changes
which queued events may still act on it; a notification cannot recreate an old
registration.

Workspace selection scopes document results. Saved memories and connected agent memory remain
shared across the installation, even when they record an originating workspace.
The document pipeline therefore does not provide separate memory access rules
for each checkout. Source configuration and registration have different jobs:
the registry identifies the workspace; [settings](../configuring.md#workspace-sources-and-discovery)
describe what to read there. Agent memory consent has its own path; registering
a workspace implies it only for Claude Code's memory of that project.

## Document formats share one discovery path

The [shared format policy](https://github.com/tuan-hg/daecore/blob/main/src/daecore/document_formats.py)
defines automatic discovery for Markdown, text markup (reStructuredText,
AsciiDoc and Org), PDF, DOCX and PPTX, the same in every folder. Markdown
receives structural parsing; the other text markup forms keep their headings
and literal blocks, without the directives and macros a full language-specific
renderer would expand.
[Document formats](../reference/document-formats.md) lists the content
each provider extracts and its limits.

Plain `.txt` files, logs, HTML (`.html` and `.htm`), CSV, JSON, JSONL and NDJSON require declared
sources. A format having a reader does not make its files eligible for
directory discovery. This distinction keeps copied text corpora, run logs,
structured datasets and other machine output from entering ordinary search
merely because Daecore can read them.

Document providers validate the captured file's format and extract its text
before the file is taken. They run in a separate process with a time
limit and an OS allocation limit. Original bytes and their identity remain
distinct from the generated text representation. No remote resources, macros
or scripts are executed.

## Declared sources and discovery take different routes

A declared source is an explicit selection: one file, or one folder with the
`files` lines it takes, plus parser options. Discovery takes the eligible
remainder. The repository's own ignore files, then
the installation and workspace ignore patterns, govern discovery; a declared
source answers only to its own `files` lines. Declaring a source also does not
override intrinsic filesystem safety boundaries. These differences are why
moving a rule between a source's `files` and the ignore settings can change
what is read.

Every pattern list in `daecore.toml` is matched as `.gitignore` lines by one
[matcher](https://github.com/tuan-hg/daecore/blob/main/src/daecore/ignore_policy.py):
ignore patterns from the workspace root and a source's `files` from its folder.
The
[path expansion code](https://github.com/tuan-hg/daecore/blob/main/src/daecore/eligibility.py)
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

## Discovery takes every eligible file

The [eligibility rules](https://github.com/tuan-hg/daecore/blob/main/src/daecore/eligibility.py)
select files by name, place and size. The
[file reader](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/file_ingest.py)
records what happened to each eligible file. For example, a PDF with no text
layer has a stored reason explaining why it has no searchable passages.
[How discovery chooses files](discovery.md) lists the rules and how to read a decision.

## The build reads each file once

Every route reads a file the same way: a build, a single-file update and
`daecore sync`. The [file reader](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/file_ingest.py)
copies the file to a private place while checking it, its reader reads that
copy rather than a later version fetched by name, and the file's record keeps
the fingerprint of the bytes that were read.

During a build, sweep or read-only proof, one decoder reads up to 32 PDF,
HTML, DOCX or PPTX documents from one workspace. It exits when the run ends.
An isolated edit starts its own decoder. Each request has a 30-second
deadline, and the decoder has a 512 MiB allocation limit.
The parent checks the captured bytes and sends them with their format and a
request number over a pipe. The decoder returns the numbered result through
another pipe. The parent checks its length and contents before using it.
Within a run, the parent can reuse its last verified reply for identical
bytes, format and reader settings. Each file keeps its own path and passages.

Files can still change while a build runs, and such edits never stop it. A file
saved while it is read is read once more; one that keeps changing keeps its last
good passages and waits for a later turn. An approval from `daecore add` or
setup binds which files and rules the build takes, not their bytes, so a file
edited after the approval is indexed as it is. Before it publishes, a build looks
at the workspace again; what it could not settle, such as a file still
changing, a file another program holds open or a folder it could not list, is
recorded as work the published index owes, and a sweep settles it afterwards.
When the daemon starts watching a newly added workspace, it replays any edit
made before that watch existed, as it does for every workspace when it starts.
The [publication path](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/build/ledger_publication.py)
refuses a build made from an index that is no longer served, and records each
step of the hand-over, so an interrupted publication is completed instead of
being taken for a finished one.

## Each format has its own reader

A file's suffix chooses its
[reader](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/readers.py):
Markdown, the other markup formats, plain text, CSV, JSON, JSON Lines and logs
each have one. Nothing guesses a file's shape from its contents, so a dated log
and an ordinary note are read by the same rules for their format. A declared
file in no listed format is read as prose.

A reader returns one document: its text, ordered units such as headings,
paragraphs, table rows and records, the outline and written links, and an
account of anything it left out or repaired. Each unit knows where it sits in
the file. Record readers keep every value with its key or pointer; a CSV row
whose width differs from its header's is kept with a note, and a JSON Lines line
that is not an object is counted rather than dropped silently. The reader reads
the captured copy once, and its result carries the input's identity, its
disposition and these counts. Empty, unreadable, malformed and parsed outcomes
are distinguishable. Some of these are returned outcomes rather than exceptions,
so zero passages alone cannot establish that reading succeeded.

PDF, Word, PowerPoint and HTML files are read by a
[decoder](https://github.com/tuan-hg/daecore/blob/main/src/daecore/document_extraction/providers.py)
in a process of its own, which returns the same document: literal text in
units, the outline and the written links, and what it left out. PDF pages and
PowerPoint slides take generated headings, and a PDF page's or slide shape's
links are listed on a generated line; Word and HTML keep their own headings, and
every unit keeps its page, slide or source-block location. The stored document
keeps where those generated lines lie, so a quote never binds to them, whether
it cites a passage, a heading or the whole file. The ` | ` a decoder writes
between table cells can be quoted, so a table row can be quoted whole. Nothing in the text
is markup, so authored punctuation cannot create a heading or a link. The
[parent](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/native.py)
checks every field of the result against one fixed form, with its counts and
sizes bounded, before any of it is used, and refuses a result outside it.

PDFium reads PDFs with its built-in substitute fonts. It keeps repeated page
lines and removes soft hyphens and word-join markers from the extracted text.
If PDFium rebuilds the cross-reference table to find the document's objects,
the reader records a recovery note. HTML retains its own parser recovery notes.

## Parsing has explicit resource limits

The [input-budget owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/input_budget.py)
bounds a reader's allocation, work, output, object counts and elapsed work,
and the packer works within the same file's budget. Capture has a separate
budget. JSON input has an additional size limit, and record readers charge for
the records they build. A file over
its own limit is left out as unsupported, with the exact limit recorded, rather
than published as a truncated replacement. A file over its input size is
identified by its size and never read. A shared budget, such as capture, stops
the build and keeps the previous index. These
limits bound processing; they are not advice to trim important evidence until a
quality score improves.

Reading also records non-clean outcomes in ingestion evidence and diagnostics.
A record reader can report malformed or skipped records while keeping the valid
ones it handled. A returned unreadable or empty outcome is not the same
as a raised budget error. Read the per-file result through
[`daecore sources`](../reference/cli.md#daecore-sources) when investigating missing
content, rather than interpreting an overall chunk count as proof that every
selected file contributed all of its text.

## Sections and passages have different jobs

The [packer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/packer.py)
cuts a document along its sections: each passage opens with a short frame,
the file's title and the headings above it, followed by whole units of the
document, and every passage records where each of its own characters lies in
the file.
Records keep their identifying row, record or line label. The frame is recorded
explicitly, so display and citation know which characters are context and which
are the file's own words.

Every passage is checked against the selected tokenizers' envelope, including
template overhead. The index records the packing and embedding contract it used. A per-file update refuses a
mismatched contract and calls for a rebuild instead of mixing incompatible
passage layouts or vectors in one searchable index. [How chunking works](chunking.md)
explains the order of these steps, each method and the alternatives left out.

## A document is more than its passages

The [document builder](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/document_projection.py)
creates one indexed document for a file that contributes passages. It binds the
document to the same input hash and text as those passages. Full, cold,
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

Extracted documents store their extraction details beside the decoded text.
Inspection can therefore identify the original PDF, HTML, Word or PowerPoint
source and its locations without presenting the decoded text as the original
file. Source edits replace the current decoded text; document revision history
remains source-owned.

An agent without file access can pass a returned `doc_` id to `inspect` to read
that indexed file or heading subtree as text. MCP pages stay within 24,000
rendered UTF-8 bytes; concatenate their `content` in `offset_chars` order and
use `cursor` as the next request's `cursor`. `original_chars` describes
the selected text's full length, and `shortened` marks a fragment. The cursor
binds the text revision: changed indexed text requires a restart rather than
joining fragments from different texts. The command line reads the same text whole.

This is indexed text, never an arbitrary path read or an extraction of the live
file. Records files such as CSV, JSON and logs have no headings: their `doc_` ID
reads all the record text the index kept, in order and a blank line apart, as
`browse` shows it with `full_text`. Exact reads still check workspace availability and import consent.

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
records the document scope and path, heading context, the quoted text, and
fingerprints of the file and cited region. It is written when the citation
is made, not silently rewritten after each edit. Heading matching can find
support after a heading rename by examining the words beneath it. Exact-text
fingerprints then distinguish unchanged support from changed surroundings or
missing text. In a PDF, Word or PowerPoint file a heading's fingerprints also
cover which of its lines the decoder wrote, so words that pass between the
author and the decoder count as a change. The whole-file fingerprint stays the
digest of the text, so a moved file is still found.

A citation of a document, a passage or an imported memory must quote the words
its claim rests on, and one without a quote is refused: a citation of a whole
section or file would be flagged by any later edit to it. A records file, which
keeps no text to quote, is cited whole. A passage that holds only lines the
decoder wrote, such as a page heading, has no words to quote, so the agent cites
its file or a heading instead. A citation saved without a quote is still judged
by its whole section or file and cannot be renewed; editing it to quote the
words fixes both.

Quote matching tolerates differences in whitespace and line endings. The words
must still identify one span; an ambiguous match is refused with the matching
locations so the agent can choose more distinctive surrounding words. Stored
target bindings remain the evidence of what was cited, including when a memory
correction carries the citation to its replacement.

The resulting `current`, `changed` or `gone` status describes indexed evidence,
not the truth of the saved claim. The original file may have changed again
since indexing. Because a citation is judged by its quoted words, the text right
beside them and the headings above them, an edit elsewhere in the file leaves it
`current`, while an edit to those words or their surroundings flags it. This is
why preserving both document structure and passage identity matters beyond
ranking search results.

## Following one edited guide

Suppose you edit a registered static-site project's publishing guide. The
[watcher](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/watcher.py)
routes the notification to its workspace, filters irrelevant events and queues
the path. It rechecks that the workspace is still registered, enabled and
available before applying work. A file is judged against the rules the served
index applied; after a rules change, its update waits for those rules to be
applied rather than running under rules the index does not hold yet.

The [mutation owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/corpus_mutation.py)
serializes the update against index publication. An unchanged content identity
can avoid repeated parsing and writes. Changed bytes pass
through parsing and document construction; newly required passages are embedded
before the database write transaction begins. Deletion and unchanged-content
paths do not need to load an embedder simply to remove or retain existing rows.

Each passage carries the digest of the input its optional label is computed
from. A file's date and its basis are resolved once per file, from the head of
the reader's text and the repository's history, with one Git state shared by
the build. Frontmatter `type:`
has no structured interpretation; text retained in a passage remains ordinary
source text.

## The file update commits together

The [file updater](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/file_ingest.py)
writes passage changes, the stored document, filtering metadata and the file's
ledger row within one database transaction. On an exception
inside that transaction, rollback preserves the previous file's searchable
state. For example, an error after writing the new document must not leave its
outline describing new text while the old passages are still served. An error
that belongs to the file, such as the embedding model rejecting its text, then
records a failed attempt that is tried again later, and the update moves on to
the next file. An error of the index, the disk or the embedding model itself
stops the update. Cache invalidation belongs to the caller after a completed
update.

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
recorded across restarts. A look at each workspace at startup, and the sweep
that lost events request, catch up beyond the live event stream, and
`daecore sync` checks every file's fingerprint. A running watcher is therefore
not a promise that every notification has already become searchable.

Before a scheduled sweep, the watcher gives an already queued read a turn. It
releases the index writer while listing files and comparing them with the
ledger. The runtime spills large listings to encrypted temporary storage.
Workspace approval before the runtime exists keeps its listing in memory. If an edit needs the
writer during a long batch of marks, the sweep rolls back its marks and retries.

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
settings do not become a new accepted configuration. A source or ignore change
is applied in place: each affected workspace's file records are brought to the
new rules without rebuilding the index. Other settings wait for setup or daemon
restart as the [settings page](../configuring.md) specifies.

## Reading completion and historical content

The index keeps one record per file alongside search data: whether the file was
indexed or left out and why, and what it still waits for. These answer different
questions: a file can be eligible but unreadable, parsed but empty, or indexed
in an index that still owes a sweep. `daecore sources`, status and Doctor expose
the relevant state. Compare that evidence with the selected workspace and live source before
concluding that a missing result is a ranking failure.

Every indexed document is current: to leave a document out of search, ignore
it. Walk items for extracted documents carry `source_document` details and the recorded corpus state. For
useful source structure, see [writing retrievable documents](../usage.md#writing-retrievable-documents);
for how the resulting files and pointers are protected, continue with
[storage and recovery](storage.md).
