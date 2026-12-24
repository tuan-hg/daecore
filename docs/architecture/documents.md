# Documents and indexing

A file becoming visible to Daecore is not the same as its content becoming
searchable. Discovery takes the eligible files, a reader turns each one into a
document, the packer cuts that document into passages, and one transaction
makes them searchable. Document structure and written links travel with those
passages. This page follows a file along that path and explains where a failure
leaves the earlier index intact. [How discovery chooses files](discovery.md)
covers which files are taken; for everyday commands, start with
[ongoing use](../usage.md).

**On this page:** [The path](#the-path-of-one-file) · [Sources](#declared-sources-and-discovery-take-different-routes) · [Reading](#the-build-reads-each-file-once) · [Failures](#a-failure-costs-only-what-it-belongs-to) · [File states](#each-file-has-one-state) · [Passages and documents](#sections-and-passages-have-different-jobs) · [Links and citations](#written-links-are-evidence-not-filesystem-instructions) · [Staying current](#following-one-edited-guide)

## The path of one file

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/ingest-dark.svg">
  <img src="../../assets/diagrams/ingest-light.svg" alt="The path of one file into the index. An edit, a sweep, a build or daecore sync marks an eligible file due, and its bytes are read once and fingerprinted; bytes already indexed under the same reader need no more work. A reader in the service reads text and record files, and a sandboxed decoder reads PDF, Word, PowerPoint and HTML. After a good read the packer cuts the document into passages within the token limit, and one transaction writes the passages, the stored document and the file&#x27;s record; a failed read is recorded the same way, without packing. The file is then indexed, left out for a reason in the file itself, or tried again later while its last good passages stay searchable." width="914">
</picture>

An edit, a sweep, a build or `daecore sync` marks an eligible file as due. When
its turn comes, Daecore looks at the file as it is then, so a late notice about a
file that has since been recreated reads the new file. It reads the bytes once,
fingerprinting them as they are read. Bytes already indexed under the same
reader need no more work.

A reader in the service reads Markdown, the other markup formats, plain text and
record files such as CSV and JSON. A decoder reads PDF, Word, PowerPoint and HTML
in a sandboxed process of its own. Both return one document: its text, units,
outline and written links. After a good read, the packer cuts the document into
passages within the models' token limit, new passages are embedded, and one
transaction writes the passages, the stored document and the file's record. A
failed read is recorded the same way, without packing.

That record holds the outcome. An indexed file's passages are searchable. A
reason in the file itself, such as a PDF with no text layer, leaves the file
out. A failure of the moment, such as a file that keeps changing while it is
read, is tried again later, while the file's last good passages stay searchable.

## Workspace identity comes first

Each registered workspace has an identity tied to its root folder. A build or a
file update first works out that workspace's sources and rules, then touches
only its own rows in the shared index. The identity is part of every document
and passage identity, so two workspaces with a file at the same relative path
never overwrite each other. Removing or moving a workspace also changes which
queued file events may still act on it; a late notification cannot bring back
the old registration.

Workspaces scope documents only. Saved memories and connected agent memory are
shared across the installation, even when they record the workspace they came
from. Registration and settings have different jobs: the registry says where a
workspace is, and [settings](../configuring.md#workspace-sources-and-discovery)
say what to read there. Agent memory needs its own consent; registering a
workspace gives it only for Claude Code's memory of that project.

## Declared sources and discovery take different routes

A declared source is your explicit selection: one file, or one folder with the
`files` lines that choose what it takes, plus reader options. Discovery takes
the eligible files no declaration selects. The two routes follow different
rules:

| | Declared source | Discovery |
|---|---|---|
| What selects a file | The source's own `files` lines | The [eligibility rules](discovery.md#what-makes-a-file-eligible) |
| Ignore rules | Do not apply | The repository's ignore files, then the installation and workspace patterns |
| Formats | Any file; one in no listed format is read as prose | Markdown, reStructuredText, AsciiDoc, Org, PDF, Word and PowerPoint |
| [Unreadable-token rule](discovery.md#files-made-of-unreadable-tokens) | Does not apply | Applies to text documents |
| Filesystem safety boundaries | Apply | Apply |

These differences are why moving a pattern between a source's `files` and the
ignore settings can change what is read. Plain `.txt` files, logs, HTML, CSV,
JSON, JSONL and NDJSON are read only from a declared source. A format having a
reader does not make its files eligible for discovery: the
[shared format policy](https://github.com/tuan-hg/daecore/blob/main/src/daecore/document_formats.py)
keeps copied text corpora, run logs, structured datasets and other machine
output out of ordinary search merely because Daecore can read them.

Every pattern list in `daecore.toml` is matched like `.gitignore` lines by one
[matcher](https://github.com/tuan-hg/daecore/blob/main/src/daecore/ignore_policy.py):
ignore patterns from the workspace root, and a source's `files` from its folder.
A source's [walk](https://github.com/tuan-hg/daecore/blob/main/src/daecore/eligibility/declared.py)
enters only the folders a `files` line can reach. When two declarations select
the same file, the first one owns it, so keep overlapping sources deliberate.
The [configuration guide](../configuring.md) describes the pattern rules.

## Walking is bounded and reports completeness

Discovery and declared folders share one
[filesystem walker](https://github.com/tuan-hg/daecore/blob/main/src/daecore/filesystem_walk.py).
It keeps each file's path stable across platform path forms and checks that a
path really resolves inside the workspace, so a link cannot become an indirect
way to read another folder. It never enters version-control metadata or
Daecore's own workspace state, and no `!` pattern can bring them back.

A walk accepts at most 1,000,000 files and 500,000 folders, and records whether
it finished and why any path could not be inspected. Reaching a limit or losing
access is not the same as finding no files, so an unfinished walk cannot
publish a complete replacement and the current index keeps serving. This stops
a scan that ended early from deleting searchable material it never reached.

A file is proven gone only when its folder was listed and no longer holds it. A
folder that exists but cannot be listed proves nothing: its files keep their
records and passages, and `daecore sources` warns once that has lasted 24 hours.

## The build reads each file once

Every route reads a file the same way: a build, a single-file update and
`daecore sync`. The [file reader](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/file_ingest.py)
copies the file to a private place while checking it. Its reader reads that
copy, not a later version fetched by name, and the file's record keeps the
fingerprint of the bytes that were read.

PDF, Word, PowerPoint and HTML files go to the decoder:

- During a build, a sweep or a check that reads a workspace's documents, one
  decoder reads up to 32 PDF, HTML, DOCX or PPTX documents from that workspace
  and exits when the run ends. An isolated edit starts its own decoder.
- Each request has a 30-second deadline, and the decoder has a 512 MiB
  allocation limit.
- The service checks the captured bytes and sends them with their format and a
  request number over a pipe. The decoder returns the numbered result through
  another pipe, and the service checks its length and contents before using it.
- Within a run, the service can reuse its last checked reply for identical
  bytes, format and reader settings. Each file still keeps its own path and
  passages.

Edits never stop a build:

- A file saved while it is read is read once more. One that keeps changing
  keeps its last good passages and waits for a later turn.
- An approval from `daecore add` or setup fixes which files and rules the build
  takes, not their bytes, so a file edited after the approval is indexed as it
  is then.
- Before it publishes, a build looks at the workspace again. What it could not
  settle, such as a file still changing, a file another program holds open or a
  folder it could not list, is recorded as work the new index owes, and a sweep
  settles it afterwards.
- When the service starts watching a newly added workspace, it replays any edit
  made before that watch existed, as it does for every workspace when it starts.

The [publication path](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/build/ledger_publication.py)
refuses a build made from an index that is no longer served. It records each
step of the hand-over, so an interrupted publication is completed instead of
being taken for a finished one.

## Each format has its own reader

A file's suffix chooses its
[reader](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/readers.py):
Markdown, the other markup formats, plain text, CSV, JSON, JSON Lines and logs
each have one. Nothing guesses a file's shape from its contents, so a dated log
and an ordinary note are each read by the rules of their own format. Markdown
receives structural parsing; reStructuredText, AsciiDoc and Org keep their
headings and literal blocks, without the directives and macros a full
language-specific renderer would expand. [Document formats](../reference/document-formats.md)
lists what each reader extracts and its limits.

A reader returns one document:

- its text, in ordered units such as headings, paragraphs, table rows and
  records, each knowing where it sits in the file;
- the outline and the written links;
- an account of anything it left out or repaired, with the input's identity
  and outcome.

Record readers keep every value with its key or pointer. A CSV row whose width
differs from its header's is kept with a note, and a JSON Lines line that is not
an object is counted rather than dropped silently. Empty, unreadable, malformed
and parsed files are told apart, and some of these are returned outcomes rather
than errors, so zero passages alone cannot prove that reading succeeded.

The [decoder](https://github.com/tuan-hg/daecore/blob/main/src/daecore/document_extraction/worker.py)
returns the same kind of document for PDF, Word, PowerPoint and HTML: literal
text in units, the outline, the written links and what it left out.

- PDF pages and PowerPoint slides take generated headings, and the links on a
  PDF page or a slide shape are listed on a generated line. Word and HTML keep
  their own headings.
- Every unit keeps its page, slide or source-block location.
- The stored document records where the generated lines lie, so a quote never
  binds to them, whether it cites a passage, a heading or the whole file. The
  ` | ` the decoder writes between table cells can be quoted, so a table row can
  be quoted whole.
- Nothing in the text is markup, so authored punctuation cannot create a
  heading or a link.

The [service](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/native/check.py)
checks every field of the decoder's result against one fixed form, with bounded
counts and sizes, before using any of it, and refuses a result outside it. The
original bytes and their identity stay separate from the text made from them. No
remote resource, macro or script is run.

PDFium reads PDFs with its built-in substitute fonts and keeps repeated page
lines. If it rebuilds the cross-reference table to find the document's objects,
the reader records a recovery note. HTML keeps its own parser's recovery notes.
Daecore opens Word and PowerPoint files itself, and needs only the parts that
hold their text. The text of every format loses its soft hyphens and word-join
markers, so a search finds the whole word.

## Parsing has explicit resource limits

The [input budget](https://github.com/tuan-hg/daecore/blob/main/src/daecore/input_budget.py)
bounds a reader's allocation, work, output, object counts and elapsed time, and
the packer works within the same file's budget. Capture has a separate budget,
JSON input has an additional size limit, and record readers pay for the records
they build.

- A file over its own limit is left out as unsupported, with the exact limit
  recorded, rather than published as a truncated replacement.
- A file over its input size is identified by its size and never read.
- Running out of a budget the whole run shares, such as capture, stops the
  build and keeps the previous index.

These limits bound processing; they are not advice to trim important evidence
from a file. Reading also records outcomes that were not clean: a record reader
can report malformed or skipped records while keeping the valid ones. When
content seems to be missing, read each file's result through
[`daecore sources`](../reference/cli.md#daecore-sources) rather than taking an
overall passage count as proof that every selected file contributed all of its
text.

## A failure costs only what it belongs to

Each failure is classified where it happens, by what it says something about, so
one file's fault never costs another file its place in the index:

| Belongs to | Examples | What happens |
|---|---|---|
| The file | Over a size, page or slide limit; encrypted; no text layer; malformed beyond repair; almost entirely unreadable tokens | Left out with the exact reason, and its passages removed. The same bytes are not read again until the reader changes. |
| The moment | Changed twice during the read; held open by another program; the decoder's time or memory limit; a decoder crash; the embedding model refusing this file's text | An attempt is recorded and the last good passages stay. The file is read again after waits that double from 15 minutes up to a day. |
| The system | The decoder's sandbox cannot be confirmed on this system | No document is decoded, earlier passages stay, and Doctor reports the cause. |
| The operation | Too little disk; the index cannot be written; the embedding model itself failing | The build or update stops and reports. Files already committed stay. |

A crash proves something about a file only in a fresh decoder. A document that
crashes a decoder which has already read others is tried again in a new one, and
two crashes of fresh decoders on the same bytes leave the file out. A decoder
that stops at its memory limit counts as that limit, a failure of the moment.

## Each file has one state

The index keeps one record per file beside the search data: whether the file was
indexed or left out and why, and what it still waits for. Each file is in exactly
one state:

| State | When | Search returns |
|---|---|---|
| Indexed | The last read succeeded | The current text |
| Out of date | A later read failed and waits to be tried again | The last good text |
| Not indexed yet | The file is new and waiting its turn, or its first reads failed | Nothing |
| Left out | A reason in the file itself | Nothing |
| Ignored | A rule excludes it, so it has no record | Nothing |

The states answer different questions: a file can be eligible but unreadable,
read but empty, or indexed in an index that still owes a sweep.
`daecore sources`, `daecore status` and Doctor show them. Compare that evidence
with the selected workspace and the live file before concluding that a missing
result is a ranking failure.

## Sections and passages have different jobs

The [packer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/packer.py)
cuts a document along its sections. Each passage opens with a short frame, the
file's title and the headings above it, followed by whole units of the document,
and records where each of its own characters lies in the file. Record passages
keep their row, record or line label. The frame is recorded separately, so
display and citation know which characters are context and which are the file's
own words.

Every passage is counted with the models' tokenizers, template included, and
must fit their limit. The index records the packing and embedding contract it
was built with. A file update under a different contract is refused and calls
for a rebuild, so one index never mixes incompatible passage layouts or vectors.
[How chunking works](chunking.md) explains each step, each method and the
alternatives left out.

## A document is more than its passages

For each file that contributes passages, the
[document builder](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/document_projection.py)
creates one indexed document bound to the same input hash and text as those
passages. Every build route shares it. Normalized text and UTF-8 byte positions
keep the stored text, outline, links and citation spans in agreement, including
when the original file has a byte-order mark or Windows line endings.

The [outline parser](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/outline.py)
recognizes Markdown headings and explicit anchors, but not lines inside fenced
code or front matter. It keeps deep headings and duplicate anchors whatever the
passage cuts, so a long section can produce several passages while remaining one
outline section. A heading inside a quote or a list adds an anchor to its
section instead of a top-level entry. A plain-text document has one whole-file
entry rather than invented headings.

A decoded document stores its extraction details beside its text, so inspection
can name the original PDF, HTML, Word or PowerPoint file and the location of
each part without presenting the decoded text as the original. An edit to the
source replaces the decoded text; earlier versions belong to the source's own
history.

An agent without file access can pass a returned `doc_` id to `inspect` to read
that indexed file or heading as text:

- Each MCP page stays within 24,000 rendered UTF-8 bytes. Join the pages'
  `content` in `offset_chars` order, and pass each reply's `cursor` to read the
  next page.
- `original_chars` gives the selected text's full length, and `shortened` marks
  a fragment.
- The cursor is tied to the indexed text it started on. If that text changes,
  start again rather than joining fragments of two versions.

The command line prints the same text whole. Either way it is the indexed text,
never a read of an arbitrary path or a fresh extraction of the live file. A
records file such as CSV, JSON or a log has no headings, so its `doc_` id reads
all the record text the index kept, in order and a blank line apart, as `browse`
shows it with `full_text`. Exact reads still check that the workspace is
available and that import consent holds.

## Written links are evidence, not filesystem instructions

The [link extractor](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/links.py)
records explicit Markdown, HTML and wiki links, plus supported path mentions,
with their written form and position. Images and links inside code blocks do
not become ordinary outgoing links. Paths found in plain prose are stored but
not yet followed or counted, so naming a file near a paragraph does not create
a link to walk.

The decoder carries [supported hyperlinks and anchors](../reference/document-formats.md#links-and-source-identifiers)
into the same graph, recorded against the original file. A link to
another PDF page or PowerPoint slide resolves to its indexed section.
Unsupported actions are reported as omissions and never run.

The [resolver](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/resolution.py)
matches a link only against the indexed documents the reader can see and the
selected workspace roots; it never inspects arbitrary paths. Relative paths,
wiki names, folder pages and heading fragments each have their own matching
rules. An ambiguous target stays ambiguous, an unavailable one stays
unavailable, and a web link stays external. A target indexed later can become
resolvable without the source's stored link changing.

## Citations preserve what was cited

An absolute citation path must match the indexed path within the workspace.
If a directory is wrong, Daecore won't substitute a file with the same name.
A relative path can be just the end of the indexed path or the filename. If it
names the wrong folder, Daecore can still find a text file by its name, because
the citation has to quote that file. It won't do that for a records file such as
JSON or CSV cited without a quote.
Use `explore_link` to find a document by filename before citing it.
From an unregistered Git worktree, cite the indexed document by ID or give
its absolute path in a registered checkout. Two branches can share a heading
while giving different instructions under it.

A [document locator](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/locators.py)
records what a citation pointed at when it was made: the document and path, the
heading context, the quoted text, and fingerprints of the file and the cited
region. It is not rewritten after each edit.

- **After a heading is renamed,** matching the words beneath it can still find
  the support. The exact-text fingerprints then tell unchanged support from
  changed surroundings or missing text.
- **In a PDF, Word or PowerPoint file,** a heading's fingerprints also cover
  which of its lines the decoder wrote, so words that move between the author's
  text and the decoder's lines count as a change.
- **After a file moves,** the whole-file fingerprint, which stays the digest of
  the text, still finds it.

A citation of a document, a passage or an imported memory must quote the words
its claim rests on, and one without a quote is refused: a citation of a whole
section or file would be flagged by any later edit to it. A records file, which
keeps no text to quote, is cited whole. A passage that holds only lines the
decoder wrote, such as a page heading, has no words to quote, so the agent cites
its file or a heading instead. A citation saved without a quote only points at
its file or heading: an edit there does not flag it, and it cannot be renewed
until it is edited to quote the words.

Quote matching tolerates differences in whitespace and line endings. The words
must still identify one span; an ambiguous match is refused with the matching
locations, so the agent can choose more distinctive surrounding words. The
stored binding remains the evidence of what was cited, including when a memory
correction carries the citation to its replacement.

The resulting `current`, `changed` or `gone` status describes the indexed
evidence, not the truth of the saved claim, and the original file may have
changed again since indexing. Because a citation is judged by its quoted words,
the text right beside them and the headings above them, an edit elsewhere in
the file leaves it `current`, while an edit to those words or their
surroundings flags it. When the words are gone, the reader looks where they
stood: whatever now stands between the text stored on either side of them
replaced them, so the citation reads `changed` and shows both wordings. When
nothing stands there, or its surroundings were rewritten as well, it reads
`gone`. The index keeps only the stricter answer, whether the words still stand,
so this needs no rebuild. This is why keeping both document structure and passage
identity matters beyond ranking search results.

Saved memory belongs to the whole installation, so every view checks a memory's
evidence in any enabled workspace, whichever workspaces the request searches. A
link walk still opens only the workspaces it was asked for, and counts evidence
elsewhere as an outside reference.

### A source file judges its own quote

Source code and other files the index keeps no text of, such as `package.json`,
are cited by their path and the words the claim rests on. A memory that says the
upload client retries three times can quote `MAX_RETRIES = 3` from
`src/client.py`. Each reply that shows the memory looks for the words in the file
as it is now:

- **They stand anywhere in the file:** the citation is `current`, whatever
  changed around them. Words match whole, so `3` is never found in `30`.
- **Other words stand in their place:** it is `changed` and shows both wordings.
  The text stored on either side of the quote finds the place.
- **Nothing stands there:** it is `gone`.
- **The file is missing:** it `moved` when exactly one other file of that name
  holds the words, among the files the last background scan listed. Otherwise it
  is `gone`.

The saved citation alone decides who judges it, so indexing a data file later
changes nothing. A quote from Markdown, plain text, HTML, PDF, Word or PowerPoint
always belongs to the index, so such a file cannot be quoted until it is indexed.

Daecore [opens a file](https://github.com/tuan-hg/daecore/blob/main/src/daecore/workspace/files.py)
only inside an enabled workspace, and only when that workspace's ignore rules
admit it. It never opens `.env` files or files over 1 MiB. A citation of a file
it may not open reads `unresolved`. A file gets half a second to answer. One that
does not, such as a file on a network drive that is asleep, leaves its citation
unjudged, never `gone`, and no other reply waits for that workspace until the
drive answers. A drive that answers slowly holds one reply for about a second;
the citations it did not get to wait for a later one. While `daecore.toml` is
invalid no such file is opened, since that file holds the ignore rules.

## Following one edited guide

Suppose you edit the publishing guide of a registered static-site project:

1. The [watcher](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/watch/intake.py)
   routes the notification to its workspace, filters out irrelevant events and
   queues the path. Before doing the work, it checks again that the workspace is
   still registered, enabled and available.
2. The file is judged by the rules the served index applied. After a rules
   change, its update waits until those rules are applied, rather than running
   under rules the index does not hold yet.
3. The [mutation owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/watch/corpus_mutation.py)
   runs the update in turn with index publication. Unchanged content needs no
   parsing or writing. Changed bytes are read into a document, and new passages
   are embedded before the database write begins. Removing a file or keeping
   unchanged content does not need the embedding model.
4. The file and all its passages get one date, worked out once per file as the
   [settings page](../configuring.md#workspace-sources-and-discovery) describes,
   with one Git state shared by the build. A front-matter `type:` field has no
   special meaning; text kept in a passage is ordinary source text.

## The file update commits together

The [file updater](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/file_ingest.py)
writes the passage changes, the stored document, the filtering data and the
file's ledger record in one database transaction. If anything fails inside it,
the rollback keeps the file's previous searchable state: an error after writing
the new document can never leave its outline describing new text while the old
passages are still served. A failure that belongs to the file, such as the
embedding model rejecting its text, then records a failed attempt to try again
later, and the update moves on to the next file. A failure of the index, the
disk or the embedding model itself stops the update.

A deleted file removes only that path's document and passages in its workspace,
after the checks that prove it gone. Saved memories that cited the file stay,
and their citation status changes in the same transaction, without the claim
being rewritten. Removing the file's passages from the history of returned
results is handed to the memory store as durable work, so a busy memory store
never undoes a finished document update.

## Backpressure is visible work

The watcher's queues have a fixed capacity, merge repeated events and tell
temporary contention from failure. Ordinary publication or resource pressure
can delay a path without using up the retry budget of a failed update. Repeated
failures escalate to recovering the whole workspace, and paths that cannot
settle are recorded across restarts. A running watcher is therefore not a
promise that every notification is already searchable.

Three things catch up beyond the live stream of file events:

- **Startup.** The service looks at every workspace when it starts.
- **Sweeps.** A sweep runs after lost events, and every 15 minutes or a hundred
  times as long as the last sweep took, whichever is longer. It compares each
  file's size, modified time and identity with its record and marks what
  differs. Before a scheduled sweep, an already queued read gets its turn.
- **`daecore sync`.** It fingerprints every file, so it also finds an edit that
  kept the size, modified time and identity unchanged.

A file whose content is not on this device, such as a cloud placeholder, is
never read, because reading it would download it.

A sweep releases the index writer while it lists and compares files, and spills
a large listing to encrypted temporary storage; an approval before the runtime
exists keeps its listing in memory. If an edit needs the writer during a long
batch of marks, the sweep rolls its marks back and tries again.

The [queue owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/watch/queues.py)
keeps blocked work visible instead of growing an unlimited backlog in memory. A
change of model or passage contract needs an explicit full refresh; retrying one
file cannot repair it. Use the reported action and the
[indexing troubleshooting guidance](../troubleshooting.md) to tell pending work
from a completed rebuild. Resource limits can also delay a background rebuild
while the existing, possibly stale index keeps serving.

## Settings changes are another input

The [configuration observer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/config_observer.py)
waits until the settings file stops changing, parses and validates it, and
secures the accepted copy before queuing work. A valid intermediate save can
still be accepted; editors that save atomically never expose one. Invalid
settings never become the accepted configuration. A source or ignore change is
applied in place: each affected workspace's file records are brought to the new
rules without rebuilding the index. Other settings wait for setup or a service
restart, as the [settings page](../configuring.md) specifies.

Every indexed document counts as current: to keep a document out of search,
ignore it. When an agent walks links from a decoded document, each item carries
its `source_document` details and the document's recorded state. For source
structure that retrieves well, see
[writing retrievable documents](../usage.md#writing-retrievable-documents); for
how the resulting files and pointers are protected, continue with
[storage and recovery](storage.md).

[Documentation index](../README.md) · [How discovery chooses files](discovery.md)
