# Documents and indexing

This page follows a file from your folder into search. Daecore finds the file, reads it
into a document, cuts the document into passages and makes them searchable. If a step
fails, search usually keeps the file's last good text and tries again later.

For the commands, see [Everyday use](../usage.md) and
[Adding project documents](../project-documents.md).
[How discovery chooses files](discovery.md) covers which files are taken.

**On this page:** [The path](#the-path-of-one-file) · [Sources](#declared-sources-and-discovery-take-different-routes) · [Reading](#the-build-reads-each-file-once) · [Failures](#a-failure-costs-only-what-it-belongs-to) · [File states](#each-file-has-one-state) · [Passages and documents](#sections-and-passages-have-different-jobs) · [Links and citations](#written-links-are-evidence-not-filesystem-instructions) · [Staying current](#following-one-edited-guide)

## The path of one file

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/ingest-dark.svg">
  <img src="../../assets/diagrams/ingest-light.svg" alt="The path of one file into the index. An edit, a sweep, a build or daecore sync marks an eligible file due, and its bytes are read once and fingerprinted; bytes already indexed under the same reader need no more work. A reader in the service reads text and record files, and a sandboxed decoder reads PDF, Word, PowerPoint and HTML. After a good read the packer cuts the document into passages within the token limit, and one transaction writes the passages, the stored document and the file&#x27;s record; a failed read is recorded the same way, without packing. The file is then indexed, left out for a reason in the file itself, or tried again later while its last good passages stay searchable." width="914">
</picture>

1. **Due.** An edit, a sweep, a build or `daecore sync` marks the file as due. Daecore
   looks at the file as it is when its turn comes, so a late notice about an old version
   does no harm.
2. **Read.** Daecore reads the bytes once and takes their fingerprint. If those bytes are
   already indexed with the same reader, the work ends here.
3. **Turned into a document.** A reader in the service handles Markdown, other markup,
   plain text and record files such as CSV and JSON. A decoder handles PDF, Word,
   PowerPoint and HTML in a sandboxed process of its own. Both return the text, its
   units, the outline and the written links.
4. **Cut into passages.** The packer cuts the document into passages that fit the models'
   token limit, and new passages are embedded.
5. **Stored.** One transaction writes the passages, the document and the file's record.

The record holds the outcome:

- **Indexed:** the passages are searchable.
- **Left out:** the reason lies in the file, such as a PDF with no text layer.
- **Tried again later:** the reason will pass, such as a file that keeps changing while
  it is read. Its last good passages stay searchable.

## Workspace identity comes first

A workspace has an identity tied to its root folder, and every document and passage
carries it. So two workspaces can each have a `README.md` without overwriting each
other, and an update touches only its own workspace. After you remove or move a
workspace, a late notice about one of its files can't bring the old one back.

A workspace limits only documents. Saved memory and connected agent memory belong to the
whole installation, even when they record where they came from.

Three things decide what is read:

| What | Decides |
|---|---|
| The list of workspaces | Where a workspace is |
| The [settings](../configuring.md#workspace-sources-and-discovery) | Which files to read there |
| Your consent | Which agent memory is read. Adding a workspace gives it only for Claude Code's memory of that project |

## Declared sources and discovery take different routes

Files reach the index in two ways. You can *declare* a source: one file, or one folder
with `files` lines that choose what it takes. *Discovery* takes the eligible files that
no declaration selects.

| | Declared source | Discovery |
|---|---|---|
| What selects a file | The source's own `files` lines | The [eligibility rules](discovery.md#what-makes-a-file-eligible) |
| Ignore rules | Do not apply | The repository's ignore files, then the installation and workspace patterns |
| Formats | Any file; one in no listed format is read as prose | Those marked *Automatic* in [Document formats](../reference/document-formats.md#supported-inputs) |
| [Unreadable-token rule](discovery.md#files-made-of-unreadable-tokens) | Does not apply | Applies to text documents |
| Filesystem safety boundaries | Apply | Apply |

So moving a pattern between a source's `files` and the ignore settings can change what is
read.

**Some formats need a declaration.** Plain `.txt` files, logs, HTML, CSV, JSON, JSONL and
NDJSON are read only from a declared source. Daecore can read them, but the
[format policy](https://github.com/tuan-hg/daecore/blob/main/src/daecore/document_formats.py)
keeps run logs, datasets, copied text and other machine output out of search until you
ask for them.

**Patterns** in `daecore.toml` work like `.gitignore` lines. Ignore patterns start at the
workspace root, and a source's `files` at its folder. If two declarations select the same
file, the first one owns it. [Settings](../configuring.md) describes the pattern rules.

One [matcher](https://github.com/tuan-hg/daecore/blob/main/src/daecore/ignore_policy.py)
reads every pattern list. For a declared folder, Daecore
[walks](https://github.com/tuan-hg/daecore/blob/main/src/daecore/eligibility/declared.py)
only the subfolders that a `files` line can reach.

## Walking is bounded and reports completeness

To find files, Daecore walks through the folders of a workspace. The
[walker](https://github.com/tuan-hg/daecore/blob/main/src/daecore/filesystem_walk.py)
follows three rules:

- **It stays inside.** A link that leads out of the workspace is not a way to read
  another folder. Version-control data and Daecore's own workspace state are never
  entered, and no `!` pattern can bring them back.
- **It knows when it isn't finished.** A walk accepts at most 1,000,000 files and 500,000
  folders, and records any path it could not look at. An unfinished walk never replaces
  the index, so files it didn't reach stay searchable.
- **It proves that a file is gone.** A file counts as deleted only when its folder was
  listed and no longer holds it. The files of a folder that can't be listed keep their
  records and passages, and `daecore sources` warns once that has lasted 24 hours.

## The build reads each file once

A build, an update of one file and `daecore sync` all read a file the same way. The
[file reader](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/file_ingest.py)
makes a private copy, checks it, and reads that copy. The file's record keeps the
fingerprint of exactly those bytes.

PDF, Word, PowerPoint and HTML files go to the decoder:

- During a build, a sweep or a check that reads a workspace's documents, one decoder
  reads up to 32 PDF, HTML, DOCX or PPTX documents from that workspace and exits when the
  run ends. An isolated edit starts its own decoder.
- Each request has a 30-second deadline, and the decoder has a 512 MiB allocation limit.
- The service sends the checked bytes, their format and a request number through a pipe.
  The decoder answers through another, and the service checks the length and contents of
  the answer before it uses it.
- Within a run, the service can reuse an answer for identical bytes, format and reader
  settings. Each file still keeps its own path and passages.

**You can keep working during a build:**

- A file saved while it is read is read once more. One that keeps changing keeps its last
  good passages and waits for a later turn.
- When you approve files in `daecore add` or setup, you approve which files and rules
  apply. A file that you edit afterwards is indexed as it is then.
- A folder that you add to an existing index goes straight into it, one finished file at a
  time. Other builds prepare a copy and switch to it when it is complete.
- Before a build publishes, it looks at the workspace again. What it could not settle,
  such as a file that another program holds open, is noted, and a sweep settles it
  afterwards.
- When the service starts to watch a workspace, it also takes in edits made just before.

The [last step](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/build/ledger_publication.py)
refuses a build that started from an index no longer in use. It records each part of the
switch, so an interrupted one is completed and not mistaken for a finished one.

## Each format has its own reader

The file's suffix chooses the
[reader](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/readers.py).
Daecore doesn't guess from the contents, so a log and an ordinary note are each read by
the rules of their own format. [Document formats](../reference/document-formats.md) lists
what each reader takes out and its limits.

A reader returns one document:

- its text, in units such as headings, paragraphs, table rows and records, each with its
  place in the file;
- the outline and the written links;
- a note of anything it left out or repaired.

**Text formats.** Markdown is parsed for its structure. reStructuredText, AsciiDoc and
Org keep their headings and literal blocks, but directives and macros aren't expanded.

**Record files.** Every value stays with its key or pointer. A CSV row that is wider or
narrower than its header is kept with a note, and a JSON Lines line that is not an object
is counted.

**PDF, Word, PowerPoint and HTML.** The
[decoder](https://github.com/tuan-hg/daecore/blob/main/src/daecore/document_extraction/worker.py)
returns the same kind of document, with the page, slide or block each unit came from.

- PDF pages and PowerPoint slides get generated headings, and the links on a PDF page or
  a slide shape are listed on a generated line. Word and HTML keep their own headings.
- A quote can never rest on a generated line, because the document records where those
  lie. The ` | ` between table cells can be quoted, so a table row can be quoted whole.
- Nothing in the text is treated as markup, so punctuation can't create a heading or a
  link.
- PDFs are read by PDFium with its built-in substitute fonts, and repeated page lines
  stay. A PDF whose object table had to be rebuilt carries a note, and HTML keeps the
  notes of its own parser.
- Daecore opens Word and PowerPoint files itself and needs only the parts that hold their
  text.

The [service](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/native/check.py)
checks every field of the decoder's answer against one fixed form before it uses any of
it. No remote resource, macro or script is run.

In every format, soft hyphens and word-join markers are removed, so that a search finds
the whole word.

**No passages doesn't always mean failure.** An empty, an unreadable and a malformed file
are told apart, so look at the file's state and not only at its passages.

## Parsing has explicit resource limits

A damaged or enormous file must not stop everything else. So each file has a
[budget](https://github.com/tuan-hg/daecore/blob/main/src/daecore/input_budget.py) of
memory, work, output, objects and time, which the reader and the packer share.

- A file over its own limit is left out, with the exact limit recorded. Daecore never
  indexes half a file as if it were whole.
- A file over its input size is recognized by its size and never read.
- Making the private copies has a budget of its own for the whole run. If that runs out,
  the build stops and the previous index stays.

JSON input has an extra size limit, and record readers pay for the records they build.

A read can also succeed with remarks, such as a record file with a few malformed
records, whose valid ones are kept. If content seems to be missing, look at each file
with [`daecore sources`](../reference/cli.md#daecore-sources).

## A failure costs only what it belongs to

One file's fault never costs another file its place in the index. Daecore sorts each
failure by its cause:

| Belongs to | Examples | What happens |
|---|---|---|
| The file | Over a size, page or slide limit; encrypted; no text layer; malformed beyond repair; almost entirely unreadable tokens | Left out with the exact reason, and its passages removed. The same bytes are not read again until the reader changes. |
| The moment | Changed twice during the read; held open by another program; the decoder's time or memory limit; a decoder crash; the embedding model refusing this file's text | An attempt is recorded and the last good passages stay. The file is read again after waits that double from 15 minutes up to a day. |
| The system | The decoder's sandbox cannot be confirmed on this system | No document is decoded, earlier passages stay, and Doctor reports the cause. |
| The operation | Too little disk; the index cannot be written; the embedding model itself failing | The build or update stops and reports. Files already committed stay. |

**When the decoder crashes,** the file isn't blamed at once, because an earlier document
may have caused it. Daecore tries the file again in a new decoder, and two crashes of
fresh decoders on the same bytes leave the file out. A decoder that stops at its memory
limit counts as a failure of the moment.

## Each file has one state

The index keeps a record for each file: whether it was indexed, or left out and why, and
what it still waits for.

| State | When | Search returns |
|---|---|---|
| Indexed | The last read succeeded | The current text |
| Out of date | A later read failed and waits to be tried again | The last good text |
| Not indexed yet | The file is new and waiting its turn, or its first reads failed | Nothing |
| Left out | A reason in the file itself | Nothing |
| Ignored | A rule excludes it, so it has no record | Nothing |

`daecore sources`, `daecore status` and Doctor show these states. If a result is missing,
check the file's state, the workspace that was searched and the file itself before you
blame the ranking.

## Sections and passages have different jobs

Search ranks *passages*, short pieces that fit the models. Sections show where a passage
belongs.

The [packer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/packer.py)
cuts a document along its sections. Each passage starts with a short frame, the file's
title and the headings above it, and then holds whole units of the document. Record
passages keep their row, record or line label. Daecore remembers which characters are the
frame and which are the file's own words, so a citation can only quote the file.

Every passage must fit the models' token limit, counted with their own tokenizers. The
index records how it was cut and embedded. An update made in another way is refused and
asks for a rebuild, so one index never mixes the two.

[How chunking works](chunking.md) explains each step and the alternatives left out.

## A document is more than its passages

Beside the passages, the index keeps each file as one whole document with its outline and
links. The
[document builder](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/document_projection.py)
makes it from the same bytes and text as the passages. Text, outline, links and citations
use the same positions, also when the file has Windows line endings or a byte-order mark.

**The outline.** The
[outline parser](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/outline.py)
recognizes Markdown headings and explicit anchors, but not lines inside fenced code or
front matter. A long section stays one entry even when it is cut into several passages. A
heading inside a quote or a list adds an anchor to its section. A plain-text file has one
entry for the whole file.

**Decoded files.** The document stores how a PDF, HTML, Word or PowerPoint file was
decoded, so inspection names the original file and the place of each part. An edit of the
file replaces the decoded text. Earlier versions belong to the file's own history.

### Reading a document through Daecore

An agent without access to your files can pass a `doc_` ID to `inspect` and read that file
or heading as text.

- Each MCP page stays within 24,000 rendered UTF-8 bytes. Join the pages' `content` in
  `offset_chars` order, and pass each reply's `cursor` to read the next page.
- `original_chars` gives the full length of the selected text, and `shortened` marks a
  fragment.
- If the indexed text changes between two pages, the cursor stops working. Start again,
  so that you don't join two versions.

The command line prints the same text whole. For a record file, which has no headings, the
ID reads all its record text in order, a blank line apart, as `browse` shows it with
`full_text`.

This is always the indexed text, not the live file. The workspace must be available, or,
for agent memory, its source still connected.

## Written links are evidence, not filesystem instructions

Agents can follow the links in your documents. A link leads only to documents that are
indexed and that the request may see, and never opens another path on your disk.

**What counts as a link.** The
[link extractor](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/links.py)
records Markdown, HTML and wiki links with their written form and position. Images and
links inside code blocks don't count. Paths that plain text only mentions are stored, but
not followed or counted.

**In decoded files,** [supported links and anchors](../reference/document-formats.md#links-and-source-identifiers)
join the same network. A link to another PDF page or slide leads to its indexed section.
Unsupported actions are listed as left out and never run.

**Where a link leads.** The
[resolver](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/resolution.py)
has its own rules for relative paths, wiki names, folder pages and heading fragments. An
ambiguous target stays ambiguous, and a web link stays external. If the target is indexed
later, the link starts to work without any change to the document.

## Citations preserve what was cited

A memory can cite the words in a document that it rests on. When those words change,
Daecore flags the memory. For that, it keeps a
[locator](https://github.com/tuan-hg/daecore/blob/main/src/daecore/documents/locators.py)
from the moment of citing: the document and path, the headings, the quoted words, and
fingerprints of the file and the cited part. Later edits don't rewrite it.

### Making a citation

A citation of a document, a passage or agent memory must quote the words its claim
rests on. Without a quote it is refused, because a citation of a whole file would be
flagged by any edit. There are two exceptions:

- A record file is cited whole, because the index keeps no text of it to quote.
- A passage with only generated lines, such as a page heading, has nothing to quote. The
  agent cites its file or a heading.

Differences in spaces and line endings don't matter. The quote must match exactly one
place. If it matches several, or none, the citation is refused, and the reply names every
citation at fault. A new memory is saved without it. A correction or a change of citations
is refused whole instead, since there a shorter list could replace evidence the memory
already has.

For a repeated quote, the reply also offers whole citations to copy, one for each place
that can be told apart. If a guide says "Press Go." under both Step 1 and Step 2, the
choices are `docs/guide.md#Step 1` and `docs/guide.md#Step 2`. Where no heading holds one
copy alone, as in source code, a choice quotes the lines around it. Daecore first tries
each choice the way the agent will send it, and leaves out any that would be refused. The
agent picks the place its claim rests on.

**Which path to use:**

- An absolute path must match the indexed path. If a folder in it is wrong, Daecore
  doesn't take another file with the same name.
- A relative path can be just the end of the path, or the filename. If it names the wrong
  folder, Daecore can still find a text file by its name, because the quote proves which
  file is meant. That doesn't work for a record file cited without a quote.
- `explore_link` finds a document by filename before you cite it.
- From a Git worktree that you haven't added, cite the document by its ID or by its
  absolute path in a checkout that you added, because two branches can say different things
  under the same heading. A relative path there refuses the whole write, even a new memory.

### What the status means

| Status | The quoted words |
|---|---|
| `current` | Still stand, and so do the words right beside them and the headings above |
| `changed` | Were edited, or their surroundings were. The reply shows both wordings when other words stand in their place |
| `gone` | Are no longer there, and nothing recognizable replaced them |

An edit elsewhere in the file leaves the citation `current`. The status describes the
indexed text. It doesn't say whether the memory is true, and the live file may have
changed again.

- **A renamed heading:** the words beneath it can still find the place.
- **A moved file:** the fingerprint of the whole text still finds it.
- **PDF, Word and PowerPoint:** words that move between the author's text and a generated
  line count as a change.

To tell `changed` from `gone`, Daecore looks at the place where the words stood, between
the stored text on either side. Whatever stands there now replaced them. The index itself
keeps only whether the words still stand, so this needs no rebuild.

A memory's citations are checked in every enabled workspace, whichever ones a request
searches. Following links still opens only the workspaces that were asked for, and counts
evidence elsewhere as an outside reference.

### A source file judges its own quote

The index doesn't keep the text of source code or of files such as `package.json`. A
memory cites them by path and quote, and Daecore looks into the live file each time it
shows the memory.

For example, a memory that says the upload client retries three times can quote
`MAX_RETRIES = 3` from `src/client.py`:

- **The words still stand:** the citation is `current`, whatever changed around them.
  Words match whole, so `3` is never found in `30`.
- **Other words stand in their place:** it is `changed` and shows both wordings, even if
  the old words also stand elsewhere in the file.
- **Nothing stands there:** it is `gone`.
- **The file is missing:** it `moved` when exactly one other file of that name holds the
  words, among the files the last background scan listed. Otherwise it is `gone`.

Daecore finds that place by the text stored on either side of the quote. It can't tell the
place if that text changed too, if it now stands in several places, or if much longer text
replaced the words. A copy of the words elsewhere then keeps the citation `current`. In a
block that was copied whole, Daecore still notices a changed number, `true` or `false`.

A line that moved while another took its place also reads `changed`. Quoting the same
words again with `update_citations` binds them where they stand now.

Markdown, plain text, HTML, PDF, Word and PowerPoint always belong to the index, so such a
file can't be quoted until it is indexed. The citation itself records who judges it, so
indexing a data file later changes nothing.

Daecore [opens a file](https://github.com/tuan-hg/daecore/blob/main/src/daecore/workspace/files.py)
only inside an enabled workspace and only when its ignore rules allow it. It never opens
`.env` files or files over 1 MiB. A citation of a file it may not open reads `unresolved`.
While `daecore.toml` is invalid no such file is opened, since that file holds the ignore
rules.

**Slow drives.** A file gets half a second to answer. If it doesn't, for example on a
network drive that is asleep, its citation stays unjudged, and no other reply waits for
that workspace until the drive answers. A drive that answers slowly holds one reply for
about a second, and the remaining citations wait for a later one.

## Following one edited guide

Suppose you added a static-site project, and now edit its publishing guide:

1. The [watcher](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/watch/intake.py)
   gets the notice, finds the workspace and queues the file. Before the work starts, it
   checks that the workspace still exists, and is enabled and available.
2. Daecore judges the file by the rules the index was built with. After you change the
   rules, the file waits until the new ones are applied.
3. The [update](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/watch/corpus_mutation.py)
   takes its turn with other changes to the index. Unchanged content needs no work.
   Changed bytes are read into a document, and new passages are embedded before anything
   is written. Removing a file needs no embedding model.
4. The file and all its passages get one date, as
   [Settings](../configuring.md#workspace-sources-and-discovery) describes.

A `type:` field in front matter has no special meaning.

## The file update commits together

Either all of an update becomes searchable, or none of it. The
[file updater](https://github.com/tuan-hg/daecore/blob/main/src/daecore/retrieval/file_ingest.py)
writes the passages, the document, the filtering data and the file's record in one
transaction. So the outline can never describe new text while search still returns the
old.

- **If the file is the problem,** such as text that the embedding model rejects, Daecore
  records a failed attempt and goes on with the next file.
- **If the index, the disk or the embedding model itself fails,** the update stops.
- **If the file was deleted,** only its document and passages in this workspace are
  removed. Saved memories that cited it stay, and their citation status changes in the
  same transaction.

Removing the passages from the history of returned results is passed to the memory store
as separate work, so a busy memory store never undoes a finished update.

## Backpressure is visible work

When many files change at once, updates wait in a queue. So a change you just made may not
be searchable yet, and `daecore status` shows the work that waits.

The [queues](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/watch/queues.py)
have a fixed size and merge repeated notices. Waiting for other work doesn't count as a
failed attempt. After repeated failures, Daecore recovers the whole workspace, and it
remembers unsettled files across restarts.

Three things catch what the live notices missed:

- **Startup.** The service looks at every workspace when it starts.
- **Sweeps.** A sweep runs after lost events, and every 15 minutes or a hundred times as
  long as the last sweep took, whichever is longer. It compares each file's size, modified
  time and identity with its record.
- **`daecore sync`.** It fingerprints every file, so it also finds an edit that kept the
  size, modified time and identity unchanged.

A file whose content is not on this device, such as a cloud placeholder, is never read,
because reading it would download it.

**Sweeps give way to your edits.** A sweep doesn't hold the index while it lists and
compares files, and a queued read goes before a scheduled sweep. If an edit needs the
index while a sweep marks many files, the sweep undoes its marks and tries again. A large
listing goes to encrypted temporary storage, except for an approval before Daecore is
installed, which keeps it in memory.

**What waiting can't solve.** A change of model or of the way passages are cut needs a full
refresh. A background rebuild can also be delayed by limited resources, while the existing
index keeps answering. Follow the action that Daecore reports and
[troubleshooting](../troubleshooting.md).

## Settings changes are another input

When you save `daecore.toml`, Daecore waits until the file stops changing, checks it and
keeps a copy before it starts any work. The
[observer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/server/config_observer.py)
never accepts invalid settings. It can accept a valid state in the middle of your edits,
unless your editor saves in one step.

- **A change to sources or ignore rules** is applied to the index in use, workspace by
  workspace, without a rebuild.
- **Other settings** wait for setup or a restart of the service, as
  [Settings](../configuring.md) says for each.

Every indexed document counts as current. To keep one out of search, ignore it. When an
agent follows links from a decoded document, each item carries its `source_document`
details and its state.

## Related pages

- [How discovery chooses files](discovery.md): which files Daecore takes by itself.
- [How chunking works](chunking.md): how a document becomes passages.
- [Document formats](../reference/document-formats.md): what is read from each format.
- [Write documents that search finds](../project-documents.md#write-documents-that-search-finds):
  headings, reasons and dates.
- [Storage and recovery](storage.md): how the index files are protected.
