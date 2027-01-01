# How discovery chooses files

Discovery decides which undeclared files in a workspace are read for the
searchable index. It decides from each file's name, place and size without
opening it, so the same rules give the same answer on every scan and no model
runs before [chunking](chunking.md). Once a file is read, one narrow rule leaves
out a file made almost entirely of unreadable tokens. Anything else its content
suggests, such as a copy of another file, is offered to you for review and never
applied on a guess. The limitation follows from that: an unwanted file in a
supported format is indexed until an ignore rule names it.

Discovery governs undeclared files only. A
[declared source](documents.md#declared-sources-and-discovery-take-different-routes)
is your explicit selection and answers to its own `files` lines, although
filesystem safety boundaries still apply. [Settings](../configuring.md#workspace-sources-and-discovery)
describes how to choose. [Documents and indexing](documents.md#the-path-of-one-file)
follows a chosen file into the index.

**On this page:** [Eligible files](#what-makes-a-file-eligible) · [After a read](#after-an-eligible-file-is-read) · [Unreadable files](#files-made-of-unreadable-tokens) · [Review](#files-the-review-suggests) · [Read a decision](#read-a-decision)

## What makes a file eligible

A file is taken when all of these hold:

- it sits inside the workspace, and no link leads it outside;
- it is outside the folders Daecore always skips: version-control metadata,
  Daecore's own folder and any linked Git worktree inside the workspace;
- no ignore rule names it or a folder above it: the repository's own ignore
  files, then the installation and workspace patterns;
- its format is marked *Automatic* in
  [Document formats](../reference/document-formats.md#supported-inputs), such as
  Markdown, PDF, Word and PowerPoint;
- it is a regular file and not empty.

Discovery treats every eligible folder alike, so a file under a documentation
folder gets no special route.

Structured data such as CSV, JSON, JSONL and NDJSON needs a declared source, and
so do plain `.txt` files, logs and HTML. A reader that can read a format does
not make its files eligible: sweeping them up would index copied corpora, run
logs, generated sites and datasets. [Document formats](../reference/document-formats.md)
lists what each reader extracts.

## After an eligible file is read

The file ledger, one record per eligible file in the index, records what
happened:

- A file with searchable passages is indexed.
- A property of the file itself, such as a PDF with no text layer or a file over
  a size limit, leaves it out with the reader's reason.
- A temporary failure, such as a file changing during the read, records an
  attempt and a time to try again, and the file keeps its last good passages.

[Documents and indexing](documents.md#a-failure-costs-only-what-it-belongs-to)
lists every kind of failure and what it costs.

## Files made of unreadable tokens

Discovery leaves out a text document when it has at least five non-empty lines
and at least 95 percent of them consist of at least 60 percent unreadable
tokens by character count. These tokens include long hexadecimal runs, UUIDs,
long base64-like runs, memory addresses and terminal escape codes. Table rows
count toward the total and are always treated as readable, and so is a line
that also holds three or more words, such as a checksum with a short note.

Declared sources, PDF, Word, PowerPoint and HTML documents, and files a `!` line
in your own `daecore.toml` patterns names, are never left out this way. For a
file the rule left out, `daecore sources --path` shows the `!` line that brings
it back.

## Files the review suggests

When a file is indexed, Daecore stores evidence beside its passages, at no model
cost: the original file's SHA-256, the fingerprint of each reader unit in source
order after whitespace normalization, and measurements of its lines. A refresh
that keeps a file's passages keeps this evidence with them.
`daecore sources --review` reads it and lists the files you may want to leave
out. It never leaves one out itself.

| Suggestion | When a file is flagged |
|---|---|
| Copy | Its content equals another file's, or at least 90 percent of its units are in one other file |
| Older version | At least 60 percent of its units are in a file changed later |
| Nearly empty | It has fewer than 40 words |
| No readable sentences | It has five or more lines, and under 5 percent of them read as sentences |
| Looks like machine output | It has no readable sentences, and at most one line pattern for every five lines once numbers and identifiers are masked |

- **Older versions.** When the two filenames match apart from their version
  numbers, those numbers must also agree with the date order.
- **Words and sentences.** The word count treats each letter of an unspaced
  script as a word. Table rows, including CSV headers and multiline cells, are
  exempt from the sentence and line-pattern checks.
- **Copies.** Exact file copies form groups of any size. A unit in more than 32
  files cannot nominate a pair for comparison, but it still counts when another
  unit nominates the pair. A file made mostly of such common units is listed as
  not fully compared.

Each flagged file comes with its evidence, whether a memory cites it and whether
anything links to it. A discovered file also gets a suggested ignore line that
follows the workspace's current rules: a folder line only where every eligible
file it would exclude is flagged and none is cited, otherwise the file's own
line. A cited file gets no line, and a declared file names its declaration
instead, because ignore rules do not apply to it. `daecore sources --test-ignore`
shows what candidate lines would exclude or bring back, against the same file
paths a build records, and works on a registered workspace before its index is
serving.

You can act on the list in three ways:

- **When you add a workspace.** `daecore add` previews its suggestions before
  anything is indexed. Choose `s` to save the shown lines in the new workspace's
  settings and index the rest, `y` to index everything, or `n` to change
  nothing.
- **With your agent.** Daecore counts each workspace's flagged files in the
  background. When the count is new or has grown, the agent's `health` tool
  marks the workspace with `offer_cleanup`, and the agent offers once to review
  the files with you. It proposes lines, tests them, and writes them only after
  you approve.
- **By hand.** Save a line with `daecore sources --ignore`, or paste the
  printed block into `daecore.toml`.

`daecore status` shows the flagged count beside each workspace's out-of-date,
not-indexed-yet and left-out files. `health` lists a workspace only when one of
those counts is not zero, and shows its flagged count only beside the cleanup
offer. With the service stopped,
status counts from the local index within its read deadline. A count that could
not be measured shows as unknown, never as zero.

Search treats exact copies on its own. Recall returns identical text once and
shows up to three other files containing it as `also_in`. Its count covers every
distinct eligible workspace and path, apart from the file shown, and each
continuation page checks those locations again against the serving workspaces
and the original date filter.

## Read a decision

`daecore sources --path <file>` first says whether a source takes the file now,
decided from its name and the rules without reading it. Given a folder, it names
the rule that excludes it, and it answers for a workspace waiting for its first
build as well. If the ledger holds a row, the command also shows the recorded
state, reason and passage count. For example, an indexed file has searchable
passages, and a file left out after reading has the reader's reason. Ignore
rules can explain the live decision even for a file that has never had a ledger
row.

To index a file discovery leaves out, declare it as a source; to drop a kept
one, add an [ignore rule](../configuring.md#ignore-policy).
[`daecore sources`](../reference/cli.md#daecore-sources) lists the options, and
[Adding project documents](../project-documents.md#see-what-is-indexed) shows the
command in use.

[Documentation index](../README.md) · [Documents and indexing](documents.md)
