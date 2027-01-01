# How discovery chooses files

Discovery is how Daecore finds the files of a workspace by itself. This page explains
which files it takes, which it leaves out, and how to see why.

Discovery looks only at the name, the place and the size of a file, and doesn't open it. So
the same rules give the same answer on every scan. Once a file is read, one narrow rule can
still leave it out, when it is made almost entirely of unreadable tokens. If its content
suggests anything else, such as a copy of another file, Daecore shows you the file for
review and doesn't decide by itself. That has a price: a file you don't want, in a format
Daecore reads, is indexed until an ignore rule names it.

You can also choose files yourself with a
[declared source](documents.md#declared-sources-and-discovery-take-different-routes). Its
own `files` lines then decide, and discovery doesn't.
[Settings](../configuring.md#workspace-sources-and-discovery) describes both, and
[Documents and indexing](documents.md#the-path-of-one-file) follows a file into the index.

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

Record files, such as CSV, JSON, JSONL and NDJSON, need a declared source, and so do plain
`.txt` files, logs and HTML. Daecore can read these formats, but taking every such file
would fill the index with logs, datasets, generated sites and copied text.
[Document formats](../reference/document-formats.md) lists what is read from each.

## After an eligible file is read

The index keeps one entry for each eligible file, which says what happened:

- **Indexed:** the file has passages that a search can find.
- **Left out:** the reason lies in the file itself, such as a PDF with no text layer or a
  file over a size limit.
- **Tried again later:** the reason will pass, such as a file that changed while it was
  read. Its last good passages stay.

[Documents and indexing](documents.md#a-failure-costs-only-what-it-belongs-to)
lists every kind of failure and what it costs.

## Files made of unreadable tokens

Some files hold almost no words, such as a list of checksums. Discovery leaves out a text
document when both of these hold:

- it has at least five lines that are not empty;
- in at least 95 percent of them, unreadable tokens make up 60 percent or more of the
  characters.

Unreadable tokens are long hexadecimal numbers, UUIDs, long base64-like text, memory
addresses and terminal escape codes. A table row always counts as readable, and so does a
line with three or more words, such as a checksum with a short note.

Declared sources, PDF, Word, PowerPoint and HTML documents, and files a `!` line
in your own `daecore.toml` patterns names, are never left out this way. For a
file the rule left out, `daecore sources --path` shows the `!` line that brings
it back.

## Files the review suggests

`daecore sources --review` lists files you may want to leave out. It never leaves one out
itself. The suggestions come from measurements that Daecore stores when it indexes a file,
without a model: a fingerprint of the file, one of each *unit*, such as a paragraph or a
table row, and figures about its lines.

| Suggestion | When Daecore suggests a file |
|---|---|
| Copy | Its content equals another file's, or at least 90 percent of its units are in one other file |
| Older version | At least 60 percent of its units are in a file changed later |
| Nearly empty | It has fewer than 40 words |
| No readable sentences | It has five or more lines, and under 5 percent of them read as sentences |
| Looks like machine output | It has no readable sentences, and at most one line pattern for every five lines once numbers and identifiers are masked |

- **Older versions.** When the two filenames match apart from their version
  numbers, those numbers must also agree with the date order.
- **Words and sentences.** In a script without spaces between words, each character counts
  as a word. Table rows, with CSV headers and cells of several lines, are left out of the
  checks for sentences and line patterns.
- **Copies.** Exact copies form groups of any size. A unit in more than 32
  files cannot nominate a pair of files for comparison, because such text is too common. It
  still counts when another unit nominates the pair. A file made mostly of common units is
  listed as not fully compared.

Each suggestion shows its reason, whether a memory cites the file and whether anything
links to it. It also shows the ignore line that would leave the file out. That is a line
for the whole folder only if every file it would leave out is suggested and none is cited.
A cited file gets no line. For a declared file, the list names its declaration, because
ignore rules don't apply to it. `daecore sources --test-ignore` shows what a line would
leave out or bring back before you save it.

You can act on the list in three ways:

- **When you add a workspace.** `daecore add` previews its suggestions before
  anything is indexed. Choose `s` to save the shown lines in the new workspace's
  settings and index the rest, `y` to index everything, or `n` to change
  nothing.
- **With your agent.** Daecore counts the suggested files of each workspace in the
  background. When the count is new or has grown, the agent's `health` tool
  marks the workspace with `offer_cleanup`, and the agent offers once to review
  the files with you. It proposes lines, tests them, and writes them only after
  you approve.
- **By hand.** Save a line with `daecore sources --ignore`, or paste the
  printed block into `daecore.toml`.

`daecore status` shows the number of suggested files beside each workspace's out-of-date,
not-indexed-yet and left-out files. `health` lists a workspace only when one of those
counts is not zero, and shows the number of suggestions only beside the offer to clean up.
A count that could not be measured shows as unknown, never as zero.

A search needs no cleanup to handle exact copies. It returns the same text once, and
`also_in` names up to three other files that hold it.

## Read a decision

To see why a file is in the index or not, run `daecore sources --path <file>`. It answers
two questions:

1. **Would Daecore take the file now?** It decides from the name and the rules, without
   reading the file, and names the rule that leaves it out. You can also ask about a
   folder.
2. **What happened when it was read?** If the index has an entry for the file, you see its
   state, the reason and the number of its passages.

To index a file that discovery leaves out, [declare it](../project-documents.md#add-files-daecore-does-not-find-by-itself).
To leave out one that it takes, add an [ignore rule](../configuring.md#ignore-rules).

## Related pages

- [Adding project documents](../project-documents.md): the commands, step by step.
- [Documents and indexing](documents.md): what happens to a file after it is chosen.
- [Document formats](../reference/document-formats.md): which formats discovery takes.
- [`daecore sources`](../reference/cli.md#daecore-sources): every option of the command.
