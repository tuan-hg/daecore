# How discovery chooses files

Discovery decides which undeclared files in a workspace enter the searchable
index. It takes every file its rules make eligible and never judges what a file
says, so the same rules give the same answer on every scan and no model runs
before parsing and [chunking](chunking.md). The limitation follows from that:
an unwanted file in a supported format is indexed until an ignore rule names
it.

Discovery governs undeclared files only. A
[declared source](documents.md#declared-sources-and-discovery-take-different-routes)
is your explicit selection and answers to its own `files` lines, although
filesystem safety boundaries still apply. [Settings and workspace sources](../configuring.md)
describes how to choose.

## What makes a file eligible

Discovery decides from a file's name, place and size, without opening it. A file
is taken when all of these hold:

- it sits inside the workspace, and no link leads it outside;
- it is outside the folders Daecore always skips: version-control metadata and
  Daecore's own folder;
- no ignore rule names it or a folder above it: the repository's own ignore
  files, then the installation and workspace patterns;
- its format is one discovery reads;
- it is not empty.

Discovery treats every eligible folder alike, so a file under a documentation
folder gets no special route.

Structured data such as CSV, JSON, JSONL and NDJSON needs a declared source, and
so do plain `.txt` files, logs and HTML. [Document formats](../reference/document-formats.md)
lists what discovery can read.

## The one refusal after a file is read

A PDF, Word or PowerPoint file is read to extract its text. When that fails, for
example because a PDF has no text layer or is protected by a password, the file
is left out and the reason is stored with its fingerprint, so while the file is
unchanged, `daecore sync` finds nothing to do for it.

Every other eligible file is taken, including one that looks like machine
output.

## Read a decision

`daecore sources --path <file>` first says whether a source takes the file now,
decided from its name and the rules without reading it, then shows the decision
the last scan stored. The common stored decisions are:

| Shown as | Meaning |
|---|---|
| `kept: eligible` | Discovery took the file |
| `excluded: no_text_layer` | The document holds no text to extract |
| `excluded: ignore policy excludes this file` | Your ignore rules cover this file, so it was never read |

To index a file discovery leaves out, declare it as a source; to drop a kept
one, add an [ignore rule](../configuring.md#ignore-policy). The
[CLI reference](../reference/cli.md#daecore-sources) describes the command.

[Documentation index](../README.md) · [Documents and indexing](documents.md)
