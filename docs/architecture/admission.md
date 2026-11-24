# How admission works

Admission decides which automatically discovered files enter the searchable
index. It runs before parsing and [chunking](chunking.md), and a useful document
rejected here cannot be recovered by a better search model later. The checks
therefore favor keeping: an uncertain file stays and is flagged for review. The
cost is that some unwanted files can enter the index, carrying that flag.

Admission governs discovery only. A
[declared source](documents.md#declared-sources-and-discovery-take-different-routes)
is your explicit selection and skips these content checks, although filesystem
safety boundaries still apply. [Settings and workspace sources](../configuring.md)
describes how to choose.

## Before the content checks

Discovery applies its path rules first. Files outside the workspace, files and
folders your ignore rules name, and unsupported formats never become candidates,
and neither do empty files or very large changelogs. None of them is read.
Discovery treats every eligible folder alike, so a file under a documentation
folder gets no special route.

Structured data such as CSV, JSON, JSONL and NDJSON needs a declared source, so it
does not reach these checks. [Document formats](../reference/document-formats.md)
lists what discovery can read.

## Three checks, cheapest first

The [admission cascade](https://github.com/tuan-hg/daecore/blob/main/src/daecore/admission/cascade.py)
looks at a sample of each candidate instead of reading it for meaning.

1. **Route by shape.** A document that could not be extracted is rejected here.
   Nothing else is. A file whose lines mostly
   share one length, or hold one JSON record each, goes straight to the third
   check, because shape alone cannot separate repeated facts from machine output.
   Ordinary prose moves on to the second check.
2. **Try a small, fast shape check.** A
   [packaged model](https://github.com/tuan-hg/daecore/blob/main/src/daecore/admission/student.py)
   scores measurements of the document's shape, such as headings, line lengths and
   numeric density. It can accept a file and flag it for review, or leave it for
   the third check. It cannot reject a file, and it holds no word vocabulary. Files
   dominated by assignment lines or numeric tables always go to the third check.
3. **Compare with reference examples.** A local embedding model reads a short
   sample from the start, the middle and a later part of the file, then
   [compares it](https://github.com/tuan-hg/daecore/blob/main/src/daecore/admission/prototypes.py)
   with packaged examples, half of them useful documents and half noise. A clear
   preference for useful examples keeps the file. A file is excluded only when it
   prefers noise **and** closely matches a noise example. Anything else is kept and
   flagged.

Only the third check needs the embedding model. It reads one sample at a time, so a
file's score cannot depend on which files arrived with it. The order exists to
avoid model work: the second check handles clear accepts, example vectors are
cached, and an exact earlier decision is reused while the file's content and the
admission settings still match. A scan still reads each file to confirm that.

## When a check cannot run

If the embedding model cannot run and no matching earlier decision exists,
unresolved files are kept and flagged. A file that could not be sampled is treated
the same way instead of being scored on empty text. Machine-shaped files follow
this fallback too, so unclassified machine output can enter the index with a
review flag. If the fast shape check is unavailable, its files go to the third
check.

## What noise means

Noise means material unsuitable for automatic discovery in its context, not
everything generated, structured or unfamiliar. An automated incident summary can
hold useful knowledge, and third-party code can contain good explanations while
still falling outside the discovery policy.

The packaged examples are independently written and cover ordinary documents across
subjects and varied machine output. They are part of the decision, not a test of
it. The checks read samples rather than every line, so a mixed document can be
judged on a part that does not represent the whole.

## Read a decision

`daecore sources --path <file>` first says whether a source takes the file now, decided
from its name and the rules without reading it, then shows the decision the last scan
stored, in plain words. The common stored decisions are:

| Shown as | Meaning |
|---|---|
| `kept: structural document` | The fast shape check accepted it, with a review flag |
| `kept: like your useful documents` | The comparison preferred useful examples |
| `kept: low confidence` | Uncertain, or a check could not run, so it stayed with a review flag |
| `excluded: like noise` | The comparison preferred noise and closely matched a noise example |
| `excluded: ignore policy excludes this file` | Your ignore rules cover this file, so it was never read |

To keep an excluded file, declare it as a source; to drop a kept one, add an
[ignore rule](../configuring.md#ignore-policy). The
[CLI reference](../reference/cli.md#daecore-sources) describes the command.

[Documentation index](../README.md) · [Documents and indexing](documents.md)
