# How chunking works

Chunking turns a document into passages that the search models can read and
rank. Daecore cuts at the document's own structure, then checks each passage
against the models' exact token limit, so no model has to decide where a cut
belongs. The same text and settings produce the same passages. The cuts know
nothing about your questions, so a passage can hold only part of an answer;
[reading around a passage](#what-search-and-inspection-return) covers what to do
then.

This page explains the steps, the methods used and the alternatives left out.
[Documents and indexing](documents.md) follows a file through the whole path.

**On this page:** [Two paths](#two-paths-by-format) · [Text files](#text-files) · [Record files](#record-files) · [PDF, Word, PowerPoint and HTML](#pdf-word-powerpoint-and-html) · [Results](#what-search-and-inspection-return) · [Why structure](#why-structural-boundaries) · [Alternatives](#alternatives-not-used)

## Two paths, by format

Text and record files (Markdown, reStructuredText, AsciiDoc, Org, plain text,
CSV, JSON, JSON Lines and logs) are cut by the
[packer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/packer.py)
and the
[record packer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/record_packer.py)
from the units their reader found. PDF, Word, PowerPoint and HTML files are
decoded into sections first and cut by the older
[structural cutter](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/structural.py)
and [passage geometry](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/geometry.py).

Both paths share one limit. With the default models the limit is 1,024 tokens,
including the model's own template. Daecore counts with the tokenizers of the
embedding model and the reranker and uses the larger count, so a passage fits
both. Characters and tokens are different units: a character estimate cannot
prove that a passage fits.
[Counting](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/counter.py)
reads tokenizer data; it does not run a model.

## Text files

- **Sections:** each top-level section is packed on its own. Below that, a
  section whose whole subtree fits one passage stays whole; otherwise its own
  text is packed and each subsection is packed separately. Separately packed
  sections are never merged, so authored topics stay apart. A heading-like line
  inside a code block or table does not count as a heading.
- **Frame:** each passage opens with a short frame, the file's title and then the
  headings above the passage, so its subject stays clear. A title that is also
  the outermost heading is named once. A heading with no text of its own is left
  out as a passage only when the passages below it show every word written in
  it; a heading with a link target or an explicit anchor keeps its passage.
- **Whole units:** paragraphs, list items, code blocks and tables fill a passage
  whole, in order. A unit too large for a passage of its own is split by kind:
  prose at sentence ends, then between words; code by line, with its fence
  reopened in every part; a table by row, with its header repeated in every part.
- **Overlap:** within a section, a passage may repeat the previous passage's last
  whole unit when that unit is small, so nearby context carries across a cut.
- **Room for the source:** the frame, repeated headers, reopened fences and
  continuation labels together take at most an eighth of a passage, so generated
  text never crowds out the document's own words.

Every passage records where each of its characters came from in the file. That
map is how a citation finds a passage's words and how its source is checked.
Imported memory files use the same packer: a piece opens with its enclosing
headings as written, and its own words are an exact slice of the file.

## Record files

A CSV row, a JSON record, a JSON Lines object or a log line is a unit of its
own. A passage opens with its row, record or line number, and a CSV passage also
names its columns. JSON and JSON Lines values are written one `pointer: value` to
a line, so every value keeps its exact path. Records stay whole when they fit. A
record too large for a passage continues across passages with labeled field
segments, and a key too long for a passage's frame is packed once as written,
before its value, so none of its words is lost. A CSV row whose width differs from
its header's is kept as written, with a note.

Text and record passages are stored whole: neither path keeps a larger parent
unit behind them.

## PDF, Word, PowerPoint and HTML

Until these formats have readers of their own, their decoded projection takes
three steps:

1. **Read the structure.** PDF pages and PowerPoint slides become sections; Word
   and HTML sections keep their source-block locations. A piece from this step
   holds at most 6,000 characters.
2. **Fit the passages.** A file's passages are measured together against the
   limit. A cut looks back for a sentence end, then a paragraph break, then a line
   break, and ordinary prose windows repeat up to 200 characters across a cut.
3. **Handle sections still too large.** Daecore keeps the complete section as a
   parent and stores smaller searchable passages of it. Only those passages are
   embedded and searched.

For example, an oversized section stored as `section-123` might become three
searchable passages, each recording `parent_id = section-123`. These IDs are
illustrative: they show a storage reference, not a title or a graph relationship.

```text
Retained section: section-123        not embedded

Passage A: parent_id=section-123     embedded
Passage B: parent_id=section-123     embedded
Passage C: parent_id=section-123     embedded
```

## What search and inspection return

Search returns the matching passages. It does not swap a passage for its
complete section, and it does not add neighboring text.

To read around a passage:

| You want | Use | You get |
|---|---|---|
| A passage and its surroundings | `inspect` on its `corp_` id, with `context` | The full passage; for a PDF, Word, PowerPoint or HTML file, also excerpts of its retained section and of nearby passages |
| The whole section | `explore_link` from that id with `structure`, then `inspect` on the `doc_` id it reaches | The indexed text of the heading that holds the passage |
| A whole file | `inspect` on the file's `doc_` id | The indexed text, as [documents and indexing](documents.md#a-document-is-more-than-its-passages) describes |

A retained section is context for its passages, not a result of its own, so no
reply gives it an id to open. Records files such as CSV, JSON and logs have no
headings, so their `doc_` ID reads all the record text the index kept, in order.

## Why structural boundaries

Structural cuts are deterministic. Semantic boundary selection would need a model
and another inference pass solely to decide where to cut. Structural reading and
exact token counting are sufficient for this design, so that extra pass is left
out. This is a cost and simplicity decision, not a claim that semantic boundaries
are worse: no local comparison has shown that.

Daecore also keeps short nonempty sections and record bodies. A fact such as
`Retries: 3.` does not become disposable because of its length.

## Alternatives not used

These are design decisions. A technique being absent here does not mean it was
tested against the current system and proved worse.

- **Blind fixed-length cutting:** ignores headings, records, code and tables. Size
  limits and hard cuts remain safeguards where a natural boundary cannot fit.
- **Semantic chunking:** a model would need another inference pass just to choose
  boundaries.
- **Learned sentence boundaries:** also require a boundary model. A trial was
  proposed but never run.
- **Model-written context before each chunk:** requires generating extra text
  during indexing. Document titles and headings provide context without that step.
- **Proposition or atomic-fact chunking:** requires a model to rewrite prose into
  separate facts. Daecore preserves authored content and structure instead.
- **Globally smaller chunks:** would cut more sections across the index. Daecore
  keeps whole sections where they fit and splits only where the model limit
  requires it.
- **Merging small neighboring sections:** combines separately authored topics.
  Short facts stay with their own section context.
- **Approximate size budgets for each file type:** character estimates cannot
  guarantee that a model input fits, so Daecore counts actual tokens.
- **Multiple embeddings for every chunk:** adds index entries and embedding work
  everywhere.
- **Late chunking:** embeds a larger document before deriving passage vectors. This
  changes embedding, not just text cutting.
- **Automatic parent or neighboring-sentence expansion:** would change the text
  ranked or returned, so it needs its own retrieval justification. Storing a parent
  does not activate expansion.

[Documentation index](../README.md) · [Documents and indexing](documents.md)
