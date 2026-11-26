# How chunking works

Chunking turns a parsed document into passages that the search models can read
and rank. Daecore cuts at the document's own structure, then checks each passage
against the models' exact token limit, so no model has to decide where a cut
belongs. The same text and settings produce the same passages. The cuts know
nothing about your questions, so a passage can hold only part of an answer;
[reading around a passage](#what-search-and-inspection-return) covers what to do
then.

This page explains the order of the steps, the methods used and the alternatives
left out. [Documents and indexing](documents.md) follows a file through the whole
path.

**On this page:** [The steps](#three-steps-in-order) · [Results](#what-search-and-inspection-return) · [Methods](#chunking-methods) · [Why structure](#why-structural-boundaries) · [Alternatives](#alternatives-not-used)

## Three steps, in order

1. **Read the document's structure.** Markdown and extracted documents such as
   PDFs split at their sections, plain text becomes overlapping blocks, and
   records keep their field and row context. A piece from this step holds at most
   6,000 characters.
2. **Make text and data chunks fit.** For TXT, LOG, CSV, JSON, JSONL and NDJSON
   files, a chunk over the token limit is replaced by smaller stored chunks.
3. **Handle sections that are still too large.** Daecore keeps the complete parsed
   section as a parent and stores smaller searchable passages of it. Only those
   passages are embedded and searched.

Step 3 applies only where a chunk still exceeds the limit after step 2. Both steps
use the same
[structural cutter](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/structural.py),
driven by the
[passage geometry](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/geometry.py).

With the default models the limit is 1,024 tokens, including the model's own
template. Daecore counts with the tokenizers of the embedding model and the
reranker and uses the larger count, so a passage fits both. Characters and tokens
are different units: a character estimate cannot prove that a passage fits.
[Counting](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/counter.py)
reads tokenizer data; it does not run a model.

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
complete section, and it does not add neighboring text. The
retained section is the parser's assembled text, including any title or record
labels it added, so it is not necessarily the untouched original file.

To read around a passage:

| You want | Use | You get |
|---|---|---|
| A passage and its surroundings | `inspect` on its `corp_` id, with `context` | The full passage, an excerpt of the retained section and excerpts of nearby passages |
| The whole section | `explore_link` from that id with `structure`, then `inspect` on the `doc_` id it reaches | The indexed text of the heading that holds the passage |
| A whole file | `inspect` on the file's `doc_` id | The indexed text, as [documents and indexing](documents.md#a-document-is-more-than-its-passages) describes |

A retained section is context for its passages, not a result of its own, so no
reply gives it an id to open. Records files such as CSV, JSON and logs have no
headings, so their `doc_` ID reads all the record text the index kept, in order.

## Chunking methods

- **Heading-based splitting:** sections begin at second-level headings. A section
  over the parser limit splits again at its third- and fourth-level headings when
  it has them, following the author's structure. A heading-like line inside a code
  block or table does not count.
- **Title and heading context:** section chunks open with the document title and
  their heading path, so their subject stays clear. Smaller searchable passages
  keep that metadata but do not repeat it inside every passage.
- **Boundary-aware cuts and overlap:** a cut looks back for a nearby sentence end,
  then a paragraph break, then a line break. Ordinary prose windows repeat up to
  200 characters across a cut to carry nearby context. A window that starts at a
  code block or table adds no overlap, and neither do labeled segments of a single
  oversized line.
- **Code-block and table handling:** blocks stay together when they fit. An
  oversized table repeats its column headers in every part, and an oversized code
  block is reopened and closed in every part, so continuations remain readable.
- **Record-aware splitting:** CSV, JSON, JSONL and dated entries keep their row,
  field or entry context. Oversized records are divided with identifying labels
  rather than losing their remaining content.
- **Paragraph packing for imported memory files:** whole paragraphs are grouped
  into bounded pieces, so excerpts usually begin at a paragraph. A single oversized
  paragraph falls back to structural splitting.

## Why structural boundaries

Structural cuts are deterministic. Semantic boundary selection would need a model
and another inference pass solely to decide where to cut. Structural parsing and
exact token counting are sufficient for this design, so that extra pass is left
out. This is a cost and simplicity decision, not a claim that semantic boundaries
are worse: no local comparison has shown that.

Daecore also keeps short nonempty section and record bodies. A fact such as
`Retries: 3.` does not become disposable because of its length. Empty bodies and
sections holding only a title add no content and are left out.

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
- **Globally smaller chunks or adaptive packing:** would cut more sections across
  the index. Daecore keeps larger structural sections and resizes passages only
  where the model limit requires it.
- **Merging small neighboring sections:** combines separately authored topics.
  Short facts stay with their own section context.
- **Approximate size budgets for each file type:** character estimates cannot
  guarantee that a model input fits, so Daecore counts actual tokens.
- **Extra document-identity prefixes on structured records:** consume passage space
  on top of existing record framing. Ordinary title and heading context is used
  instead.
- **Multiple embeddings for every chunk:** adds index entries and embedding work
  everywhere. Extra searchable passages exist only for units that need them.
- **Late chunking:** embeds a larger document before deriving passage vectors. This
  changes embedding, not just text cutting.
- **Automatic parent or neighboring-sentence expansion:** would change the text
  ranked or returned, so it needs its own retrieval justification. Storing a parent
  does not activate expansion.

[Documentation index](../README.md) · [Documents and indexing](documents.md)
