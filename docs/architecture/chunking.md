# How chunking works

Chunking cuts a document into *passages*, short pieces that the search models can read and
rank. This page explains how Daecore cuts, and which other methods it leaves out.
[Documents and indexing](documents.md) follows a file through the whole path.

Daecore cuts where the document itself has a boundary, such as a heading or a paragraph,
and checks that each passage fits the models' token limit. No model decides where to cut,
so the same text and settings always give the same passages. The cuts know nothing about
your questions, so a passage can hold only part of an answer.
[What search and inspection return](#what-search-and-inspection-return) shows how an agent
then reads around it.

**On this page:** [The limit](#one-limit) · [Text files](#text-files) · [Record files](#record-files) · [PDF, Word, PowerPoint and HTML](#pdf-word-powerpoint-and-html) · [Results](#what-search-and-inspection-return) · [Why structure](#why-structural-boundaries) · [Alternatives](#alternatives-not-used)

## One limit

The reader of a file finds its *units*, such as paragraphs, list items, table rows and
records. The
[packer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/packer.py) puts
these units into passages. For CSV, JSON, JSON Lines and logs, the
[record packer](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/record_packer.py)
does it.

Every passage has the same limit. With the default models the limit is 1,024 tokens, with
the text that the model adds itself. Daecore
[counts](https://github.com/tuan-hg/daecore/blob/main/src/daecore/chunking/counter.py) with
the tokenizers of both models, the embedding model and the reranker, and uses the larger
number, so a passage fits both. An estimate from the number of characters could not prove
that.

Counting takes time, so Daecore saves work where it can. It counts text that repeats in a
file only once, and uses up to four threads, depending on the free CPU and RAM. While the
service answers a search, counting can pause and then go on with one thread. None of this
changes the passages.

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
- **Overlap:** within a section, a passage may repeat the last whole unit of the passage
  before it, when that unit is small, at most a tenth of the limit. That carries some
  context across the cut.
- **Room for the document:** the frame, repeated headers, reopened fences and labels
  together take at most an eighth of a passage, so most of it is always the document's own
  words.

Daecore remembers where each character of a passage lies in the file. That is how a
citation finds its words, and how Daecore checks them later. Text that Daecore added itself
is marked. So an agent can't quote the frame, or a line that the decoder wrote, such as the
heading of a PDF page.

The memory files of Claude Code and Codex are cut by the same packer. Each piece starts
with the headings above it, and its text is exactly the text of the file.

## Record files

In a record file, each CSV row, JSON record, JSON Lines object or log line is a unit of its
own.

- **Labels:** a passage starts with its row, record or line number. A CSV passage also names
  its columns.
- **JSON values** are written one to a line, as `pointer: value`, so every value keeps its
  exact path.
- **Whole records:** a record stays whole when it fits. A larger one continues in the next
  passages, with a label on each part. A key that is too long for the label is written once
  before its value, so no word is lost.
- **Uneven rows:** a CSV row with more or fewer cells than the header is kept as it is, with
  a note.

## PDF, Word, PowerPoint and HTML

A decoder reads these files in a process of its own and returns their units:
a generated heading for each PDF page and PowerPoint slide, Word headings by
their paragraph style, HTML headings at any depth, and paragraphs, list items,
code, speaker notes and tables. The packer then cuts them as it cuts a text file.

- **Tables:** a table is written one row per line, with ` | ` between its cells.
  A cell that spans rows is written again in each row it covers, marked as a copy
  of the cell, so a row cut away from its label still shows it. A table too large
  for one passage is split by row, with its first row repeated.
- **Locations:** each passage names where its text lies in the original file: its
  pages, its slides, or the blocks of a Word part or an HTML page.

## What search and inspection return

Search returns the passages that match. It doesn't replace a passage with its whole section
and doesn't add the text around it.

To read around a passage:

| You want | Use | You get |
|---|---|---|
| A passage and its surroundings | `inspect` on its `corp_` ID, with `context` | The full passage, and excerpts of the passages nearest it in its file, in the file's order |
| The whole section | `explore_link` from that ID with `kinds` set to `["contains"]`, then `inspect` on the `doc_` ID it reaches | The indexed text of the heading that holds the passage |
| A whole file | `inspect` on the file's `doc_` ID | The indexed text, as [Documents and indexing](documents.md#a-document-is-more-than-its-passages) describes |

Record files have no headings, so their `doc_` ID reads all the record text in the index,
in order.

## Why structural boundaries

Cutting at the structure of a document is simple, and always gives the same result. A model
that looks for changes of topic would have to read every document once more, only to choose
the cuts. Daecore leaves that out because of its cost. That doesn't mean that such cuts are
worse, because Daecore hasn't compared the two.

Short sections are kept too. A fact such as `Retries: 3.` is not worth less because it is
short.

## Alternatives not used

These are choices of design. That a method is missing here doesn't mean it was tested and
did worse.

- **Cutting at a fixed length** ignores headings, records, code and tables. Daecore cuts
  this way only where a single unit is too large.
- **Semantic chunking** needs a model that reads every document to choose the cuts.
- **Learned sentence boundaries** need a model too.
- **Context written by a model** in front of each passage means generating text for the
  whole index. Titles and headings give context without that.
- **Cutting into single facts** needs a model that rewrites the text. Daecore keeps what the
  author wrote.
- **Smaller passages everywhere** would cut more sections apart. Daecore keeps a section
  whole when it fits.
- **Merging small neighboring sections** mixes topics that their author kept apart.
- **Size estimates for each file type** can't guarantee that a passage fits, so Daecore
  counts tokens.
- **Several embeddings for each passage** make the index larger and indexing slower.
- **Late chunking** first embeds a larger part of the document and then derives the vector
  of each passage from it. That changes the embedding, not only the cuts.
- **Adding the section or the sentences around a passage** by itself would change the text
  that is ranked and returned, so it would first have to prove that it helps a search.

## Related pages

- [Documents and indexing](documents.md): the whole path of a file into search.
- [How search works](search.md): how passages are found and ranked.
- [Write documents that search finds](../project-documents.md#write-documents-that-search-finds):
  headings that make good passages.
