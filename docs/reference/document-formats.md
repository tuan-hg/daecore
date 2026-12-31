# Document formats

Daecore indexes the current text of files in registered workspaces. Source edits
refresh their passages and source locations. Document editing history stays in
the source application; Daecore keeps the current indexed projection.

## Supported inputs

The table distinguishes automatic discovery from explicitly declared sources.
Discovery applies ignore rules and protected directories. A supported extension does not
guarantee that a file is readable or useful to index.

For file exclusions, see [ignore rules and declared-source exclusions](../configuring.md#ignore-policy).

| Format | Extensions | Discovery | Content |
|---|---|---|---|
| Markdown | `.md`, `.markdown`, `.mdx` | Automatic | Text, headings, lists, tables and written links |
| Text markup | `.rst`, `.adoc`, `.org` | Automatic | Text, headings and literal blocks; directives and macros are not expanded |
| Plain text | `.txt` | Declared sources | Text |
| PDF | `.pdf` | Automatic | Existing text, with page locations |
| Local HTML | `.html`, `.htm` | Declared sources | Static text, headings, lists, tables with merged cells and written links; only the main region of a page that marks one |
| Word | `.docx` | Automatic | Current paragraphs, headings, list text, tables with merged cells, headers and footers |
| PowerPoint | `.pptx` | Automatic | Slide text, grouped text, tables with merged cells and speaker notes |
| Structured records | `.csv`, `.json`, `.jsonl`, `.ndjson` | Declared sources | Rows, records and lines, each value with its column, key or pointer |
| Logs | `.log` | Declared sources | Text |

Document extraction is included in the default installation. The
`pypdfium2` wheel supplies PDFium and the licence notices for the binding,
the engine and its bundled libraries. Microsoft
Office and a browser are not required. Files are checked against their actual
format before extraction. Local HTML never fetches linked resources or runs
scripts.

PDF, Word and PowerPoint reports are also eligible inside evaluation
directories. Private material, raw datasets, training inputs and other protected
evaluation subtrees retain their existing exclusions. See
[source settings](../configuring.md#workspace-sources-and-discovery).

HTML requires a declaration even in evaluation directories. This keeps generated
sites and coverage output out of discovery; selected HTML files and directories
still support extraction, links, refresh and removal.

## Coverage and omissions

Useful text is retained when other content cannot be extracted. Source reports
identify omissions, and inspected passages carry the original format, provider
and source locations. A PDF without extractable text reports `no_text_layer`.
PDFium reports recovery when it rebuilds a PDF's cross-reference table. The HTML
reader reports markup errors it reads past. A file the decoder cannot finish is
left out. In an Office file, only the parts that hold text have to be sound: a
missing picture or a damaged theme does not matter.

In a PDF or a web page, a character that text cannot hold, such as a NUL or half
of one that a damaged font map gives, becomes the replacement character
(U+FFFD), and `daecore sources` counts it as a replaced character. In a Word or
PowerPoint file, common symbols of fonts such as Symbol and Wingdings become
normal characters. Any other symbol of such a font is replaced and counted the
same way.

| Format | Outside the extraction boundary |
|---|---|
| PDF | OCR, images, drawings, non-link annotations and visual layout reconstruction. Multi-column reading order and unusual font encodings can be imperfect. |
| HTML | Script-generated content, CSS layout, external resources, embedded objects and explicitly hidden content. Stylesheets are not evaluated. When a page marks a `main` region, or holds a single `article`, the rest of the page, such as navigation and footers, is left out and counted. A page with several articles and no `main` is read whole. |
| Word | Comments and editing history; footnotes, endnotes, text boxes, drawings, equations and embedded objects; text that Word's own setting hides, counted in characters. Automatic list numbering is not reconstructed; list text remains. |
| PowerPoint | Images, charts, SmartArt, equations, embedded media and text supplied only by masters or layouts. Text follows stored shape order. |

A Word paragraph is a heading when it has an outline level, the setting behind
Word's own table of contents. The level can come from the paragraph, its style or
a style that one is based on. Word's `Title` style counts as level 1.

Word extraction includes inserted text and excludes tracked deletions, including
deleted table rows and cells. It does not accept changes or modify the file.
Word and HTML locations describe source blocks; page numbers are not invented
for formats whose pagination depends on rendering.

Password-protected files need an unlocked copy. Legacy `.doc` and `.ppt`,
macro-enabled Office formats and Strict Open XML are unsupported. EPUB,
OpenDocument, spreadsheets, email exports and Apple iWork files remain outside
this format set.

## Links and source identifiers

Every indexed file and section uses the existing document identifiers. Its
passages still point to the original file. Extracted links enter the same graph
as links in Markdown; a target must be indexed and visible to the agent before
it can be followed.

| Format | Links retained |
|---|---|
| PDF | URI hyperlinks and destinations on another page of the same PDF |
| HTML | Hyperlinks, element IDs and named anchors; relative links respect the document's base URL |
| Word | Explicit hyperlinks and bookmarks in extracted text |
| PowerPoint | Text and shape hyperlinks; named, first, last, next and previous slide targets |

Web links remain external references. Extraction never fetches their contents
or runs a linked action. PDF scripts, launch actions and remote-document actions,
PDF link addresses that cannot be read, Word field-code hyperlinks, and
unsupported PowerPoint actions are reported as omissions. Targets in omitted content can remain unresolved. Bare URLs and prose
paths follow the same recognition rules as text documents; no relationship is
inferred from similar wording.

## Extraction limits

Every change tests the decoder on Windows, Linux and macOS. The Windows decoder
can read its interpreter, its private reader files and anything Windows permits
every app to read.
It receives the document bytes from Daecore. The decoder handles one request
at a time and serves up to 32 documents from one workspace before replacement.
It exits at the end of the run. Setup and
update check the reader's sandbox. On Windows, the service sets the sandbox up
again when part of it is missing, for example after a home move, and checks it.
While a device cannot verify the sandbox,
new and changed documents in these formats wait. Earlier passages stay
searchable. Run `daecore doctor` for the installation's finding. A document
over its time or memory limit records a failed attempt, keeps its earlier
passages and is read again later. A
document over any other limit is left out as unsupported, with the exact limit
recorded, and indexing continues with the other files. Truncated text is never
published as a complete result, and the left-out document's earlier indexed copy
is removed so the index matches the files. Indexing ends with a count of left-out files that points to
`daecore sources`. A decoder that fails or cannot be stopped records a failed
attempt for that document, which keeps its earlier passages and is read again
later. The workspace-wide capture budget still stops the operation and keeps the
previous published index.

| Limit | Ceiling |
|---|---|
| PDF, DOCX or PPTX input | 64 MiB per file |
| HTML input | 16 MiB per file |
| PDF length | 2,000 pages |
| Presentation length | 1,000 slides |
| Expanded Office package | 128 MiB |
| One Office XML part | 8 MiB |
| Extracted text | 8 MiB per document |
| Decoder startup | 30 seconds to signal readiness |
| Decoder request | 30 seconds to send the bytes and receive the reply |
| Decoder allocation | 512 MiB |
| Encoded decoder reply | 16 MiB |

Office packages also have limits on entries and nesting; PDF
annotations are bounded too. PDFium expands PDF page streams inside the
decoder's memory limit and request deadline. Each file's reading budget and the workspace
capture budget still apply after extraction.
These are processing ceilings, not a promise that every file below them will
fit all other limits.

Use [`daecore sources`](cli.md#daecore-sources) to inspect an excluded or partially
extracted file. [Documents and indexing](../architecture/documents.md) explains
discovery, source identity, citations and refresh behavior.
