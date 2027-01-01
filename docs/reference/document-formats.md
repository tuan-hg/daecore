# Document formats

This page lists the files Daecore can read, what it takes from each format, and the
limits. Daecore indexes the text a file has now, and reads the file again when it changes.

## Supported inputs

*Automatic* means that [discovery](../architecture/discovery.md) finds these files by
itself, unless an [ignore rule](../configuring.md#ignore-rules) leaves them out. The other
formats need a [declared source](../configuring.md#workspace-sources-and-discovery). A file
with a listed extension can still turn out to be unreadable.

| Format | Extensions | Discovery | Content |
|---|---|---|---|
| Markdown | `.md`, `.markdown`, `.mdx` | Automatic | Text, headings, lists, tables and written links |
| Text markup | `.rst`, `.adoc`, `.org` | Automatic | Text, headings and literal blocks; directives and macros are not expanded |
| Plain text | `.txt` | Declared source | Text |
| PDF | `.pdf` | Automatic | The text it holds, with page numbers |
| Local HTML | `.html`, `.htm` | Declared source | Text that needs no script, headings, lists, tables with merged cells and written links; only the main region of a page that marks one |
| Word | `.docx` | Automatic | Current paragraphs, headings, list text, tables with merged cells, headers and footers |
| PowerPoint | `.pptx` | Automatic | Slide text, grouped text, tables with merged cells and speaker notes |
| Record files | `.csv`, `.json`, `.jsonl`, `.ndjson` | Declared source | Rows, records and lines, each value with its column, key or pointer |
| Logs | `.log` | Declared source | Text |

You need no other program for this, neither Microsoft Office nor a browser. PDFs are read
by PDFium, which comes with Daecore in the `pypdfium2` package, licence notices included.
Daecore checks that a file really has the format of its extension. It never loads what an
HTML file links to, and never runs a script.

HTML needs a declared source because generated sites and coverage reports would otherwise
fill the index.

## What is left out

If a part of a file can't be read, Daecore keeps the rest and says what is missing.
`daecore sources` shows it, and a passage names the format and the place it comes from.

- **A PDF without text,** such as a scan, is left out with the reason `no_text_layer`.
- **A damaged PDF or HTML file** is read as far as possible, with a note about what was
  repaired.
- **A file the decoder can't finish** is left out.
- **In an Office file,** only the parts that hold text have to be intact. A missing picture
  or a damaged theme doesn't matter.

Some characters can't be kept. In a PDF or a web page, a character that is not valid text
becomes the replacement character (U+FFFD), and `daecore sources` counts how many there
were. In a Word or PowerPoint file, common symbols of fonts such as Symbol and Wingdings
become normal characters. Any other symbol of such a font is replaced and counted in the
same way.

| Format | Not read |
|---|---|
| PDF | OCR, images, drawings, non-link annotations and visual layout reconstruction. Multi-column reading order and unusual font encodings can be imperfect. |
| HTML | Script-generated content, CSS layout, external resources, embedded objects and explicitly hidden content. Stylesheets are not evaluated. When a page marks a `main` region, or holds a single `article`, the rest of the page, such as navigation and footers, is left out and counted. A page with several articles and no `main` is read whole. |
| Word | Comments and editing history; footnotes, endnotes, text boxes, drawings, equations and embedded objects; text that Word's own setting hides, counted in characters. Automatic list numbering is not reconstructed; list text remains. |
| PowerPoint | Images, charts, SmartArt, equations, embedded media and text supplied only by masters or layouts. Text follows stored shape order. |

- **Headings in Word:** a paragraph is a heading when it has an outline level, the setting
  behind Word's own table of contents. The level can come from the paragraph, its style or
  a style that one is based on. Word's `Title` style counts as level 1.
- **Tracked changes in Word:** inserted text is read, and deleted text is not, also in
  table rows and cells. The file itself stays as it is.
- **Places:** a PDF has page numbers and a presentation has slide numbers. Word and HTML
  files have no fixed pages, so Daecore names the block of text instead.

Files with a password need an unlocked copy. Daecore can't read old `.doc` and `.ppt`
files, Office files with macros or Strict Open XML, nor EPUB, OpenDocument, spreadsheets,
email exports and Apple iWork files.

<a name="links-and-source-identifiers"></a>

## Links

Agents can follow the links in these files as they follow links in Markdown. The target
must be indexed, and the agent's request must be allowed to see it.

| Format | Links that are kept |
|---|---|
| PDF | URI hyperlinks and destinations on another page of the same PDF |
| HTML | Hyperlinks, element IDs and named anchors; relative links respect the document's base URL |
| Word | Explicit hyperlinks and bookmarks in extracted text |
| PowerPoint | Text and shape hyperlinks; named, first, last, next and previous slide targets |

A web link stays a link to the web. Daecore never loads its target and never runs an
action. It reports as left out:

- scripts in a PDF, and links that start a program or open another document;
- PDF links whose address can't be read;
- Word links made with field codes;
- PowerPoint actions it doesn't support.

A link to something that was left out leads nowhere. A bare web address or a path in the
text is treated as in a text document.

<a name="extraction-limits"></a>

## Limits

PDF, Word, PowerPoint and HTML files are read by the *decoder*, a separate process in a
sandbox. [Architecture](../architecture/README.md#the-parts-of-a-running-installation)
explains what it may do. While Daecore can't confirm that the sandbox holds, new and
changed files in these formats wait, and earlier passages stay searchable. `daecore doctor`
then names the cause.

What happens to a file that reaches a limit depends on the limit:

- **Time or memory:** the attempt failed. The earlier passages stay, and Daecore reads the
  file again later. The same happens when the decoder crashes.
- **Any other limit:** the file is left out, with the exact limit as the reason. Its earlier
  passages go too, so that the index matches the files. Daecore never indexes half a file as
  if it were whole.

The other files go on either way. At the end, Daecore counts the files it left out, and
`daecore sources` lists them.

| Limit | At most |
|---|---|
| PDF, DOCX or PPTX input | 64 MiB per file |
| HTML input | 16 MiB per file |
| PDF length | 2,000 pages |
| Presentation length | 1,000 slides |
| Expanded Office package | 128 MiB |
| One Office XML part | 8 MiB |
| Extracted text | 8 MiB per document |
| Start of the decoder | 30 seconds |
| Reading one file in the decoder | 30 seconds |
| Memory of the decoder | 512 MiB |
| The decoder's answer | 16 MiB |

Office files also have limits on the number and nesting of their parts, and PDFs on their
annotations. A file must stay within all the limits, so a small file can still reach one.
[Documents and indexing](../architecture/documents.md#parsing-has-explicit-resource-limits)
explains the limits that apply to every format.

## Related pages

- [Adding project documents](../project-documents.md): how to add, declare and leave out
  files.
- [`daecore sources`](cli.md#daecore-sources): shows what was left out of a file, and why.
- [Documents and indexing](../architecture/documents.md): how a file is read, cited and kept
  up to date.
- [PDF, Word, PowerPoint and HTML files are not read](../troubleshooting.md#pdf-word-powerpoint-and-html-files-are-not-read):
  what to do.
