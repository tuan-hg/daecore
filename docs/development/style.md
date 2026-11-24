# Documentation style

Use a neutral, professional voice. Name Daecore, the component or the evaluation
as the actor; avoid first-person author language or wording that implies a
team. For example: “The evaluation measures retention” and “Daecore keeps
uncertain documents.”

Write for someone using or changing Daecore. Address the reader as **you** when
giving instructions.
Explain what happens, when a change takes effect, and what to do after a refusal.
Use ordinary words and short, concrete examples.

Keep the actor clear: agents recall evidence and maintain memory; the reader
connects agents, chooses sources and manages the installation. Describe manual
CLI lookup as a separate option rather than making it the main product story.

## Make the page easy to read

Readable layout is part of the documentation, including evaluation reports and
technical references. A correct page can still fail its reader if the point is
buried in dense prose.

- **Start with the purpose.** Explain what the page helps the reader do or
  understand. Put a result and its main limitation together near the top.
- **Give each section one job.** Use descriptive headings and short paragraphs.
  On a long page, add a compact set of links to the main tasks or sections.
- **Choose the right structure.** Use numbered steps for a procedure, bullets
  for independent choices, and a table for a comparison. Keep table cells short;
  put qualifications in prose next to the table.
- **Introduce terms before using them.** Explain the idea in ordinary words,
  then give the exact metric, field or command name. Avoid internal campaign
  vocabulary in an opening paragraph.
- **Keep detail close to its use.** Show the smallest useful example. Put long
  schemas and optional implementation detail in a reference section or a
  disclosure, while leaving prerequisites and material limits visible. A
  collapsed disclosure ends its summary with "(Click to expand)", so readers
  can tell it opens.
- **Use emphasis sparingly.** Bold a decision, result or important boundary.
  Avoid decorative badges, repeated warnings and bold text in every sentence.
- **Check the rendered page.** Inspect heading hierarchy, spacing, tables,
  code blocks and diagrams at wide and narrow widths. Source line wrapping
  does not break up a paragraph on the rendered page.

Preserve useful prose between tables and lists so the explanation still flows.
Aim for a page someone can scan first and then read comfortably in order.

## Describe behavior

Name each component by its purpose:

| Term | Meaning |
|---|---|
| Document extraction | Reading text and structure from PDF, HTML, Word and PowerPoint files |
| Compiled core | The `daecore-core` package that supplies storage and search components |
| Agent memory | Memory Daecore connects to and syncs from Claude Code or Codex |

In terminal text, use “connect” for granting access and “sync” for updating
the local copy. Reserve “import” for adding saved memories from an export
file with `daecore memory import`.

Avoid using “native” as a general feature label. Keep exact package names,
paths and stored identifiers, such as `_native` and `native_text`, when referring
to those technical contracts. A PDF's existing text layer is distinct from OCR.

Keep implementation vocabulary in code references when it helps a developer
find the owner. In explanatory prose, use the settings file, saved memory,
retrieval index or running service instead of internal design labels. Avoid
internal decision codes, work-stage labels, private project names and private
planning links.

Keep settings and their timing on [configuring](../configuring.md). Link to that
page from workflows instead of maintaining another settings table. Use the
[CLI](../reference/cli.md), [environment](../reference/environment.md) and
[MCP](../reference/mcp-tools.md) references for the interfaces they describe.
Edit their source definitions and run the corresponding scripts to refresh them.

Do not copy changing tool counts, model sizes, schema numbers or benchmark
headlines into explanatory prose. Link to the source owner or qualified evidence,
or derive the value in a checked reference. Literal command arguments and stable
behavioral limits can be necessary to explain a contract.

## State boundaries plainly

Retrieval and model inference run on your machine. Connected agents receive the
evidence Daecore returns and handle it under their own settings and provider
policies. Avoid claims that no information can leave the machine.

Saved memories and connected agent memory are shared across your installation; workspaces
scope documents, not memory. Query logs contain individually encrypted records
and remain until you delete them; forgetting a memory does not remove its query
history. Describe these limits wherever a workflow depends on them.

Describe tests and measurements by the behavior, data and hardware they actually
cover. Distinguish source checks from installed behavior, and measured results
from estimates. Do not present a source-only check as proof of an installed
upgrade or a private evaluation as a public reproduction recipe.

## Links and distribution

Link to existing pages and heading anchors. Public pages shipped in the source
archive must use repository URLs for development guides, which are not included
in that archive. Keep private material outside both links
and directory scans.

Use stable file or section links and dated descriptions instead of Git commit
hashes in documentation. Exact revision identities belong in machine-readable
evidence records. Keep content checksums when they are required to verify
artifacts; label what each checksum identifies.

Run `python scripts/check_doc_links.py` and the reference scripts with `--check`
after a documentation change. Pass new Markdown paths to the link checker before
staging them. The [test guide](tests.md) describes the remaining checks.
