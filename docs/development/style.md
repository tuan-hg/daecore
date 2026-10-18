# Documentation style

Write for someone using or changing Daecore. Address the reader as **you**.
Explain what happens, when a change takes effect, and what to do after a refusal.
Use ordinary words and short, concrete examples.

Keep the actor clear: agents recall evidence and maintain memory; the reader
connects agents, chooses sources and manages the installation. Describe manual
CLI lookup as a separate option rather than making it the main product story.

## Describe behavior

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

Saved and imported memories are shared across your installation; workspaces
scope documents, not memory. Query logs contain individually encrypted records
and remain until you delete them; forgetting a memory does not remove its query
history. Describe these limits wherever a workflow depends on them.

Describe tests and measurements by the behavior, data and hardware they actually
cover. Distinguish source checks from installed behavior, and measured results
from estimates. Do not present a source-only check as proof of an installed
upgrade or a private evaluation as a public reproduction recipe.

## Links and distribution

Link to existing pages and heading anchors. Public pages shipped in the source
archive must use repository URLs for development guides and evaluation material,
which are not included in that archive. Keep private material outside both links
and directory scans.

Run `python scripts/check_doc_links.py` and the reference scripts with `--check`
after a documentation change. Pass new Markdown paths to the link checker before
staging them. The [test guide](tests.md) describes the remaining checks.
