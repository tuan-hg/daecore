# Documentation

Start with [first use](quickstart.md). Use [settings and workspace sources](configuring.md)
for configuration, and [troubleshooting](troubleshooting.md) when something fails.

## Using Daecore

- [First use](quickstart.md): install, connect an agent and make a first query.
- [Ongoing use](usage.md): searching, saving, synchronization, updates and removal.
- [Settings and workspace sources](configuring.md): settings, source selection and ignore rules.
- [Privacy and security](privacy-and-security.md): local processing, agent access, keys, logs and retained copies.
- [Troubleshooting](troubleshooting.md): diagnose failures and follow repair steps.
- [Moving to another device](moving.md): export saved memories and add them on another device, or move Daecore's folder.
- [Intentional erasure](erasure.md): preview and confirm permanent memory removal.
- [Limitations](limitations.md): supported boundaries and non-goals.
- [Evaluation and evidence](evaluation.md): model-card populations, limits and a public parser-equivalence rerun.
- [Writing retrievable documents](usage.md#writing-retrievable-documents): focused notes and useful context.

## Host connections

Read the [shared integration guide](integrations/README.md) for host instructions,
capability discovery and the setup skill.

- [Claude Code](integrations/claude-code.md)
- [Codex](integrations/codex.md)
- [Cursor](integrations/cursor.md)
- [GitHub Copilot](integrations/copilot.md)
- [OpenCode](integrations/opencode.md)
- [Antigravity CLI](integrations/antigravity.md)
- [Devin CLI](integrations/devin.md)
- [Hermes Agent](integrations/hermes.md)

## Reference

- [CLI](reference/cli.md)
- [Document formats and extraction limits](reference/document-formats.md)
- [Environment variables](reference/environment.md)
- [MCP tools](reference/mcp-tools.md)
- [MCP reply contracts](reference/mcp-results.md)
- [Approvals and unattended commands](reference/approvals.md)

## How it works and how to contribute

- [Why Daecore works this way](design-decisions.md): the design decisions that set Daecore apart, and the tradeoff each one makes.
- [Architecture](architecture/README.md)
- [How search works](architecture/search.md): scope, ranking, fallbacks and exact reads.
- [How memory works](architecture/memory.md): saving, publication, corrections, lifecycle and imports.
- [Storage and recovery](architecture/storage.md): encryption, checkpoints, transfer and failure recovery.
- [Documents and indexing](architecture/documents.md): discovery, parsing, document structure and synchronization.
- [How admission works](architecture/admission.md): which discovered files enter the index, and why uncertain ones stay.
- [How chunking works](architecture/chunking.md): how documents become passages, and the alternatives left out.
- [Tests](https://github.com/tuan-hg/daecore/blob/main/docs/development/tests.md)
- [Schema versioning](https://github.com/tuan-hg/daecore/blob/main/docs/development/schema-versioning.md)
- [Dependency updates](https://github.com/tuan-hg/daecore/blob/main/docs/development/dependencies.md)
- [Security reporting](https://github.com/tuan-hg/daecore/blob/main/SECURITY.md)
- [Release notes](../CHANGELOG.md)

Development guides are available in the source repository;
they are not included in installed packages or release source archives.
