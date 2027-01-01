# Documentation

Daecore is one memory that all your AI agents share, kept on your device.
[How Daecore works](how-daecore-works.md) explains the basic ideas on one page,
and the words the other pages use.

The [quickstart](quickstart.md) shows how one agent can recall a decision
another recorded. Try it in a fresh session without mentioning Daecore.

Each connected agent decides [when to recall past work, what to remember
and when to correct the record](usage.md#recall-remember-and-correct).
[Connecting agents](integrations/README.md#shared-instructions) explains
how Daecore guides those choices.

If a decision looks outdated, [trace its history](architecture/memory.md#correct-the-claim-that-is-already-saved)
or [check the sources behind it](architecture/memory.md#review-flagged-memories).
For a command that failed, follow its `fix:` line or go to
[troubleshooting](troubleshooting.md).

These pages on `main` can describe changes ahead of the published package.
For a particular installation, choose its version tag in GitHub's branch menu
and open `docs/` at that tag. The [release notes](https://github.com/tuan-hg/daecore/releases)
list the published versions.

## Get started

- [Quickstart](quickstart.md): install, connect an agent and check a first memory.
- [Questions](questions.md): short answers about your agents, privacy, device and
  data.
- [Connecting agents](integrations/README.md): what setup changes in each agent
  app, capability discovery and the setup skill.
  - [Claude Code](integrations/claude-code.md)
  - [Codex](integrations/codex.md)
  - [Grok Build](integrations/grok.md)
  - [GitHub Copilot](integrations/copilot.md)
  - [OpenCode](integrations/opencode.md)
  - [Antigravity](integrations/antigravity.md)
  - [Devin](integrations/devin.md)
  - [Hermes](integrations/hermes.md)

## Guides

- [Everyday use](usage.md): how agents recall, remember and correct decisions, and
  how to check their work.
- [Adding project documents](project-documents.md): what is indexed, how to choose,
  and how to write documents that search finds.
- [Working with agent memory](agent-memory.md): what belongs where, and how the
  notes of Claude Code and Codex stay in sync.
- [Using Daecore in your own programs](programs.md): the connection file, a complete
  Python example and agent frameworks.
- [Installing, updating and removing](install.md): other installers, setup by an
  agent or a script, updates and removal.
- [Settings](configuring.md): the settings file, which files
  each workspace includes, and ignore rules.
- [Troubleshooting](troubleshooting.md): find a problem by its symptom.
- [Backing up and restoring memory](backup.md): the backups Daecore makes, your
  own ones, and how to go back to one.
- [Moving to another device](moving.md): export saved memories and add them on
  another device, or move Daecore's folder.
- [Erasing memory](erasure.md): preview and confirm permanent removal.

## Reference

- [CLI reference](reference/cli.md): every command and option.
- [MCP reference](reference/mcp-tools.md): every tool your agents can call.
- [Tool replies](reference/mcp-results.md): how agents select records and
  read replies.
- [Environment variables](reference/environment.md): settings for one run or for
  troubleshooting.
- [Document formats](reference/document-formats.md): which files Daecore reads, what
  it takes from them, and the limits.
- [Files and folders](reference/files.md): what Daecore keeps on your device, and what
  you may delete.
- [Approvals and unattended commands](reference/approvals.md): what each command asks,
  and how a script answers.

## How it works

- [How Daecore works](how-daecore-works.md): what it holds, the life of one
  memory, and the words these pages use.
- [Design principles](design-principles.md): the idea behind Daecore, and ten principles
  with their limits.
- [Privacy and security](privacy-and-security.md): what stays local, agent access,
  keys, logs and retained copies.
- [Limitations](limitations.md): tested systems and what Daecore does not do.
- [Evaluation](evaluation.md): what the published model measurements
  cover and how to read them.
- [Benchmarks](benchmarks/README.md): what each public benchmark tests and how to
  read the results.
  - [EnterpriseRAG-Bench](benchmarks/enterprise-rag-bench.md): document search
    compared with BM25 on 511,962 documents.
  - [DolphinBench](benchmarks/dolphinbench.md): an agent's work with years of messages,
    compared with other memory systems.
- [Architecture](architecture/README.md): the running parts, and how they work
  together.
  - [How search works](architecture/search.md): scope, ranking, fallbacks and
    exact reads.
  - [How memory works](architecture/memory.md): saving, corrections, recall returns and
    agent memory.
  - [Storage and recovery](architecture/storage.md): encryption, backups, moving
    memories and recovery after a failure.
  - [Documents and indexing](architecture/documents.md): discovery, parsing,
    document structure and sync.
  - [How discovery chooses files](architecture/discovery.md): which undeclared files
    enter the index, and how to read a decision.
  - [How chunking works](architecture/chunking.md): how documents become passages,
    and the alternatives left out.

## Contributing

- [Tests](https://github.com/tuan-hg/daecore/blob/main/docs/development/tests.md)
- [Installed verification](https://github.com/tuan-hg/daecore/blob/main/docs/development/installed-verification.md)
- [Storage internals](https://github.com/tuan-hg/daecore/blob/main/docs/development/storage-internals.md)
- [Schema versioning](https://github.com/tuan-hg/daecore/blob/main/docs/development/schema-versioning.md)
- [Dependency updates](https://github.com/tuan-hg/daecore/blob/main/docs/development/dependencies.md)
- [Releasing](https://github.com/tuan-hg/daecore/blob/main/docs/development/releasing.md)
- [Security reporting](https://github.com/tuan-hg/daecore/blob/main/SECURITY.md)
- [Release notes](../CHANGELOG.md)

Development guides are available in the source repository; they are not included
in installed packages or release source archives.
