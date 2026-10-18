<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/logo-dark.png">
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/logo-light.png" alt="Daecore" width="380">
</picture>

**One local-first memory shared across your AI agents.**

[![PyPI: daecore](https://img.shields.io/badge/PyPI-daecore-3775A9)](https://pypi.org/project/daecore/)
[![Python: 3.12–3.14](https://img.shields.io/badge/Python-3.12%E2%80%933.14-3776AB)](https://github.com/tuan-hg/daecore/blob/main/pyproject.toml)
[![CI workflow](https://img.shields.io/badge/CI-workflow-555555)](https://github.com/tuan-hg/daecore/actions/workflows/test.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/tuan-hg/daecore/blob/main/LICENSE)

[Quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md) ·
[Documentation](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) ·
[Evaluation](https://github.com/tuan-hg/daecore/blob/main/docs/evaluation.md)

Daecore keeps decisions, constraints and lessons available across your AI agents.
Agents search saved memories, imported notes and workspace documents together,
with a source for each result. When an agent corrects a saved memory, Daecore
preserves the earlier version and the reason.

## Example

<!-- readme-demo:start -->
```text
Claude Code · remember
  "Cedar preview builds publish directly to the live folder."
  created: mem_fbff8bf303dd92b9

Codex · supersede_memory(mem_fbff8bf303dd92b9)
  "Cedar preview builds run in a temporary directory."
  reason: A failed build must not replace the working site.
  replacement: mem_c0a5dd14e8844ced

Claude Code · recall("Where do Cedar preview builds run?")
  "Cedar preview builds run in a temporary directory."
  corrected: true

$ daecore search "Where do Cedar preview builds run?" --all --json
  owned_memory: Cedar preview builds run in a temporary directory.
  imported_memory: Check Cedar preview builds with a smoke test before publishing.
  corpus: Publish Cedar preview output only after the build checks pass.
  selection: ranking_degraded; reranker: unavailable

$ daecore search --inspect mem_c0a5dd14e8844ced --include-bodies --json
  previous: Cedar preview builds publish directly to the live folder.
  current:  Cedar preview builds run in a temporary directory.
  reason:   A failed build must not replace the working site.
```
<!-- readme-demo:end -->

Real output from a sample installation, with shortened tool calls and selected
response fields. The named agents are scripted roles; this CPU sample runs
without reranking. [Reproduce the example](https://github.com/tuan-hg/daecore/blob/main/assets/demo/README.md).

## Get started

```bash
pipx install daecore
daecore setup
```

Setup prepares the local models, connects the agents you select, and verifies
the service. It can also import existing Claude Code and Codex memories, with
your permission. Connecting an agent and importing its memory are separate
choices; the original files stay in place.

Open a new session in your connected agent and ask it to check Daecore's
`health` tool. The agent can then save and recall memories without a workspace.
To make project documents available too:

```bash
daecore add /path/to/project
```

Review the proposed files before approving. Adding a workspace indexes its
documents and keeps their source files in place. Automatic sync follows changes
to admitted documents and consented native-memory sources.

**Requirements:** Python 3.12–3.14, pipx, local non-synced storage, and access to
package and model downloads. A GPU is optional; setup chooses and verifies a
profile for the available hardware. Windows 11 x64 is supported. Linux and macOS
receive automated checks but have not been qualified for full operation.
See the [quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md)
for requirements, setup choices and troubleshooting.

<details>
<summary>Let an agent handle setup</summary>

Paste this into an agent that can run local commands:

```text
Install and set up Daecore using pipx. Check Python and pipx first.
Ask which agents to connect and which native-memory sources may be
imported. Review the setup plan before applying it; use setup --guide
for another MCP host. Add no workspace unless requested. Verify the
setup result and the agent's Daecore connection, and report any gaps.
```

</details>

## What agents can do

| Capability | How it helps |
|---|---|
| **Share memory across tools** | A decision saved by one agent is available to the others. Imported Claude Code and Codex notes join that shared memory, with their origin attached. |
| **Correct memory with history** | Agents can replace, annotate, merge or revert saved memories. Earlier versions and correction reasons remain available for inspection. Imported notes keep their source ownership. |
| **Find exact evidence** | Agents can browse and count memories or document passages by words, phrases, identifiers and dates, alongside relevance search. Authorship, import-source and link filters apply to memories only. |
| **Use documents alongside memory** | The same query can retrieve saved knowledge and passages from selected workspaces. Keyword and meaning-based search work together; supported GPU profiles add reranking. |
| **Inspect and manage what is kept** | Results identify their sources. Memory history, encrypted checkpoints, direct transfer and deliberate erasure provide ways to inspect, protect and remove saved information. |

For manual lookup and capture, the CLI also provides `daecore search` and
`daecore remember`, alongside commands for managing memory, workspaces and the
installation. The [CLI reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/cli.md)
and [agent tools](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md)
cover their respective interfaces.

## Connect an agent

Daecore works with compatible MCP agents. The built-in helpers automate
connection setup, install guidance through each host's supported instruction
channel, and manage checks, refreshes and removal. They use the same memory
tools available to other MCP clients.

Choose the helper for the host you want to connect:

| Host | Command |
|---|---|
| Claude Code | `daecore setup --host claude` |
| Codex | `daecore setup --host codex` |
| Cursor | `daecore setup --host cursor` |
| GitHub Copilot | `daecore setup --host copilot` |
| Other MCP agents | `daecore setup --guide` |

Other clients use the guide's local MCP connection entry. Add the shared
guidance through the host's instruction system where available; tool access
does not depend on a dedicated host helper. The helpers configure existing
applications rather than installing them. Native-memory import currently
supports Claude Code and Codex and is independent of the connection choice.

The [integration guides](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md)
explain the host differences, including Cursor's instruction hook and Copilot's
CLI and VS Code support.

## How it fits together

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/scope-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/scope-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/scope-dark.png">
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/scope-light.png" alt="Claude Code, Codex, Cursor and other compatible MCP agents share Daecore memory. The agent's workspace selection scopes document results, while saved and imported memories remain shared." width="880">
</picture>

Connected agents use MCP to ask Daecore for evidence and maintain shared memory.
Daecore runs retrieval and its models locally, searching saved and imported
memories alongside document passages.
An agent's workspace selection limits which documents it searches; memory
remains shared across the installation.
Each result retains its origin so the agent can inspect it and check the source
when currency matters.

[Architecture](https://github.com/tuan-hg/daecore/blob/main/docs/architecture/README.md)
explains search, memory, document indexing, storage and recovery.

## Privacy and limits

Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies.

Saved and imported memories are shared across your installation; workspaces scope documents, not memory.

Saved memory and retrieval data use encrypted local storage. Original source
files are not encrypted by Daecore. Query logs are encrypted per entry and kept
until deleted; forgetting a memory does not remove its query history.
Erasure can be previewed and cancelled during its 24-hour waiting period.
See [privacy and security](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md)
for retention, keys and what erasure covers.

Daecore finds passages and memories; it doesn't map code dependencies.
Agents decide what to save and retrieve; Daecore does not capture every
conversation automatically.
Retrieval can miss relevant evidence, and an indexed passage can lag behind
its source. The release models are English-focused. Document support covers
text formats; PDF, HTML and office files are not native inputs. See
[limitations](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md)
before relying on a particular format or operating environment.

## Evidence

On **development panels reused during model development**, dense retrieval
nDCG@10 rose from 0.44 to 0.56 over the base model across 925 answerable queries
and 82,719 passages; reranking precision@3 rose from 60% to 80% over the base
model on 873 answerable pools of 50 candidates. These are component comparisons
on mostly generated, model-judged data without a human reference panel. Both
models also lost ground on some public benchmarks. The
[retriever card](https://github.com/tuan-hg/daecore/blob/main/eval/retrieval/cards/embeddinggemma-300m-memory-retriever-v2.md),
[reranker card](https://github.com/tuan-hg/daecore/blob/main/eval/retrieval/cards/ettin-150m-memory-reranker-v1.md)
and [evaluation guide](https://github.com/tuan-hg/daecore/blob/main/docs/evaluation.md)
report methods, results and limits. These measurements do not establish that
agents make fewer mistakes or complete more tasks with Daecore.

## Contributing

Questions, bug reports and proposed changes are welcome in
[issues](https://github.com/tuan-hg/daecore/issues). Open an issue before starting
a substantial contribution so its scope can be discussed.

[Documentation](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) ·
[Security](https://github.com/tuan-hg/daecore/blob/main/SECURITY.md) ·
[Apache-2.0 license](https://github.com/tuan-hg/daecore/blob/main/LICENSE)
