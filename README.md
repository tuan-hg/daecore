<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo-dark.png">
    <source srcset="assets/brand/logo-light.png">
    <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/logo-light.png" alt="Daecore" width="380">
  </picture>
</p>

<h3 align="center">One local-first memory shared across your AI agents.</h3>

<div align="center">

[![MCP compatible](https://img.shields.io/badge/MCP-compatible-536556?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md)
[![Inference: local](https://img.shields.io/badge/Inference-local-536556?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md)
[![Python: 3.12–3.14](https://img.shields.io/badge/Python-3.12%E2%80%933.14-3776AB?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/pyproject.toml)
[![PyPI: daecore](https://img.shields.io/badge/PyPI-daecore-3775A9?style=flat-square)](https://pypi.org/project/daecore/)
[![CI workflow](https://img.shields.io/badge/CI-workflow-555555?style=flat-square)](https://github.com/tuan-hg/daecore/actions/workflows/test.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-555555?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/LICENSE)

[Quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md) ·
[Documentation](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) ·
[Evaluation](https://github.com/tuan-hg/daecore/blob/main/docs/evaluation.md)

</div>

Daecore keeps decisions, constraints and lessons available across sessions and
agents. Claude Code, Codex, Cursor and other compatible MCP agents can search
saved memories, imported notes and workspace documents together, with a source
for each result. Corrections carry forward with their history and reason intact.

## Get started

```bash
pipx install daecore
daecore setup
```

Setup prepares the local models, connects the agents you select, and verifies
the service. It can also import existing Claude Code and Codex memories, with
your permission. Connection and import are separate choices; original files
stay in place.

Open a new session in a connected agent and ask it to check Daecore's `health`
tool. The agent can then save and recall memories. To include project documents:

```bash
daecore add /path/to/project
```

Review the proposed files before approving. Automatic sync follows changes to
admitted documents and consented native-memory sources.

**Requirements:** Python 3.12–3.14, pipx, local non-synced storage, and access to
package and model downloads. A GPU is optional. Setup selects and verifies a
profile for the available hardware. Windows 11 x64 is supported; Linux and
macOS receive automated checks but have not been qualified for full operation.

The [quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md)
covers prerequisites, setup choices and the first connection check.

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

## Shared memory, scoped documents

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/brand/scope-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="assets/brand/scope-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/scope-dark.png">
  <source srcset="assets/brand/scope-light.png">
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/scope-light.png" alt="Claude Code, Codex, Cursor and other compatible MCP agents share Daecore memory. The agent's workspace selection scopes document results, while saved and imported memories remain shared." width="880">
</picture>

Saved and imported memories are shared across your installation; workspaces
scope documents, not memory. A workspace gives the agent a focused collection
of project documents while keeping previously saved knowledge available.

| Source | What becomes available |
|---|---|
| **Saved memory** | Decisions, constraints, corrections and lessons recorded by agents. |
| **Imported notes** | Consented Claude Code and Codex memories, with their origin attached. |
| **Workspace documents** | Searchable passages from selected project files. Original files stay in place. |

## Memory that can be maintained

### Keep corrections connected to the original

Agents can replace an outdated memory and record why it changed. They can also
add context, merge duplicates, retire information or undo a mistaken correction.
Earlier versions remain available for inspection. Imported notes keep their
source ownership, so a correction does not silently rewrite an external file.

### Retrieve evidence, then inspect it

Keyword and meaning-based search find memories and document passages together.
Supported GPU profiles add reranking to refine the candidate order. Results
identify their sources so an agent can follow the evidence and check the live
document when currency matters.

For precise questions, agents can browse and count by words, phrases,
identifiers and dates. Authorship, import-source and link filters apply to
memories only. Exact lookup complements relevance search when a known record
or a complete count is needed.

### Keep control of what is stored

Daecore runs its retrieval and models locally. Encrypted storage, inspectable
history, checkpoints, direct transfer and deliberate erasure support the
longer life of saved information. Sources and native-memory imports remain
explicit choices.

The [architecture guides](https://github.com/tuan-hg/daecore/blob/main/docs/architecture/README.md)
explain how search, memory, indexing and recovery fit together.

## Connect an agent

Built-in helpers configure the MCP connection, install persistent guidance
through each host's supported instruction channel, and manage connection
checks, refreshes and removal. Other compatible MCP clients use the same
memory tools through the connection guide.

| Host | Command |
|---|---|
| Claude Code | `daecore setup --host claude` |
| Codex | `daecore setup --host codex` |
| Cursor | `daecore setup --host cursor` |
| GitHub Copilot | `daecore setup --host copilot` |
| Other MCP agents | `daecore setup --guide` |

The helpers configure existing applications. Native-memory import currently
supports Claude Code and Codex and is independent of the connection choice.
For other clients, add the shared guidance through the host's instruction
system where available; a dedicated helper is not required for tool access.

See the [integration guides](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md)
for host differences, including Cursor's instruction hook and Copilot's CLI
and VS Code support.

## Privacy and operating limits

Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies.

| Area | Boundary |
|---|---|
| **Storage** | Saved memory and retrieval data use encrypted local storage. Daecore does not encrypt original source files. |
| **Query history** | Logs are encrypted per entry and kept until deleted. Forgetting a memory does not remove its query history. |
| **Erasure** | Deletion can be previewed and cancelled during its 24-hour waiting period. |
| **Capture** | Agents decide what to save and retrieve. Daecore does not capture every conversation automatically. |
| **Retrieval** | Relevant evidence can be missed, and indexed passages can lag behind their source. Release models are English-focused. |
| **Documents** | Native inputs are text formats. PDF, HTML and office files are not supported directly. Daecore finds passages and memories; it doesn't map code dependencies. |

[Privacy and security](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md)
covers retention, keys and erasure. The
[limitations guide](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md)
covers supported formats and operating environments.

## Evaluation

The release models are compared with their base models on **development panels
reused during model development**:

| Component | Measure | Base → fine-tuned | Panel |
|---|---|---|---|
| Dense retrieval | Ranking quality, nDCG@10 | 0.44 → 0.56 | 925 answerable queries; 82,719 passages |
| Reranking | Relevant results in the first three, precision@3 | 60% → 80% | 873 answerable pools of 50 candidates |

These are component comparisons on mostly generated, model-judged data without
a human reference panel. Both models also lost ground on some public
benchmarks. These measurements do not establish that agents make fewer mistakes
or complete more tasks with Daecore.

The [retriever card](https://github.com/tuan-hg/daecore/blob/main/eval/retrieval/cards/embeddinggemma-300m-memory-retriever-v2.md),
[reranker card](https://github.com/tuan-hg/daecore/blob/main/eval/retrieval/cards/ettin-150m-memory-reranker-v1.md)
and [evaluation guide](https://github.com/tuan-hg/daecore/blob/main/docs/evaluation.md)
report the methods, results and limits.

## Documentation

| Goal | Guide |
|---|---|
| Install and make the first connection | [Quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md) |
| Manage sources, sync and memory | [Everyday use](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md) |
| Change settings | [Configuration](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md) |
| Diagnose a problem or restore a checkpoint | [Troubleshooting](https://github.com/tuan-hg/daecore/blob/main/docs/troubleshooting.md) |
| Look up a command or agent tool | [CLI reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/cli.md) · [MCP reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md) |

Questions, bug reports and proposed changes are welcome in
[issues](https://github.com/tuan-hg/daecore/issues). Open an issue before starting
a substantial contribution so its scope can be discussed.

[Documentation index](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) ·
[Security](https://github.com/tuan-hg/daecore/blob/main/SECURITY.md) ·
[Apache-2.0 license](https://github.com/tuan-hg/daecore/blob/main/LICENSE)
