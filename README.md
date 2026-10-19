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
[![Windows 11 x64](https://img.shields.io/badge/Windows_11-x64-3775A9?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md#supported-operating-conditions)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-555555?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/LICENSE)

[Get started](#get-started) ·
[Connect an agent](#connect-an-agent) ·
[Documentation](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) ·
[Models and evaluation](#models-and-evaluation)

</div>

Daecore keeps decisions, preferences and lessons available as work moves between
sessions and AI agents. Agents can search saved memories, imported notes and
project documents together, inspect the evidence, and correct what has changed.

It runs on your machine and connects through **MCP**, the protocol agents use
to call external tools. Claude Code, Codex, Cursor and other compatible agents
share the same memory.

## Get started

> **Before the first release:** Daecore is not yet published on PyPI. The package
> commands below describe the release installation and require both `daecore`
> and its native companion to be published.

The supported setup is **Windows 11 x64**, **Python 3.12–3.14** and **pipx**.
Use local storage outside cloud-sync folders. A GPU is optional; setup checks
the available hardware and prepares an execution profile. The CPU profile
provides search without the GPU reranker.

<details>
<summary><strong>Install Python and pipx on Windows</strong></summary>

Open PowerShell. If Python 3.13 is not installed, install it with
[WinGet](https://learn.microsoft.com/windows/package-manager/winget/):

```powershell
winget install --exact --id Python.Python.3.13 --architecture x64
```

Alternatively, use the [64-bit Windows installer](https://www.python.org/downloads/windows/)
for Python 3.13. Close and reopen PowerShell, then check Python and install pipx:

```powershell
py -3.13 --version
py -3.13 -m pip install --user pipx
py -3.13 -m pipx ensurepath
```

Open a new terminal and run `pipx --version`. The
[quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#1-prepare-python-and-pipx)
covers existing Python installations and PATH problems.

</details>

**Install the release and run setup:**

```bash
pipx install --python 3.13 daecore
daecore setup
```

The explicit Python version keeps pipx from choosing an unsupported interpreter.
Python 3.12 or 3.14 can be selected instead if already installed.

Setup downloads and verifies the local models, prepares the service, and
connects the agents you select. It can also import existing Claude Code and
Codex memories with your permission. Review the import selections separately
from the agent connections; original files stay in place.

**Check the connection:** open a new session in a selected agent and ask it to
call Daecore's `health` tool. Then follow the
[first-memory check](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#3-check-the-connection-and-first-memory)
to confirm that saved information is available in another session or agent.

Setup works from any directory. Adding that directory's documents is a separate
choice. Linux and macOS currently have portability checks, without full
operational support. See [platform limits](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md#supported-operating-conditions).

<details>
<summary>Let an agent handle setup</summary>

Paste this into an agent that can run local commands:

```text
Check whether the Daecore release is available before installing it.
Use pipx with a supported Python version and follow Daecore's quickstart.
Ask which agents to connect and which native-memory sources may be imported.
Show the setup scope before applying it. Use setup --guide for another
MCP host. Add a workspace only when requested. Verify setup and the
agent's Daecore health tool, and report any incomplete checks.
```

</details>

## Connect an agent

Built-in helpers configure the MCP connection and the host's supported
instruction channel. They also check, refresh and remove their managed content
while preserving unrelated configuration.

| Agent | Setup command | Guide |
|---|---|---|
| Claude Code | `daecore setup --host claude` | [Claude Code](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/claude-code.md) |
| Codex | `daecore setup --host codex` | [Codex](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/codex.md) |
| Cursor | `daecore setup --host cursor` | [Cursor](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/cursor.md) |
| GitHub Copilot | `daecore setup --host copilot` | [Copilot CLI and VS Code](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/copilot.md) |
| Other MCP agents | `daecore setup --guide` | [Manual connection](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md#setup-skill-and-other-mcp-hosts) |

The helpers configure applications already installed. Other compatible clients
can use the same tools; persistent instructions depend on the host. Copilot's
CLI loads the managed instructions, while its VS Code Agent Host is supported
for MCP tools. Native-memory import currently supports Claude Code and Codex.

## Shared memory, scoped documents

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/brand/scope-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="assets/brand/scope-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/scope-dark.png">
  <source srcset="assets/brand/scope-light.png">
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/scope-light.png" alt="Claude Code, Codex, Cursor and other compatible MCP agents share Daecore memory. The agent's workspace selection scopes document results, while saved and imported memories remain shared." width="880">
</picture>

Saved and imported memories are shared across your installation; workspaces
scope documents, not memory.

To add documents, preview the files in a project directory before indexing:

```bash
daecore add "C:/projects/cedar" --dry-run
daecore add "C:/projects/cedar"
```

Replace the path with your own directory. Automatic sync follows changes to
admitted documents and consented native-memory sources. Markdown and plain text
are discovered automatically; structured files such as CSV and JSON use
[declared sources](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md#workspace-sources-and-discovery).

## Keep memory current

### Keep corrections connected to the original

Agents can replace an outdated memory with `supersede_memory` and record why it changed. They can also
add context, merge duplicates, retire information or undo a mistaken correction.
Earlier versions remain available for inspection. Imported notes keep their
source ownership, so a correction does not silently rewrite an external file.

### Retrieve evidence, then inspect it

`recall` combines keyword and meaning-based search. Supported GPU profiles add
reranking to refine the candidate order. Results identify their sources, and
`inspect` opens the retained evidence and history. An agent can check the live
source when currency matters.

For precise questions, agents can browse and count by words, phrases,
identifiers and dates. Authorship, import-source and link filters apply to
memories only. Exact lookup complements relevance search when a known record
or a complete count is needed.

### Recover and maintain the installation

Checkpoints support recovery of an installation's saved state. Direct transfer
can move memory to an empty destination with approval at both ends. Neither
provides automatic synchronization between machines.

| Task | Command |
|---|---|
| Check service and indexing state | `daecore status` |
| Diagnose a problem | `daecore doctor` |
| Update a published installation | `daecore update` |
| Check managed host configuration | `daecore setup --check` |
| Preview removal | `daecore uninstall --dry-run` |

Use Daecore's update command to manage its runtime. Keep personal host
instructions outside Daecore-managed sections, which updates can replace.
Normal uninstall retains an encrypted memory bundle for later setup;
[purge](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md#uninstalling)
permanently removes that retained data and key material.

## Privacy and operating limits

Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies.

| Area | Boundary |
|---|---|
| **Storage** | Saved memory and retrieval data use encrypted local storage. Daecore does not encrypt original source files. |
| **Query history** | Query logs and database query records have separate retention. Memory erasure does not purge all query history; a dedicated history-deletion command is not yet available. |
| **Erasure** | Deletion can be previewed and cancelled during its 24-hour waiting period. |
| **Capture** | Agents decide what to save and retrieve. Daecore does not capture every conversation automatically. |
| **Retrieval** | Relevant evidence can be missed, and indexed passages can lag behind their source. Release models are English-focused. |
| **Documents** | Native inputs are text formats. PDF, HTML and office files are not supported directly. Daecore finds passages and memories; it doesn't map code dependencies. |

[Privacy and security](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md)
covers retention, keys and erasure. The
[limitations guide](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md)
covers supported formats and operating environments.

## Models and evaluation

Three published models run locally through ONNX Runtime. Daecore combines
EmbeddingGemma vectors with Rust/Tantivy keyword search, uses Ettin to rerank
candidates on supported GPU profiles, and uses GLiClass to describe the role of
a passage, such as a decision or constraint. Classification does not establish
that a passage is true.

Local inference requires no LLM API key. Any subscription or API costs for the
connected agent are separate.

| Model | Role | Published weights |
|---|---|---|
| EmbeddingGemma 300M | Meaning-based retrieval | [Hugging Face](https://huggingface.co/Daecore/embeddinggemma-300m-memory-ft-v2) |
| Ettin 150M | Candidate reranking | [Hugging Face](https://huggingface.co/Daecore/ettin-150m-memory-reranker-ft-v1) |
| GLiClass | Passage classification | [Hugging Face](https://huggingface.co/Daecore/gliclass-knowledge-classifier-v2) |

The following are **component measurements on development panels reused during
model development**:

| Component | Measure | Before fine-tuning | Daecore |
|---|---|---:|---:|
| [Retriever](https://github.com/tuan-hg/daecore/blob/main/eval/retrieval/cards/embeddinggemma-300m-memory-retriever-v2.md) | Ranking quality, nDCG@10 | 0.4418 | 0.5621 |
| [Reranker](https://github.com/tuan-hg/daecore/blob/main/eval/retrieval/cards/ettin-150m-memory-reranker-v1.md) | Relevant results in the first three, precision@3 | 59.76% | 80.03% |
| [Classifier](https://github.com/tuan-hg/daecore/blob/main/eval/classifier/model-card.md) | Average precision across five passage roles | 0.7709 | 0.9676 |

The retriever panel contains 925 answerable queries over 82,719 passages; the
reranker comparison uses 873 answerable candidate pools. The classifier panel
contains 1,300 passages, and a trained word-feature baseline scores 0.9384.

The data is mostly generated and model-judged, without a human reference panel.
The retrieval models also lose ground on some public benchmarks. These results
measure components; improved agent task performance remains unproven. The
[evaluation guide](https://github.com/tuan-hg/daecore/blob/main/docs/evaluation.md)
links the methods, runtime qualifications and public-benchmark trade-offs.

## Documentation

| Goal | Guide |
|---|---|
| Install and make the first connection | [Quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md) |
| Manage sources, sync and memory | [Everyday use](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md) |
| Change settings | [Configuration](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md) |
| Diagnose a problem or restore a checkpoint | [Troubleshooting](https://github.com/tuan-hg/daecore/blob/main/docs/troubleshooting.md) |
| Understand storage, search and recovery | [Architecture](https://github.com/tuan-hg/daecore/blob/main/docs/architecture/README.md) |
| Look up a command or agent tool | [CLI reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/cli.md) · [MCP reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md) |

Questions, bug reports and proposed changes are welcome in
[issues](https://github.com/tuan-hg/daecore/issues). Open an issue before starting
a substantial contribution so its scope can be discussed.

[Documentation index](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) ·
[Security](https://github.com/tuan-hg/daecore/blob/main/SECURITY.md) ·
[Apache-2.0 license](https://github.com/tuan-hg/daecore/blob/main/LICENSE)
