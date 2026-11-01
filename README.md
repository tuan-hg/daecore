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

Daecore keeps facts, preferences, plans, decisions and lessons available across
conversations and AI agents. Agents can search saved memories, imported notes and
workspace documents together, inspect the evidence, and correct what has changed.

It runs on your machine and connects through **MCP**, the protocol agents use
to call external tools. Claude Code, Codex, Cursor and other compatible agents
share the same memory.

## Get started

> **Before the first release:** Daecore is not yet published on PyPI. The package
> commands below describe the release installation and require both `daecore`
> and its compiled core package to be published.

The supported platform is **Windows 11 x64**, using **uv or pipx**.
Both can install Python 3.13 for Daecore while leaving your system Python unchanged.
Daecore runs on Python **3.12–3.14**; a system default of 3.15 is fine when
the installation selects a supported version as shown below.
Use local storage outside cloud-sync folders. A GPU is optional; setup checks
the available hardware and prepares an execution profile. The CPU profile
provides search without the GPU reranker.

<details open>
<summary><strong>Install uv on Windows</strong></summary>

Open PowerShell and install uv with
[WinGet](https://learn.microsoft.com/windows/package-manager/winget/):

```powershell
winget install --exact --id astral-sh.uv
```

Open a new terminal and check:

```powershell
uv --version
```

The [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)
has alternatives when WinGet is unavailable. Python does not need a separate installation.

</details>

**Install the release and run setup:**

```bash
uv tool install --python 3.13 daecore
daecore setup
```

uv supplies Python 3.13 if needed. If the command is not found after installation,
run `uv tool update-shell` and reopen the terminal.

<details open>
<summary><strong>Use pipx instead</strong></summary>

With pipx 1.12 or later:

```bash
pipx install --python 3.13 --fetch-python=missing daecore
daecore setup
```

The [quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#1-choose-an-installer)
covers prerequisites and PATH setup. Use one installation route at a time;
an existing installation can follow the [switching guide](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#switching-installers).

</details>

Setup downloads and verifies the local models, prepares the service, and
connects the agents you select. It can also import existing Claude Code and
Codex memories with your permission. Review the import selections separately
from the agent connections; original files stay in place.

**Check the connection:** open a new session in a selected agent and ask it to
call Daecore's `health` tool. Then follow the
[first-memory check](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#3-check-the-connection-and-first-memory)
to confirm that saved information is available in another session or agent.

Setup works from any directory. Adding that directory's documents is a separate
choice. Apple Silicon has a Metal profile with hosted installation and model
checks; Linux has portability checks. Windows remains the launch support target.
See [platform limits](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md#supported-operating-conditions)
for the Mac environment tested and its remaining limits.

<details open>
<summary>Let an agent handle setup</summary>

Paste this into an agent that can run local commands:

```text
Check whether the Daecore release is available before installing it.
Use uv or pipx with an explicitly supported Python version and follow the quickstart.
Ask which agents to connect and which agent memory sources may be imported.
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
| OpenCode | `daecore setup --host opencode` | [OpenCode](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/opencode.md) |
| Antigravity CLI | `daecore setup --host antigravity` | [Antigravity CLI](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/antigravity.md) |
| Other MCP agents | `daecore setup --guide` | [Manual connection](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md#setup-skill-and-other-mcp-hosts) |

The helpers configure applications already installed. Other compatible clients
can use the same tools; persistent instructions depend on the host. Copilot's
CLI loads the managed instructions, while its VS Code Agent Host is supported
for MCP tools. Memory imports currently support Claude Code and Codex.

## Shared memory, scoped documents

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/terminal/scope-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="assets/terminal/scope-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="assets/terminal/scope-dark.png">
  <source srcset="assets/terminal/scope-light.png">
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/terminal/scope-light.png" alt="Claude Code, Codex, Cursor and other MCP agents connect to one Daecore on your machine. Saved decisions and lessons and imported Claude Code and Codex memory are available in every workspace; workspace documents are scoped by the agent's workspace." width="854">
</picture>

Saved and imported memories are shared across your installation; workspaces
scope documents, not memory.

To add documents, preview the files in a project directory before indexing:

```bash
daecore add "C:/projects/cedar" --dry-run
daecore add "C:/projects/cedar"
```

Replace the path with your own directory. Automatic sync follows changes to
admitted documents and approved agent memory imports. Markdown, text markup
(reStructuredText, AsciiDoc and Org), PDF, Word and PowerPoint files are
discovered automatically, within the [extraction limits](https://github.com/tuan-hg/daecore/blob/main/docs/reference/document-formats.md).
Plain `.txt` files and logs need a [declared source](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md#workspace-sources-and-discovery).
Local HTML and structured files such as CSV and JSON use
[declared sources](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md#workspace-sources-and-discovery).

Indexing reports the work being done, with counts and timing beside the operation.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/terminal/ingestion-mobile-dark.png">
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px)" srcset="assets/terminal/ingestion-mobile-light.png">
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="assets/terminal/ingestion-dark.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/terminal/ingestion-light.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/terminal/ingestion-mobile-dark.gif">
  <source media="(max-width: 600px)" srcset="assets/terminal/ingestion-mobile-light.gif">
  <source media="(prefers-color-scheme: dark)" srcset="assets/terminal/ingestion-dark.gif">
  <source srcset="assets/terminal/ingestion-light.gif">
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/terminal/ingestion-light.gif" alt="Illustrated add flow: detect relevant files, review and confirm the workspace's 781 documents, classify 8,003 sections, embed 8,536 texts, and finish with 8,701 chunks in workspace 'cedar'." width="854">
</picture>

*Illustrated add flow using the counts from a measured add of one local workspace.
Playback is condensed; elapsed times are omitted.*

## Keep memory current

### Keep corrections connected to the original

Agents can replace an outdated memory with `correct_memory` and record why it changed. The same tool
also retires information and merges duplicates; agents can add context or undo a mistaken correction.
Earlier versions remain available for inspection. Imported notes keep their
source ownership, so a correction does not silently rewrite an external file.
`daecore memory health` lists the memories whose citations point at changed or
removed sources, ready to hand to an agent, and shows how saved memory is made up.

### Retrieve evidence, then inspect it

`recall` combines keyword and meaning-based search. Supported GPU profiles add
reranking to refine the candidate order. Results identify their sources, and
`inspect` opens the retained evidence and history. An agent can check the live
source when currency matters.

For exact selection and chronology, agents start with `browse`: list records by
words, phrases, identifiers, dates and other filters, or follow a topic's retained
revisions oldest first. `fetch_stats` counts and groups the same population.
Authorship, lifecycle and link filters apply to memories only. Use `recall`
when the question needs relevance ranking, and `inspect` for full evidence,
including an indexed file or heading. See the
[agent workflows](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md#choose-the-read-that-fits-the-question).

### Recover and maintain the installation

Checkpoints support recovery of an installation's saved state. Direct transfer
can move memory to an empty destination with approval at both ends. Neither
provides automatic synchronization between machines.

| Task | Command |
|---|---|
| Check service and indexing state | `daecore status` |
| Diagnose a problem | `daecore doctor` |
| See which memories need attention | `daecore memory health` |
| Update a published installation | `daecore update` |
| Check managed host configuration | `daecore setup --check` |
| Preview removal | `daecore uninstall --dry-run` |

Status shows recent agent activity, saved and imported memory, the documents in
each workspace, and the RAM, GPU memory and disk space Daecore uses, with a
warning when retained files need attention. Use `daecore status -v` for each
model, a breakdown of memory and disk use, tool use and those retained files.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/terminal/status-mobile-dark.png">
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px)" srcset="assets/terminal/status-mobile-light.png">
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="assets/terminal/status-dark.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/terminal/status-light.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/terminal/status-mobile-dark.gif">
  <source media="(max-width: 600px)" srcset="assets/terminal/status-mobile-light.gif">
  <source media="(prefers-color-scheme: dark)" srcset="assets/terminal/status-dark.gif">
  <source srcset="assets/terminal/status-light.gif">
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/terminal/status-light.gif" alt="Type daecore status to see two connected agent sessions with 145 tool calls in the last 24 hours, 1,645 saved memories, 910 imported memories, and two workspaces with 923 searchable files and 8,482 chunks in total." width="854">
</picture>

*Local installation snapshot; workspace names are anonymized. These are selected
sections of the full status output.*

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
| **Query history** | Agents' recall queries are kept in an encrypted log until you delete its files; a setting turns the log off. Memory erasure does not remove them. |
| **Erasure** | Deletion can be previewed and cancelled during its 24-hour waiting period. |
| **Capture** | Agents decide what to save and retrieve. Daecore does not capture every conversation automatically. |
| **Retrieval** | Relevant evidence can be missed, and indexed passages can lag behind their source. Release models are English-focused. |
| **Documents** | Markdown, plain text, PDF, local HTML, DOCX and PPTX. Extraction has [format and resource limits](https://github.com/tuan-hg/daecore/blob/main/docs/reference/document-formats.md); OCR and code-dependency mapping are outside scope. |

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

The passage classifier is optional and installed by default. Use
`daecore setup --without-classifier` for an initial setup without it, or
`daecore update --models --classifier install` / `remove` to change the choice.
Installation labels existing text in the background; stopping the progress
display leaves that work running. Removal clears derived labels and retry state,
keeps saved text and backups, and reclaims only model files no other runtime needs.
Agents then receive tools without classifier-specific options or fields.
Rolling back to a runtime that requires the classifier can label the text again.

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
