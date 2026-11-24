<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo-dark.png">
    <source srcset="assets/brand/logo-light.png">
    <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/logo-light.png" alt="Daecore" width="423">
  </picture>
</p>

<h3 align="center">What one agent learns, every agent can build on.</h3>

<p align="center">One memory for all your AI agents.</p>

<div align="center">

[![MCP compatible](https://img.shields.io/badge/MCP-compatible-536556?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md)
[![Inference: local](https://img.shields.io/badge/Inference-local-536556?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md)
[![Python: 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/pyproject.toml)
[![Windows 11 x64](https://img.shields.io/badge/Windows_11-x64-3775A9?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md#supported-operating-conditions)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-555555?style=flat-square)](https://github.com/tuan-hg/daecore/blob/main/LICENSE)

[What agents can ask](#what-your-agents-can-ask) ·
[Get started](#get-started) ·
[Connect an agent](#connect-an-agent) ·
[Documentation](https://github.com/tuan-hg/daecore/blob/main/docs/README.md)

</div>

Why was this decision made? What was already tried and failed? What has changed
since? A new agent can read every file in your project and still miss the
answers, because they sit in earlier sessions, often with another agent.

Agents give better answers when they reason from the right context rather than
starting cold. Daecore gives them your project's context, in one shared memory
on your machine. Your agents save what is worth keeping, such as facts, preferences,
plans, decisions and lessons. The next agent, whichever app or model it runs on,
can find it, check it against the current sources and correct it with a reason,
so its suggestions and choices build on what your project already knows.
Daecore is built for agents to use and for you to
[inspect](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md#search-and-save).

Agents connect through **MCP**, the protocol they use to call external tools.
Claude Code, Codex, Cursor and other compatible agents share the same memory.

## What your agents can ask

Each row is a question a connected agent can answer, and the tool it uses.

| Question | What comes back |
|---|---|
| **What is already known about this?** | Ranked results from saved memories, agent memory and workspace documents, each naming its source. [`recall`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recall) |
| **How has this changed, and why?** | A correction keeps the version it replaced and the reason given, so its history can be traced. [`inspect`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#inspect) |
| **How is the memory made up?** | Exact counts split by author, date, state, workspace or link, one call per question, and the records behind each count, so no script is needed. [`fetch_stats`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#fetch_stats), [`browse`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#browse) |
| **What is connected to this?** | The memories, documents and headings an item cites or links to, and what refers back to it, such as the memories that rely on a file you plan to rename. [`explore_link`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#explore_link) |
| **Which saved knowledge rests on a source that changed?** | Memories whose cited files or passages changed, moved or disappeared, each flagged with the repair to make. [`recall`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recall), [`daecore memory health`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/cli.md#daecore-memory-health) |
| **What changed since the last session?** | The latest changes to saved memory and workspace documents, from any agent, newest first. [`recent_context`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recent_context) |

[Why it works this way](https://github.com/tuan-hg/daecore/blob/main/docs/design-decisions.md): the agent decides what changes, corrections keep their history, and a changed source calls for a check, not a rewrite.

## What to expect

| Area | What to know |
|---|---|
| **Platforms** | Tested on Windows 11 x64. macOS and Linux may work, but they have not been fully tested; see [platform limits](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md#supported-operating-conditions). |
| **Hardware** | A GPU is optional. Without one, search reranks its results on the CPU, much more slowly, and can time out on a busy machine, so a supported GPU is recommended. |
| **Downloads** | Daecore and its packages come from PyPI, the Python it runs on is fetched by uv, and its models come from [Hugging Face](https://huggingface.co/Daecore). |
| **Network** | Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies. Daecore itself goes online to install, update and prepare models, and for a release check against PyPI that you can [turn off](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md#local-processing-and-network-access). |
| **Your data** | Saved memory and indexes are stored encrypted under the Daecore home, normally `~/.daecore`. Daecore does not encrypt your original files, which stay where they are. |
| **Removal** | `daecore uninstall` keeps an encrypted memory bundle for a later setup; `daecore uninstall --purge` removes it and its keys permanently. See [uninstalling](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md#uninstalling). |

## Get started

> **Not yet on PyPI.** The commands below install the first release once it is published.

Install with **uv** or **pipx**. The `daecore` command runs on Python 3.12 or
newer; setup then fetches the Python Daecore runs on into a private folder,
leaving your system Python unchanged. Use local storage outside cloud-sync folders.

<details>
<summary><strong>Install uv on Windows</strong> (Click to expand)</summary>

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
uv tool install daecore
daecore setup
```

uv downloads a Python when it finds none. If your default Python is older than 3.12,
add `--python 3.14` to the install command. If the command is not found after
installation, run `uv tool update-shell` and reopen the terminal.

<details>
<summary><strong>Use pipx instead</strong> (Click to expand)</summary>

```bash
pipx install daecore
daecore setup
```

pipx installs Daecore on the Python it runs on. If that Python is older than 3.12,
use `pipx install --python 3.14 --fetch-python=missing daecore` with pipx 1.12 or later.

The [quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#1-choose-an-installer)
covers prerequisites and PATH setup. Use one installation route at a time;
an existing installation can follow the [switching guide](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#switching-installers).

</details>

Setup downloads and verifies the local models, prepares the service, and
connects the agents you select. It can also sync existing Claude Code and
Codex memory with your permission. Review the memory sources separately
from the agent connections; original files stay in place.

**Check the connection:** open a new session in a selected agent and ask it to
call Daecore's `health` tool. Then follow the
[first-memory check](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#3-check-the-connection-and-first-memory)
to confirm that saved information is available in another session or agent.

Setup works from any directory. Adding that directory's documents is a separate
choice.

<details>
<summary>Let an agent handle setup (Click to expand)</summary>

Paste this into an agent that can run local commands:

```text
Check whether the Daecore release is available before installing it.
Use uv or pipx with an explicitly supported Python version and follow the quickstart.
Ask which agents to connect and which agent memory sources to sync.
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
| Devin CLI | `daecore setup --host devin` | [Devin CLI](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/devin.md) |
| Hermes Agent | `daecore setup --host hermes` | [Hermes Agent](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/hermes.md) |
| Other MCP agents | `daecore setup --guide` | [Manual connection](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md#setup-skill-and-other-mcp-hosts) |

The helpers configure applications already installed. Other compatible clients
can use the same tools; persistent instructions depend on the host. Copilot's
CLI loads the managed instructions, while its VS Code Agent Host is supported
for MCP tools. Agent memory sync supports Claude Code and Codex.

## Shared memory, scoped documents

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/terminal/scope-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="assets/terminal/scope-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="assets/terminal/scope-dark.png">
  <source srcset="assets/terminal/scope-light.png">
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/terminal/scope-light.png" alt="Claude Code, Codex, Cursor and other MCP agents connect to one Daecore on your machine. Saved decisions and lessons and connected Claude Code and Codex memory are available in every workspace; workspace documents are scoped by the agent's workspace." width="854">
</picture>

Saved memories and connected agent memory are shared across your installation; workspaces
scope documents, not memory.

To add documents, preview the files in a project directory before indexing:

```bash
daecore add "C:/projects/cedar" --dry-run
daecore add "C:/projects/cedar"
```

Replace the path with your own directory. Automatic sync follows changes to
admitted documents and connected agent memory. Markdown, text markup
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
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/terminal/ingestion-light.gif" alt="Illustrated add flow: detect relevant files, review and confirm the workspace's 781 documents, embed 8,536 texts, and finish with 8,701 chunks in workspace 'cedar'." width="854">
</picture>

*Illustrated add flow using the counts from a measured add of one local workspace.
Playback is condensed; elapsed times are omitted.*

## Keep memory current

### Correct and retrieve

Agents replace an outdated memory with `correct_memory` and record why it
changed; the same tool retires information and merges duplicates, and a
mistaken correction can be undone. Agent memory stays owned by its agent app:
correcting a saved memory never rewrites that app's file.

For exact selection and chronology, agents start with `browse`; `recall` serves
questions that need relevance ranking, and `inspect` opens the full evidence,
including an indexed file or heading. An agent can check the live source when
currency matters. See the
[agent workflows](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md#choose-the-read-that-fits-the-question).
You can run the same search with `daecore search`, and open one result and its
history with `daecore search --inspect REF`.

### Recover and maintain the installation

Checkpoints recover an installation’s saved state. To move saved memories between
devices, run `daecore memory export [FOLDER]` and keep the six-word code apart
from the encrypted export file. On the other device, run `daecore memory import FILE`.
Import adds new memories and keeps this device’s copy of any exact match.
Before saving changes, each command shows a preview and asks for approval.
After approval, you can link projects to folders on this device. Repeating the same import adds no memories and offers any matching projects you left unlinked.
[Moving to another device](https://github.com/tuan-hg/daecore/blob/main/docs/moving.md) walks through both sides.

| Task | Command |
|---|---|
| Check service and indexing state | `daecore status` |
| Diagnose a problem | `daecore doctor` |
| See which memories need attention | `daecore memory health` |
| Update a published installation | `daecore update` |
| Check managed host configuration | `daecore setup --check` |
| Preview removal | `daecore uninstall --dry-run` |

Status shows recent agent activity, saved memories and agent memory, the documents in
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
  <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/terminal/status-light.gif" alt="Type daecore status to see two connected agent sessions with 145 tool calls in the last 24 hours, 1,645 saved memories, 910 agent memories, and two workspaces with 923 searchable files and 8,482 chunks in total." width="854">
</picture>

*Local installation snapshot; workspace names are anonymized. These are selected
sections of the full status output.*

Use Daecore's update command to manage its runtime. Keep personal host
instructions outside Daecore-managed sections, which updates can replace.

## Privacy and operating limits

| Area | Boundary |
|---|---|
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

Two published models run locally through ONNX Runtime. Daecore combines
EmbeddingGemma vectors with Rust/Tantivy keyword search and uses Ettin to rerank
the candidates, on a supported GPU or on the CPU.

Local inference requires no LLM API key. Any subscription or API costs for the
connected agent are separate.

| Model | Role | Published weights |
|---|---|---|
| EmbeddingGemma 300M | Meaning-based retrieval | [Hugging Face](https://huggingface.co/Daecore/embeddinggemma-300m-memory-ft-v2) |
| Ettin 150M | Candidate reranking | [Hugging Face](https://huggingface.co/Daecore/ettin-150m-memory-reranker-ft-v1) |

The following are **component measurements on development panels reused during
model development**:

| Component | Measure | Before fine-tuning | Daecore |
|---|---|---:|---:|
| [Retriever](https://huggingface.co/Daecore/embeddinggemma-300m-memory-ft-v2) | Ranking quality, nDCG@10 | 0.4418 | 0.5621 |
| [Reranker](https://huggingface.co/Daecore/ettin-150m-memory-reranker-ft-v1) | Relevant results in the first three, precision@3 | 59.76% | 80.03% |

The retriever panel contains 925 answerable queries over 82,719 passages; the
reranker comparison uses 873 answerable candidate pools.

These numbers measure the two models on their own. The data is mostly generated
and model-judged, without a human reference panel, and the models lose ground on
some public benchmarks. To see what Daecore does for your agents, connect them
and use it on a real project. The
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
