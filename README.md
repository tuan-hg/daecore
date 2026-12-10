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

[![MCP compatible](https://img.shields.io/badge/MCP-compatible-0F9488?style=flat&labelColor=101714&logo=modelcontextprotocol&logoColor=white)](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md)
[![Models: 100% local](https://img.shields.io/badge/Models-100%25_local-7E57C2?style=flat&labelColor=101714&logo=onnx&logoColor=white)](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md#local-processing-and-network-access)
[![Tests on main](https://img.shields.io/github/actions/workflow/status/tuan-hg/daecore/tests.yml?branch=main&event=push&style=flat&labelColor=101714&logo=data:image%2Fsvg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZD0iTTkgMi41aDZNMTAgMi41djYuNkw0LjQgMTkuMWExLjYgMS42IDAgMCAwIDEuNCAyLjRoMTIuNGExLjYgMS42IDAgMCAwIDEuNC0yLjRMMTQgOS4xVjIuNSIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIvPjxwYXRoIGQ9Ik03IDE0LjVoMTBsMi42IDQuNmExLjYgMS42IDAgMCAxLTEuNCAyLjRINS44YTEuNiAxLjYgMCAwIDEtMS40LTIuNHoiIGZpbGw9IiNmZmYiLz48L3N2Zz4%3D&label=Tests)](https://github.com/tuan-hg/daecore/actions/workflows/tests.yml?query=branch%3Amain)
[![PyPI version](https://img.shields.io/pypi/v/daecore?style=flat&labelColor=101714&color=3775A9&logo=pypi&logoColor=white&label=PyPI)](https://pypi.org/project/daecore/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-FFD43B?style=flat&labelColor=101714&logo=python&logoColor=white)](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#requirements)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-6C7A89?style=flat&labelColor=101714)](https://github.com/tuan-hg/daecore/blob/main/LICENSE)

[Ask your agents](#ask-your-agents) ·
[Get started](#get-started) ·
[Connect an agent](#connect-an-agent) ·
[Documentation](https://github.com/tuan-hg/daecore/blob/main/docs/README.md)

</div>

Why was this decision made? What was already tried? What has changed since? A
new agent can read every file in your project and still miss the answers,
because they are buried in earlier sessions, often in a different tool.

Daecore puts one shared, local memory on disk behind Claude Code, Codex, and
other MCP-compatible agents. Agents save facts, preferences, plans, decisions,
and insights, then search them alongside your indexed docs. Any agent can pull
up what another saved, check it against the current source, and correct
outdated entries with a reason.

Indexing and retrieval run entirely on your machine with no LLM API keys, no
background model calls, and no cloud dependencies. The agent you are already
running does the reasoning, and Daecore keeps the record straight.

## Ask your agents

Ask in your own words; your agent calls
[Daecore's tools](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md#choose-the-read-that-fits-the-question)
to answer. Agents do more than search this memory: they list every match, count
what each agent saved, trace how a decision changed and what it rests on, and
find the memories that need a second look. For example:

| You ask | What Daecore returns |
|---|---|
| **"Why did we pick Postgres?"** | The saved decision and its reason, ranked with matching passages from your documents, each naming its source. [`recall`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recall) |
| **"Has the upload limit changed since Codex saved it?"** | Every version of the memory, the reason given for each correction, and which agent made it. [`inspect`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#inspect) |
| **"What has each agent saved this month?"** | Exact counts by agent app, date or state, with the records behind every count. [`fetch_stats`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#fetch_stats) · [`browse`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#browse) |
| **"What relies on the job-queue decision before I change it?"** | The memories, documents and headings that cite or link to it, and what links to those in turn. [`explore_link`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#explore_link) |
| **"Which of our memories rest on a document that changed?"** | Memories whose cited document or passage changed, moved or disappeared, counted and listed in review order with suggested repairs. The agent checks the source before relying on a flagged memory and follows the queue to the end on a review pass. [`health`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#health) · [`browse`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#browse) |
| **"What changed while I was away?"** | New, corrected and retired memories and changed documents, from every agent, newest first. [`recent_context`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recent_context) |

Every tool, by the job it does:

| Agents can | Tools |
|---|---|
| Search memory and documents by meaning | [`recall`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recall) |
| List and count exact matches | [`browse`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#browse) · [`fetch_stats`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#fetch_stats) |
| Read one record, its history and its links | [`inspect`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#inspect) · [`explore_link`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#explore_link) |
| Catch up on what changed | [`recent_context`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recent_context) |
| Save a memory or add a note to one | [`remember`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#remember) · [`annotate_memory`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#annotate_memory) |
| Correct a memory, repair its citations or undo a mistaken correction | [`correct_memory`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#correct_memory) · [`update_citations`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#update_citations) · [`revert_correction`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#revert_correction) |
| Check the service and the memories that need review | [`health`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#health) |

[Why it works this way](https://github.com/tuan-hg/daecore/blob/main/docs/design-decisions.md): the agent decides what changes, corrections keep their history, and a changed source calls for a check, not a rewrite.

## What to expect

| Area | What to know |
|---|---|
| **Platforms** | Tested on Windows 11 x64, macOS on Apple silicon and Linux x64: every change runs the full test suite on all three. Intel Macs and ARM or musl Linux, such as Alpine, cannot complete setup yet, and setup on Linux needs a desktop keyring; see [platform limits](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md#tested-systems-and-operating-conditions). |
| **Hardware** | A supported GPU is recommended: setup runs the models with CUDA on NVIDIA GPUs, Vulkan on AMD and Intel GPUs, or Metal on Apple silicon. Without one, the models run on the CPU: search still works, but much more slowly, and can time out on a busy machine. |
| **Memory** | On the CPU, the two models hold about 1.8 GiB, and the service adds its own. With CUDA, Daecore holds about 0.7 GiB at rest, plus 1.8 GiB of GPU memory. |
| **Downloads and disk** | For CPU or Vulkan, about 1.6 GiB to download and 1.8 GiB on disk, most of it the two models. For CUDA, about 3.3 GiB and 4.4 GiB, because it brings its own CUDA libraries. |
| **Network** | Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies. Daecore itself goes online to install, update and download models, and to check PyPI for new releases, a check you can [turn off](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md#local-processing-and-network-access). |
| **Your data** | Memory and indexes are stored encrypted in Daecore's folder, normally `~/.daecore`. Your original files stay where they are, and Daecore does not encrypt them. |
| **Capture** | Agents know when to use memory: the instructions setup installs tell them to check it before a new question, save settled decisions, reasons and lessons as they work, and correct what no longer holds. Memory holds only what your agents choose to keep. |
| **Language** | The models are English-focused. |

These figures were measured on Windows 11 x64, the download and disk sizes for
an empty installation. Packages come from PyPI and the models from
[Hugging Face](https://huggingface.co/Daecore); the download sizes leave out the
Python that uv fetches for Daecore, and CUDA does not use an installed CUDA
toolkit. With CUDA, the service peaked at about
1.2 GiB and its model processes at about 1.3 GiB. Setup checks memory before it
downloads the models, and waits while other programs hold the memory it needs.

[Privacy and security](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md)
covers the query log, keys, retention and erasure, and the
[limitations guide](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md)
covers what search can miss, formats and operating conditions.

## Get started

Daecore is tested on Windows, macOS and Linux. Install it with one command, then
run setup. On macOS or Linux:

```bash
curl -LsSf https://raw.githubusercontent.com/tuan-hg/daecore/main/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/tuan-hg/daecore/main/install.ps1 | iex
```

The installer installs [uv](https://docs.astral.sh/uv/) if it is missing,
installs Daecore with uv and puts the `daecore` command on your PATH. Then open
a new terminal and run setup:

```bash
daecore setup
```

<details open>
<summary><strong>Install it yourself instead</strong></summary>

No uv yet? Get it with your package manager or its own installer:

```bash
brew install uv   # macOS or Linux, with Homebrew
```

```powershell
winget install --exact --id astral-sh.uv   # Windows
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # macOS or Linux
```

Then install Daecore with uv; if `daecore` is not found afterwards, run
`uv tool update-shell`:

```bash
uv tool install daecore
daecore setup
```

Or with pipx; if `daecore` is not found afterwards, run `pipx ensurepath`:

```bash
pipx install daecore
daecore setup
```

pipx installs Daecore on the Python it runs on. If that Python is older than 3.12,
use `pipx install --python 3.14 --fetch-python=missing daecore` with pipx 1.12 or
later. Use one installer at a time; the
[quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#switching-installers)
covers switching.

</details>

Setup downloads and verifies the models, prepares the background service and
connects the agents you choose. It asks separately whether to sync existing
Claude Code and Codex memory; the original files stay in place. When it finishes,
you should see **Ready on this device**.

> [!TIP]
> If `daecore` is not found after installing, run `uv tool update-shell`, or
> `pipx ensurepath` if you used pipx, then reopen the terminal. A terminal in
> VS Code or another editor keeps the PATH the editor started with, so close
> every window of the editor and start it again. If your default Python is
> older than 3.12, add `--python 3.14` to the install command.

**Check the connection:** open a new session in a connected agent and ask it to
call Daecore's `health` tool. Then follow the
[first-memory check](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#3-check-the-connection-and-first-memory)
to confirm that a saved memory reaches a fresh session or another agent.

<details>
<summary>Let an agent handle setup (Click to expand)</summary>

Paste this into an agent that can run local commands:

```text
Install and set up Daecore (https://github.com/tuan-hg/daecore) on this
machine. Daecore is a local memory that all my AI agents share. Follow its
quickstart, and these steps where they say more:
https://raw.githubusercontent.com/tuan-hg/daecore/main/docs/quickstart.md

1. Skip this step if `daecore --version` works. Otherwise install the
   `daecore` command as the quickstart describes, with uv unless I already
   use pipx. If your shell then cannot find `daecore`, its PATH is stale:
   run the command by its full path, and do not install it again.
2. Ask me which agents to connect (`daecore setup --help` lists them),
   tell me what setup will change, and wait for my approval.
3. Run setup with one `--host` per agent, such as
   `daecore setup --host claude --host codex --yes`. For an agent that is
   not listed, follow `daecore setup --guide` afterwards. Leave memory
   sync and workspaces for me to decide later.
4. Setup downloads large models, so give it a long timeout. If it is cut
   off or does not finish, do what any `fix:` line says and run the same
   command again; it continues from the steps that finished.
5. Report whether setup ended with "Ready on this device", and any check
   that did not pass. Then tell me to start a new session in each connected
   agent and ask it to call Daecore's `health` tool.
```

</details>

## Connect an agent

Setup's helpers write each agent's MCP connection and the instructions it loads
at the start of a session. `daecore setup --check`, `daecore update` and
`daecore uninstall` keep that content current or remove it, leaving the rest of
your configuration alone.

| Agent | Setup command | Guide |
|---|---|---|
| Claude Code | `daecore setup --host claude` | [Claude Code](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/claude-code.md) |
| Codex | `daecore setup --host codex` | [Codex](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/codex.md) |
| Grok Build (Cursor) | `daecore setup --host cursor` | [Grok Build](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/cursor.md) |
| GitHub Copilot | `daecore setup --host copilot` | [Copilot CLI and VS Code](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/copilot.md) |
| OpenCode | `daecore setup --host opencode` | [OpenCode](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/opencode.md) |
| Antigravity CLI | `daecore setup --host antigravity` | [Antigravity CLI](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/antigravity.md) |
| Devin CLI | `daecore setup --host devin` | [Devin CLI](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/devin.md) |
| Hermes Agent | `daecore setup --host hermes` | [Hermes Agent](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/hermes.md) |
| Other MCP agents | `daecore setup --guide` | [Manual connection](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md#setup-skill-and-other-mcp-hosts) |

The helpers configure apps that are already installed. Other MCP clients can use
the same tools; whether they load Daecore's instructions depends on the agent.
Copilot's CLI loads them, while its VS Code Agent Host uses the tools only. Agent
memory sync supports Claude Code and Codex.

## Add project documents

`daecore add` registers a project folder with Daecore as a workspace. Daecore
then finds its documents, indexes them and follows their changes, so your agents
can search them alongside memory. Saved memories and connected agent memory are
shared across your installation; workspaces scope documents, not memory.

Add the folder you are in:

```bash
cd <workspace>
daecore add
```

Or name the folder from anywhere:

```bash
daecore add <path>
```

Before indexing, `add` shows the files it found and asks you to approve.

Markdown, reStructuredText, AsciiDoc, Org, PDF, Word (`.docx`) and PowerPoint
(`.pptx`) files are found automatically, within the
[extraction limits](https://github.com/tuan-hg/daecore/blob/main/docs/reference/document-formats.md).
Plain `.txt` files, logs, local HTML and records such as CSV and JSON need a
[declared source](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md#workspace-sources-and-discovery).

> [!NOTE]
> Adding a workspace also connects that project's Claude Code memory at the next
> sync, unless you disconnected it or left it unticked in setup.

## Models

Daecore runs two fine-tuned models on your machine through ONNX Runtime, on a
supported GPU or on the CPU, so search needs no LLM API key:

- [EmbeddingGemma 300M](https://huggingface.co/Daecore/embeddinggemma-300m-memory-ft-v2)
  finds passages by meaning. Gemma Terms of Use.
- [Ettin 150M](https://huggingface.co/Daecore/ettin-150m-memory-reranker-ft-v1)
  reranks the candidates. Apache-2.0.

Search combines the embedding model with keyword search, then the reranker orders
the results. Each model card covers its training and its results against the
original model; the
[evaluation guide](https://github.com/tuan-hg/daecore/blob/main/docs/evaluation.md)
explains what those results measure. Any subscription or API costs for your
agents are separate.

## Intelligence improves. Context should compound.

I want the experience I gain working with all AI agents to accumulate. A smarter model can help me see new possibilities, but it can’t know on its own what I’ve already tried, what surprised me, or what changed my mind. I built Daecore to give that experience a lasting home. A lesson I learn with one agent today can still shape how another helps me months from now, even after I’ve changed models or tools.

The personal superintelligence I envision would build on a memory that grows for as long as I work with AI. It would preserve what still matters and let me revise what no longer holds. As models get more capable, they could draw on a deeper understanding of what I value, how I work, and what I’ve learned along the way. Daecore is my first step toward that future.

## Documentation

| Goal | Guide |
|---|---|
| Install and make the first connection | [Quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md) |
| Save, search, add documents, sync and update | [Everyday use](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md) |
| Change settings | [Settings](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md) |
| Find a problem by its symptom | [Troubleshooting](https://github.com/tuan-hg/daecore/blob/main/docs/troubleshooting.md) |
| Move memories to another device | [Moving to another device](https://github.com/tuan-hg/daecore/blob/main/docs/moving.md) |
| Understand storage, search and recovery | [Architecture](https://github.com/tuan-hg/daecore/blob/main/docs/architecture/README.md) |
| Look up a command or agent tool | [CLI reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/cli.md) · [MCP reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md) |

Questions, bug reports and proposed changes are welcome in
[issues](https://github.com/tuan-hg/daecore/issues). Open an issue before starting
a substantial contribution so its scope can be discussed.

[Documentation index](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) ·
[Security](https://github.com/tuan-hg/daecore/blob/main/SECURITY.md) ·
[Apache-2.0 license](https://github.com/tuan-hg/daecore/blob/main/LICENSE)
