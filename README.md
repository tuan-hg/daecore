<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo-dark.png">
    <source srcset="assets/brand/logo-light.png">
    <img src="https://raw.githubusercontent.com/tuan-hg/daecore/main/assets/brand/logo-light.png" alt="Daecore" width="320">
  </picture>
</p>

<h3 align="center">What one agent learns, every agent can build on.</h3>

<p align="center">Local, encrypted memory that Claude&nbsp;Code, Codex and other supported agents share via&nbsp;MCP.</p>

<div align="center">

[![Models: 100% local](https://img.shields.io/badge/Models-100%25_local-7E57C2?style=flat&labelColor=101714&logo=onnx&logoColor=white)](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md#local-processing-and-network-access)
[![CI on main](https://img.shields.io/github/actions/workflow/status/tuan-hg/daecore/tests.yml?branch=main&event=push&style=flat&labelColor=101714&logo=github&logoColor=white&label=CI)](https://github.com/tuan-hg/daecore/actions/workflows/tests.yml?query=branch%3Amain)
[![PyPI version](https://img.shields.io/pypi/v/daecore?style=flat&labelColor=101714&color=3775A9&logo=pypi&logoColor=white&label=PyPI)](https://pypi.org/project/daecore/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-FFD43B?style=flat&labelColor=101714&logo=python&logoColor=white)](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md#requirements)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-6C7A89?style=flat&labelColor=101714)](https://github.com/tuan-hg/daecore/blob/main/LICENSE)

**[Get started](#get-started)** ·
[How it works](#a-memory-that-evolves-as-you-work) ·
[Benchmarks](https://github.com/tuan-hg/daecore/tree/main/docs/benchmarks) ·
[Docs](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) ·
[Releases](https://github.com/tuan-hg/daecore/releases)

**Intelligence improves. Context&nbsp;should&nbsp;compound.**

Daecore is a collective memory that outlives any one agent or&nbsp;model.<br>
You and your agents build it together, preserving experience, discoveries, insight and reasoning.

A model released this morning can draw on years&nbsp;of&nbsp;your&nbsp;work.

</div>

---

<a name="a-memory-that-evolves-with-your-work"></a>

## A memory that evolves as you work

**Your agents maintain this shared memory without waiting for you to ask.**
They can recall why you chose an approach, remember what an experiment
revealed and correct an earlier conclusion when new evidence overturns it.

Daecore guides those choices with
[specialized instructions and tool descriptions](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md#shared-instructions).
It doesn't automatically record conversations or use hooks to force
memory calls.

- **Switch tools or models without starting over.** A new agent can pick up
  the reasoning behind a decision, including the alternatives you ruled out,
  without access to the original conversation.

- **Trace decisions back to their sources.** A single search can return a
  saved decision alongside the exact passage in your project documentation
  that informed it.

- **Know when the evidence changes.** When a cited passage or line of code
  changes, Daecore flags the saved decision and shows the old and new wording.
  Your agents can check whether the underlying requirement changed or someone
  simply reworded it.

- **Change your mind without losing the history.** When an agent corrects a
  decision, the new guidance takes its place in search. The original remains
  available, along with who changed it, when and why.

- **Build on what your agents already remember.** Claude Code and Codex
  maintain their own memory files as you work. With your permission, Daecore
  keeps a copy in sync so your other agents can search them too.

Two fine-tuned search models run locally on your machine. Your memory and
indexes are encrypted at rest. Search requires no LLM API key.

[Explore the design principles behind Daecore](https://github.com/tuan-hg/daecore/blob/main/docs/design-principles.md)

## Benchmarks

Two public benchmarks put Daecore's memory and its search to the test. Neither was
used to tune its search or its models.

### An agent with years of memory

[DolphinBench](https://github.com/mem0ai/dolphinbench),
made by Mem0, gives an agent 600 requests, such as an email to write or an
evening to plan. What the agent needs to know was said months or years earlier,
somewhere in 13,539 old messages. A test passes only if the agent takes the right
action with every detail right.

| Memory | Tests passed, of 600 | Share |
|---|---:|---:|
| **Daecore with automatic search** | **472** | **78.7%** |
| **Daecore as installed** | **453.5** | **75.6%** |
| Mem0 | 424 | 70.7% |
| Hindsight | 417 | 69.5% |
| Honcho | 411 | 68.5% |
| Hermes's own memory | 394 | 65.7% |
| Supermemory | 355 | 59.2% |

Every row uses the same agent, Hermes with GPT-5.6 Luna. As installed, Daecore is
what `daecore setup` gives you, and the agent decides when to look. That score is
the average of two runs. For automatic search, a plugin written for this benchmark
searched Daecore with every request. Daecore's runs are self-tested, and the other
rows are the benchmark's official results.

Daecore calls no paid model to keep or search memory. The official runs paid between
$27 and $282 for Mem0, Hindsight, Honcho and Supermemory to process the same messages.

**[See the full DolphinBench breakdown](https://github.com/tuan-hg/daecore/blob/main/docs/benchmarks/dolphinbench.md)**
for how the two Daecore entries differ, how the agent used its tools, what the tests
cost and where they were lost.

### One search in half a million documents

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench),
made by Onyx, asks questions about the 511,962 documents of an invented company.
Daecore searched once for each question, word for word and without an agent. The
table shows the share of the right documents that this search brought back.

| Search | Among the first 3 | Among the first 10 |
|---|---:|---:|
| **Daecore** | **71.4%** | **79.1%** |
| BM25, the benchmark's keyword search | 56.5% | 68.4% |
| OpenAI embeddings | 37.0% | 45.8% |

Daecore's first three documents held more of the right ones than BM25's first ten.
Half of the searches finished within 1.35 seconds on a desktop PC with an NVIDIA
RTX 3060 Ti.

**[See the full EnterpriseRAG-Bench breakdown](https://github.com/tuan-hg/daecore/blob/main/docs/benchmarks/enterprise-rag-bench.md)**
for the results by type of question, search times, the size of the index and the method.

The [records behind both results](https://github.com/tuan-hg/daecore/tree/main/benchmarks)
are in this repository, so you can count them again.

## Get started

Daecore is tested on Windows, macOS and Linux. Check the
[platform requirements and download sizes](#what-to-expect) before installing.

Install it with one command, then run setup. On macOS or Linux:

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

Then install Daecore with uv:

```bash
uv tool install daecore
daecore setup
```

Or with pipx:

```bash
pipx install daecore
daecore setup
```

pipx installs Daecore on the Python it runs on. If that Python is older than 3.12,
use `pipx install --python 3.14 --fetch-python=missing daecore` with pipx 1.12 or
later. Use one installer at a time; the
[install guide](https://github.com/tuan-hg/daecore/blob/main/docs/install.md#switching-installers)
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
machine. Daecore is a local memory that my AI agents share. Follow its
quickstart, and these steps where they say more:
https://raw.githubusercontent.com/tuan-hg/daecore/main/docs/quickstart.md

1. Skip this step if `daecore --version` works. Otherwise install the
   `daecore` command as the quickstart describes, with uv unless I already
   use pipx. If your shell then cannot find `daecore`, its PATH is stale:
   run the command by its full path, and do not install it again.
2. Ask me which supported agents to connect (`daecore setup --help` lists them),
   tell me what setup will change, and wait for my approval.
3. Run setup with one `--host` per agent, such as
   `daecore setup --host claude --host codex --yes`. Leave memory sync
   and workspaces for me to decide later.
4. Setup downloads large models, so give it a long timeout. If it is cut
   off or does not finish, do what any `fix:` line says and run the same
   command again; it continues from the steps that finished.
5. Report whether setup ended with "Ready on this device", and any check
   that did not pass. Then tell me to start a new session in each connected
   agent and ask it to call Daecore's `health` tool.
```

</details>

## Ask your agents

You can also ask about past work directly. Your agent can use
[Daecore's tools](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md#choose-the-read-that-fits-the-question)
to search by meaning, list every match, count what each agent saved or
trace a decision back to the evidence behind it.

| You ask | What Daecore returns |
|---|---|
| **"Why did we pick Postgres?"** | The saved decision and its reason, ranked with matching passages from your documents, each naming its source. [`recall`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recall) |
| **"Has the upload limit changed since Codex saved it?"** | Every version of the memory, the reason given for each correction, and which agent made it. [`inspect`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#inspect) |
| **"What has each agent saved this month?"** | Exact counts by agent app, date or state, with the records behind every count. [`fetch_stats`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#fetch_stats) · [`browse`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#browse) |
| **"What relies on the job-queue decision before I change it?"** | The memories, documents and headings that cite or link to it, and what links to those in turn. [`explore_link`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#explore_link) |
| **"Which of our memories rest on a document or code that changed?"** | Memories whose cited document, passage or line of code changed, moved or disappeared, counted and listed in review order with suggested repairs. The agent checks the source before relying on a flagged memory and follows the queue to the end on a review pass. [`health`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#health) · [`browse`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#browse) |
| **"What changed while I was away?"** | New, corrected and retired memories and changed documents, from every agent, newest first. [`recent_context`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recent_context) |

Every tool, by the job it does:

| Agents can | Tools |
|---|---|
| Search memory and documents by meaning | [`recall`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recall) |
| List and count exact matches | [`browse`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#browse) · [`fetch_stats`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#fetch_stats) |
| Read one record, its history and its links | [`inspect`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#inspect) · [`explore_link`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#explore_link) |
| Catch up on what changed | [`recent_context`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recent_context) |
| Remember a decision or add a note to one | [`remember`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#remember) · [`annotate_memory`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#annotate_memory) |
| Correct a memory, repair its citations or undo a mistaken correction | [`correct_memory`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#correct_memory) · [`update_citations`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#update_citations) · [`revert_correction`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#revert_correction) |
| Check the service and the memories that need review | [`health`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#health) |

## What to expect

| Area | What to know |
|---|---|
| **Platforms** | Tested on Windows 11 x64, macOS on Apple silicon and Linux x64: every change runs the full test suite on all three. A Mac needs macOS 15 or later. Intel Macs and ARM or musl Linux, such as Alpine, cannot complete setup, and setup on Linux needs a desktop keyring; see [platform limits](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md#tested-systems-and-operating-conditions). |
| **Hardware** | Automatic setup compares GPU and CPU search speed before switching to CUDA on NVIDIA GPUs, Vulkan on AMD and Intel GPUs, or Metal on Apple silicon. On a slow device, search can rerank fewer candidates or return the initial ranking. |
| **Memory** | On the CPU, the two models hold about 1.2 GiB, and the service adds its own. With CUDA, Daecore holds about 0.5 GiB at rest, plus 0.75 GiB of GPU memory, or 1.0 GiB on GTX 10 and older cards. Each open agent connection adds about 1.5 MiB. |
| **Downloads and disk** | For CPU, Vulkan or Metal, about 0.8 GiB to download and 1.2 GiB on disk, most of it the two models. For CUDA, about 1.7 GiB and 2.5 GiB, because it brings its own CUDA libraries. |
| **Network** | Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies. Daecore itself goes online to install, update and download models, and to check PyPI for new releases, a check you can [turn off](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md#local-processing-and-network-access). |
| **Your data** | Memory and indexes are stored encrypted in Daecore's folder, normally `~/.daecore`. Your original files stay where they are, and Daecore does not encrypt them. |
| **Agent access** | Once connected, an agent can search shared memory, add entries and correct them without a separate request from you. Your agent app's [tool permissions](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md#what-you-connect-and-share) apply. |
| **Language** | The models are English-focused. |

These figures were measured on Windows 11 x64, the download and disk sizes for
an empty installation. Packages come from PyPI and the models from
[Hugging Face](https://huggingface.co/Daecore); the download sizes leave out the
Python that uv fetches for Daecore, which the disk sizes include, and CUDA does
not use an installed CUDA toolkit. Over about three hours of use with CUDA, the service peaked at about
0.65 GiB and its model processes at about 1.3 GiB. Setup checks memory before it
downloads the models, and waits while other programs hold the memory it needs.

[Privacy and security](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md)
covers the query log, keys, retention and erasure, and the
[limitations guide](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md)
covers what search can miss, formats and operating conditions.

## Connect an agent

Daecore supports the agents below. Run the setup command for an installed
app or select its name to read the connection guide.

| Agent | Setup command |
|---|---|
| [Claude Code](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/claude-code.md) | `daecore setup --host claude` |
| [Codex](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/codex.md) | `daecore setup --host codex` |
| [Grok Build](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/grok.md) | `daecore setup --host grok` |
| [GitHub Copilot](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/copilot.md) | `daecore setup --host copilot` |
| [OpenCode](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/opencode.md) | `daecore setup --host opencode` |
| [Antigravity](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/antigravity.md) | `daecore setup --host antigravity` |
| [Devin](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/devin.md) | `daecore setup --host devin` |
| [Hermes](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/hermes.md) | `daecore setup --host hermes` |

Setup [manages the MCP connection](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md#managed-files)
and adds shared instructions where supported. Agent memory sync is available
only for Claude Code and Codex.

## Add project documents

`daecore add` registers a project folder with Daecore as a workspace. Daecore
then finds its documents, indexes them and follows their changes, so your agents
can search them alongside memory. Saved memories and connected agent memory are
shared across your installation; workspaces scope documents, not memory.

To index the current folder, run `daecore add` without a path.

```bash
daecore add
```

Or replace `/path/to/your-project` with the folder's path and run the command
from anywhere.

```bash
daecore add /path/to/your-project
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
the results. The [benchmarks](#benchmarks) show how this search does on half a
million documents.

Each model card covers its training and its results against the original model; the
[evaluation guide](https://github.com/tuan-hg/daecore/blob/main/docs/evaluation.md)
explains what those results measure. Any subscription or API costs for your
agents are separate.

## Documentation

| Goal | Guide |
|---|---|
| Understand the basic ideas | [How Daecore works](https://github.com/tuan-hg/daecore/blob/main/docs/how-daecore-works.md) |
| Get a short answer first | [Questions](https://github.com/tuan-hg/daecore/blob/main/docs/questions.md) |
| Install and make the first connection | [Quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md) |
| See how agents use memory, and check their work | [Everyday use](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md) |
| Add project documents | [Adding project documents](https://github.com/tuan-hg/daecore/blob/main/docs/project-documents.md) |
| Sync Claude Code's and Codex's own notes | [Working with your agent's own memory](https://github.com/tuan-hg/daecore/blob/main/docs/agent-memory.md) |
| Update, switch installers or remove Daecore | [Installing, updating and removing](https://github.com/tuan-hg/daecore/blob/main/docs/install.md) |
| Change settings | [Settings](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md) |
| Find a problem by its symptom | [Troubleshooting](https://github.com/tuan-hg/daecore/blob/main/docs/troubleshooting.md) |
| Back up and restore memories | [Backing up and restoring memory](https://github.com/tuan-hg/daecore/blob/main/docs/backup.md) |
| Move memories to another device | [Moving to another device](https://github.com/tuan-hg/daecore/blob/main/docs/moving.md) |
| Understand storage, search and recovery | [Architecture](https://github.com/tuan-hg/daecore/blob/main/docs/architecture/README.md) |
| See how Daecore performs | [Evaluation and benchmarks](https://github.com/tuan-hg/daecore/blob/main/docs/evaluation.md) |
| Look up a command or agent tool | [CLI reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/cli.md) · [MCP reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md) |

Questions, bug reports and proposed changes are welcome in
[issues](https://github.com/tuan-hg/daecore/issues). If Daecore has made working with AI a little better for you, a ⭐ on the repo would be appreciated.

[Documentation index](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) ·
[Security](https://github.com/tuan-hg/daecore/blob/main/SECURITY.md) ·
[Apache-2.0 license](https://github.com/tuan-hg/daecore/blob/main/LICENSE)
