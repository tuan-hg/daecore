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

- **Switch tools or models without starting over.** A new agent can pick up
  the reasoning behind a decision, including the alternatives you ruled out,
  without access to the original conversation.

- **Trace decisions back to their sources.** A single search can return a
  saved decision alongside the passage in your documentation that informed it.

- **Know when the evidence changes.** When a cited passage or line of code
  changes, Daecore flags the saved decision and shows the old and new wording.

- **Change your mind without losing the history.** The new guidance takes its
  place in search. The original remains available, along with who changed it,
  when and why.

- **Build on what your agents already remember.** With your permission, Daecore
  keeps a copy of Claude Code's and Codex's own memory files in sync, so your
  other agents can search them too.

Two fine-tuned search models run locally on your machine. Your memory and
indexes are encrypted at rest. Search requires no LLM API key.

## Daecore gives your agents memory discipline

A memory only helps when an agent thinks of using it. Left to itself, an agent can
decide before it looks, finish without writing down what it learned and go on
trusting a note that is out of date.

Daecore works on those habits all through a task. Setup gives the agents you connect
the same [instructions](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md#shared-instructions),
each tool explains when it is worth calling, and each reply points out what deserves
a second look.

- **Look before deciding.** Daecore tells an agent to check what past work settled
  before it commits to an approach, even when it feels sure, and before it asks you
  about something you already answered.

- **Follow the lead.** Each kind of question has its own tool, so an agent can go from
  a search to the history of one decision or to everything that depends on it. Long
  records come shortened until the agent opens them, so it reads what the task needs.

- **Save while the reason is fresh.** An agent is asked to save a decision as soon as it
  settles, with its reason and its source. Daecore's reply shows the memories that come
  close, so a contradiction can surface while the work is still open.

- **Repair what went stale.** A flagged memory arrives with the old and new wording and a
  suggested repair. The agent checks the source and corrects the memory in the same turn,
  and the next agent starts from the right version.

The first of these habits shows in the [DolphinBench results](#an-agent-with-years-of-memory).
No request there mentioned Daecore, and with Daecore as installed the agent still looked
something up in 94% of the tests. It passed 80% of those tests and none of the ones in
which it didn't look.

The judgment stays with the agent. Daecore uses no hooks to force memory calls, doesn't
record conversations by itself and never rewrites a memory on its own. That leaves room
for better models, which can do more with the same memory and the same habits.

[Explore the design principles behind Daecore](https://github.com/tuan-hg/daecore/blob/main/docs/design-principles.md)

## Benchmarks

Daecore's search and its models were not tuned on either of these public benchmarks.

### An agent with years of memory

[DolphinBench](https://github.com/mem0ai/dolphinbench), made by Mem0, gives an agent 600
requests that depend on something said months or years earlier, somewhere in 13,539 old
messages. A test passes only if the agent takes the right action with every detail right.

| Memory | Tests passed, of 600 | Share | Cost of the memory | Cost of the tests |
|---|---:|---:|---:|---:|
| **Daecore with automatic search** | **472** | **78.7%** | **$0** | **$2.12** |
| **Daecore as installed** | **453.5** | **75.6%** | **$0** | **$3.20** |
| Mem0 | 424 | 70.7% | $35 | $3.23 |
| Hindsight | 417 | 69.5% | $27 | $3.84 |
| Honcho | 411 | 68.5% | $46 | $4.94 |
| Hermes's own memory | 394 | 65.7% | $0 | $8.05 |
| Supermemory | 355 | 59.2% | $282 | $7.38 |

Every row uses the same agent, Hermes with GPT-5.6 Luna. As installed is what
`daecore setup` gives you, as the average of two runs. Automatic search adds a plugin
written for this benchmark, which searches with every request. Daecore's runs are
self-tested, and the other rows are the benchmark's official results.

The cost of the memory is what it took for each system to process the old messages.
Daecore pays nothing there, because its own models run on your computer. The cost of the
tests is what the agent's model used to work through them. Both are list prices, and they
leave out the grading and the agent's own work while the old messages were played.

**[See the full DolphinBench breakdown](https://github.com/tuan-hg/daecore/blob/main/docs/benchmarks/dolphinbench.md)**

### One search in half a million documents

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), made by Onyx,
asks questions about the 511,962 documents of an invented company. Daecore searched once
for each question, without an agent.

| Search | Hit@1 | Hit@3 | Hit@10 | Recall@10 |
|---|---:|---:|---:|---:|
| **Daecore** | **69.4%** | **78.9%** | **83.4%** | **79.1%** |
| BM25, the benchmark's keyword search | 52.6% | 64.3% | 73.8% | 68.4% |
| OpenAI embeddings | 31.7% | 44.3% | 52.1% | 45.8% |

Daecore returns passages, the parts of a document that fit the question. The benchmark
scores whole documents, so each document counts once, at its first passage.

Hit@3 shows how often a search was successful, with at least one right document among the
first three. Recall@10 shows how thorough it was. It is the share of a question's right
documents among the first ten, and the leaderboard's own measure.

Daecore's first three documents included a right one more often than BM25's first ten. Half
of the searches finished within 1.35 seconds on a desktop PC with an NVIDIA RTX 3060 Ti.

**[See the full EnterpriseRAG-Bench breakdown](https://github.com/tuan-hg/daecore/blob/main/docs/benchmarks/enterprise-rag-bench.md)**

The [records behind both results](https://github.com/tuan-hg/daecore/tree/main/benchmarks)
are in this repository, so you can count them again.

## Get started

Daecore is tested on Windows, macOS and Linux. Check the
[platform requirements and download sizes](#what-to-expect) before installing.

Install it with one command, then run setup.

On macOS or Linux:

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

## What your agents do while you work

You don't have to ask for any of this. Give your agents the work in your own words, and
they decide when memory helps, [which tool fits](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md#choose-the-tool-that-fits)
and when a task needs no memory at all. These requests come from an invented project and
show what an agent can do on its own.

| You say | Your agent, on its own | Tool |
|---|---|---|
| **"Bookings started failing after the 10:20 release. Roll it back."** | Finds the warning that Codex saved five weeks ago, when a rollback broke bookings, and advises against another one | [`recall`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recall) |
| **"Add a health check to the worker."** | Saves how the check works, and learns from Daecore's reply that a check like this once took the whole API offline | [`remember`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#remember) |
| **"Shorten the rollback window in the deploy guide to 15 minutes."** | Corrects the saved rule that still says 30 minutes, so the next agent finds 15. The old text stays in the history | [`correct_memory`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#correct_memory) |
| **"Raise the upload limit to 50 MB."** | Reads the whole history of the limit, with who raised it last, when and why | [`inspect`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#inspect) |
| **"Review what Codex did on the job queue in September."** | Lists everything Codex saved about it that month, down to the last entry, and sees which sources have changed since | [`browse`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#browse) |
| **"Write the monthly update for the team."** | Counts what each agent saved and what has been retired since, without opening a single memory | [`fetch_stats`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#fetch_stats) |

Agents have two ways to search. [`recall`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recall)
ranks memories and documents by meaning and keywords, and returns the best matches.
[`browse`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#browse)
is a full-text search. It lists every match, not only the best ones, for a set of words, an
exact phrase or an identifier such as `MAX_UPLOAD_MB`. One call can also narrow that list by
agent, model, date and whether a source has changed.

The other tools come with looking after a memory. An agent catches up with
[`recent_context`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#recent_context),
follows what depends on a decision with [`explore_link`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#explore_link),
adds to a memory with [`annotate_memory`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#annotate_memory),
repairs its sources with [`update_citations`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#update_citations),
takes back a mistaken correction with [`revert_correction`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#revert_correction)
and finds what needs a review with [`health`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#health).

You can also ask about past work directly. **"Why did we pick Postgres?"** brings back the
saved decision and its reason, together with the passages in your documents that support it.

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

| You want to | Read |
|---|---|
| **Get started** | [Quickstart](https://github.com/tuan-hg/daecore/blob/main/docs/quickstart.md) · [How Daecore works](https://github.com/tuan-hg/daecore/blob/main/docs/how-daecore-works.md) · [Questions](https://github.com/tuan-hg/daecore/blob/main/docs/questions.md) |
| **Work with your agents** | [Everyday use](https://github.com/tuan-hg/daecore/blob/main/docs/usage.md) · [Connecting agents](https://github.com/tuan-hg/daecore/blob/main/docs/integrations/README.md) · [Adding project documents](https://github.com/tuan-hg/daecore/blob/main/docs/project-documents.md) · [Working with your agent's own memory](https://github.com/tuan-hg/daecore/blob/main/docs/agent-memory.md) |
| **Look after Daecore** | [Installing, updating and removing](https://github.com/tuan-hg/daecore/blob/main/docs/install.md) · [Settings](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md) · [Backing up and restoring memory](https://github.com/tuan-hg/daecore/blob/main/docs/backup.md) · [Moving to another device](https://github.com/tuan-hg/daecore/blob/main/docs/moving.md) · [Troubleshooting](https://github.com/tuan-hg/daecore/blob/main/docs/troubleshooting.md) |
| **Understand Daecore** | [Design principles](https://github.com/tuan-hg/daecore/blob/main/docs/design-principles.md) · [Architecture](https://github.com/tuan-hg/daecore/blob/main/docs/architecture/README.md) · [Benchmarks](https://github.com/tuan-hg/daecore/blob/main/docs/benchmarks/README.md) · [Privacy and security](https://github.com/tuan-hg/daecore/blob/main/docs/privacy-and-security.md) · [Limitations](https://github.com/tuan-hg/daecore/blob/main/docs/limitations.md) |
| **Look something up** | [CLI reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/cli.md) · [MCP reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md) · [Documentation index](https://github.com/tuan-hg/daecore/blob/main/docs/README.md) |

Questions, bug reports and proposed changes are welcome in
[issues](https://github.com/tuan-hg/daecore/issues). If Daecore has made working with AI a little better for you, a ⭐ on the repo would be appreciated.

[Security](https://github.com/tuan-hg/daecore/blob/main/SECURITY.md) ·
[Apache-2.0 license](https://github.com/tuan-hg/daecore/blob/main/LICENSE)
