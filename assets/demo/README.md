# Reproduce the memory example

The example uses invented Cedar project content and real Daecore MCP and CLI
responses. Claude Code and Codex are scripted client roles; no hosted model
generates the conversation. The script declares no model identity.

From a source checkout with the [development environment](https://github.com/tuan-hg/daecore/blob/main/docs/development/tests.md)
ready and `src` on `PYTHONPATH`:

```text
python tools/readme_demo.py --models /path/to/prepared/models --output /path/to/capture
```

Use an existing Daecore model directory containing the release's CPU artifacts.
The script reads those files without staging or downloading models. It creates
disposable state, imports one sample note through the native-memory importer,
builds a sample document index and starts a separate loopback service. Before
calling it, the script checks the process, port and configuration path. Automatic
source discovery stays off. The memory home and maintenance-state directories
are separate from the existing installation. After stopping the sample processes,
the script removes its credential and temporary state. If capture or cleanup
fails, it prints the preserved sample path for inspection and cleanup.

The capture directory contains:

- `capture.json`: complete tool and CLI responses, including notices and temporary
  sample paths. These paths can contain the local account name; review this file
  before sharing it.
- `transcript.txt`: the abridged [sample transcript](transcript.txt).
- `daemon.log`: diagnostic output from the sample service.

The transcript selects response fields, removes document heading lines from
the displayed excerpts, and omits timings and variable history identifiers.
It retains the reported ranking state: this CPU sample has no reranker and
makes no confidence or retrieval-quality claim. The raw responses also retain
the notices about unknown model identity and any unavailable similarity check.

The script refuses to produce a transcript unless recall returns the correction,
search includes saved memory, imported memory and a document, and inspection
retains the previous text and correction reason. It demonstrates the tool
contract, not whether an agent will choose the right calls in ordinary work.
