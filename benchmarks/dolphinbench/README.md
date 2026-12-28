# DolphinBench

These are the records of Daecore's three full runs on
[DolphinBench](https://github.com/mem0ai/dolphinbench), a public benchmark by Mem0 for
agents with long memory. The [result page](../../docs/benchmarks/dolphinbench.md) explains
the numbers and their limits.

| Path | What it holds |
|---|---|
| `results/daecore-0.3.15-run-1.jsonl`, `results/daecore-0.3.15-run-2.jsonl` | Daecore as installed, where the agent decides when to search: 452 and 455 passed. One line for each of the 600 tests, to read or search |
| `results/daecore-0.3.12.jsonl` | Daecore with automatic search, where a plugin adds search results to each request: 472 passed. One line for each test |
| `results/*-conversations.jsonl.xz` | The same tests of each run in full: everything the agent was sent, every call and reply, the tokens used and the grading |
| `plugin/` | The plugin of the entry with automatic search, exactly as it was tested with Daecore 0.3.12 |

Each line of a file without `conversations` in its name has these fields:

| Field | Meaning |
|---|---|
| `test` | The test's name in the benchmark, such as `alex/001` |
| `passed` | Whether every check passed |
| `request` | What the person asked for |
| `found` | Only with automatic search: what Daecore's search attached to the request, best match first: the number of a message in the benchmark, or the text of a memory that the agent had saved |
| `looked_up` | What the agent asked Daecore by itself. As installed, each call also has a `found` list with the numbers of the messages it brought |
| `actions` | What the agent did in the simulated apps |
| `answer` | Its reply to the person |
| `checks` | Each check with its result and the reason |
| `seconds` | How long the agent took |

The requests, messages and checks belong to DolphinBench, which is published under the
Apache License 2.0. They are in its repository at revision
[`81cb6f8`](https://github.com/mem0ai/dolphinbench/tree/81cb6f8405b40a9e76089cef650806a80af06ea2),
with the messages that each test depends on.

This counts the passed tests of one run:

```bash
python -c "import json; print(sum(json.loads(line)['passed'] for line in open('results/daecore-0.3.15-run-1.jsonl', encoding='utf-8')))"
```

This shows the first conversation in full:

```bash
python -c "import json, lzma; print(json.dumps(json.loads(next(lzma.open('results/daecore-0.3.15-run-1-conversations.jsonl.xz', 'rt', encoding='utf-8'))), indent=2))"
```

> [!IMPORTANT]
> Do not install this plugin. Its `connection.py` reaches Daecore through the program that
> played the benchmark, and it had messages saved as plain files. That is fine for the
> benchmark's invented people and not for real ones.
