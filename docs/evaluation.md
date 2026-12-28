# Evaluation

This page explains what Daecore's published measurements show and how to read
them. Public benchmarks measure Daecore as a whole. The model cards report
component measurements and their limits: read the
measured population, relevance labels, candidate construction and runtime
alongside a score.

> [!NOTE]
> A model comparison does not establish that an agent will make fewer mistakes,
> finish tasks faster or succeed on your documents.

## Public benchmarks

Each benchmark has a page with its result, its method and its limits. The
[overview](benchmarks/README.md) explains what kind of question each one answers.

| Benchmark | What it measures | Daecore | Compared with |
|---|---|---:|---:|
| [EnterpriseRAG-Bench](benchmarks/enterprise-rag-bench.md) | Recall@10: the share of the right documents among the first ten of a single search, from 511,962 documents | 79.1% | BM25: 68.4% |
| [DolphinBench](benchmarks/dolphinbench.md) | Tests of 600 that an agent passes with years of old messages. Daecore as installed: the agent decides when to search. Average of two runs | 453.5 | Mem0: 424 |
| [DolphinBench](benchmarks/dolphinbench.md) | The same tests with automatic search: a plugin written for the benchmark adds search results to each request | 472 | Mem0: 424 |

## Model cards

| Component | What its comparison measures | Public checks |
|---|---|---|
| [EmbeddingGemma retriever](https://huggingface.co/Daecore/embeddinggemma-300m-memory-ft-v2) | Dense retrieval, with separate full-pipeline and smaller-vector comparisons | SciFact, FiQA, NFCorpus, SciDocs and ArguAna |
| [Ettin reranker](https://huggingface.co/Daecore/ettin-150m-memory-reranker-ft-v1) | Ordering within fixed candidate pools, apart from full-pipeline retrieval | FiQA and SciFact |

What each card reports beside its gains:

- **Retriever:** the task panel uses questions with known useful evidence. The
  card reports task-specific gains and public-benchmark losses relative to the
  upstream model.
- **Reranker:** its headline selects pools that contain useful evidence, so it
  cannot measure passages retrieval missed. The card reports a loss on FiQA and
  a small gain on SciFact.

The task-specific retrieval panels are mostly generated and model-judged, without
a human reference panel. These are **development panels reused during model
development**, not untouched final tests. Public retrieval benchmarks informed development too.
Reuse and model-made labels limit the conclusion. Private evaluation data is not published.
The cards own the detailed metrics, exclusions and runtime qualifications.

Dense retrieval, fixed-pool reranking and a full retrieval pipeline answer
different questions. A reranker cannot recover an absent candidate; a component's
answerable-pool score cannot establish end-to-end recall. The full-pipeline
comparisons keep retrieval misses within their stated query population. Returned
passage relevance also differs from distinct-fact coverage or downstream agent
success.

The cards describe English models. Their provider checks cover particular
artifacts, inputs and hardware; they do not prove every supported device has the
same latency or ranking. Use [limitations](limitations.md) when interpreting
those results for a new installation.

## Public reader-fidelity rerun

From a source checkout with the development environment prepared and `src` on
`PYTHONPATH`, run:

```text
python -m pytest tests/indexing/test_fidelity_routes.py tests/documents/test_fidelity.py
```

These use the committed
[fidelity set](https://github.com/tuan-hg/daecore/blob/main/tests/fixtures/parser/fidelity/README.md):
authored inputs with a handwritten key naming what each reader must find in its
input and what it may leave out.

- Every authored file goes through each build route, and each route must store
  exactly the passages the file's reader and the packer give.
- The reader's units, facts and values must pass the key, and every unit must
  reach a passage.
- A file its reader does not parse must be left out for the reader's own reason.
- The checker itself is tested on near misses: the right words at the wrong place,
  a value from another row, or a fact without its cell must fail.

The tests run under pytest's isolated homes and need no private evaluation data.
They are not an installed CLI command.

This is **reader fidelity**: not a reproduction of private retrieval scores, a
model benchmark or a measurement of agent benefit. The
[route test](https://github.com/tuan-hg/daecore/blob/main/tests/indexing/test_fidelity_routes.py)
shows the comparison, and the
[development test guide](https://github.com/tuan-hg/daecore/blob/main/docs/development/tests.md)
covers the source environment.

## Interpreting a local result

Compare runs only when their input population, expected evidence, retrieval
scope, model artifacts and runtime are identified.

- A passing structural test shows that contract held on those fixtures, and a
  successful install shows its checks completed. Neither establishes retrieval
  quality on a different corpus.
- Inspect missing evidence and degraded-service notices before drawing a
  quality conclusion.
- Source text and query logs need the same
  [privacy review](privacy-and-security.md#diagnostics-and-sharing-logs) as other
  content before you publish them.

## Related pages

- [Limitations](limitations.md#retrieval-and-models): search on the CPU and
  unconfirmed results.
- [Troubleshooting](troubleshooting.md#search-results): when results look wrong.
