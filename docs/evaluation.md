# Evaluation and evidence

This page explains what Daecore's published measurements show and how to read
them. The model cards report component measurements and their limits: read the
measured population, relevance labels, candidate construction and runtime
alongside a score.

> [!NOTE]
> A model comparison does not establish that an agent will make fewer mistakes,
> finish tasks faster or succeed on your documents.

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

## Public parser-equivalence rerun

From a source checkout with the development environment prepared and `src` on
`PYTHONPATH`, use isolated Daecore home, control and model directories, then run:

```text
python -m tests._helpers.equivalence_corpus
```

This uses committed public parser fixtures. It compares the parser Daecore picks
automatically with the extractor for each fixture's labelled shape:

- chunk content and count must agree;
- existing metadata must be kept, and permitted missing metadata can be filled;
- the automatic parser's diagnostic trace is left out of the comparison.

The check fails on an empty label set, a missing fixture, a parsing exception, a
failed parse, a malformed record or different chunk output. A successful empty
parse can match another successful empty parse, but matching chunks cannot hide
a reported parsing failure.

The command prints each fixture's result and exits successfully only when the
comparison passes. It needs no model downloads or private evaluation data, and it
is not an installed CLI command.

This is **parser equivalence**: not a reproduction of private retrieval scores, a
model benchmark or a measurement of agent benefit. The
[regression tests](https://github.com/tuan-hg/daecore/blob/main/tests/indexing/test_parser_equivalence.py)
show the comparison, and the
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
