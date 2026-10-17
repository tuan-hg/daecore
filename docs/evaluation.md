# Evaluation and evidence

Daecore's published model cards report component measurements and their limits.
Read the measured population, relevance labels, candidate construction and
runtime alongside a score. A model comparison does not establish that an agent
will make fewer mistakes, finish tasks faster or succeed on your documents.

## Model cards

| Component | What the reported comparison measures | Population and limits |
|---|---|---|
| [EmbeddingGemma retriever](https://github.com/tuan-hg/daecore/blob/main/eval/retrieval/cards/embeddinggemma-300m-memory-retriever-v2.md) | Dense retrieval, with separate full-pipeline and smaller-vector comparisons. | The task panel uses questions with known useful evidence. Public dense-retrieval checks use SciFact, FiQA, NFCorpus, SciDocs and ArguAna. The card reports both task-specific gains and public-benchmark losses relative to upstream. |
| [Ettin reranker](https://github.com/tuan-hg/daecore/blob/main/eval/retrieval/cards/ettin-150m-memory-reranker-v1.md) | Ordering within fixed candidate pools, separately from full-pipeline retrieval. | The component headline selects pools containing useful evidence; it cannot measure passages that retrieval missed. Public reranking checks use FiQA and SciFact. The card reports a loss on FiQA and a small gain on SciFact. |
| [GLiClass classifier](https://github.com/tuan-hg/daecore/blob/main/eval/classifier/model-card.md) | Independent knowledge-facet scores, compared with upstream and a trained word-feature baseline. | The panel uses generated passages from document families excluded from training, with model-assigned labels and an emphasis on difficult cases. It is not a sample of natural traffic or a measure of factual truth. |

The task-specific retrieval panels are mostly generated and model-judged, without
a human reference panel. These are **development panels reused during model
development**, not untouched final tests. Public retrieval benchmarks informed development too. The classifier's
family separation is useful evidence about that split, but reuse and model-made
labels still limit the conclusion. Private evaluation data is not published.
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
python -m eval.parser.scripts.equivalence_corpus
```

This uses committed public parser fixtures. It compares automatic shape dispatch
with the labelled shape's extractor: chunk content and count must agree, existing
metadata must be preserved, and permitted missing metadata can be filled. The
automatic parser's diagnostic trace is excluded from the comparison. An empty
label set, missing fixture, raised parsing exception, failed parse outcome,
malformed record or divergent chunk output fails the gate. A successful empty
parse can match another successful empty parse; matching chunks cannot hide a
reported parsing failure.

The command prints each fixture's result and exits successfully only when the
comparison passes. This is **parser equivalence**, not reproduction of private
retrieval scores, a model benchmark, or a measurement of agent benefit. It does
not need model downloads or private evaluation data. The
[parser guide](https://github.com/tuan-hg/daecore/blob/main/eval/parser/README.md)
and [regression tests](https://github.com/tuan-hg/daecore/blob/main/tests/eval/test_parser_equivalence.py)
explain the comparison. See [development tests](https://github.com/tuan-hg/daecore/blob/main/docs/development/tests.md)
for the source environment; evaluation tools are not installed CLI commands.

## Interpreting a local result

Compare runs only when their input population, expected evidence, retrieval
scope, model artifacts and runtime are identified. A passing structural test
shows that contract held on those fixtures; a successful install shows its
checks completed. Neither establishes retrieval quality on a different corpus.
Inspect missing evidence and degraded-service notices before drawing a quality
conclusion. Source text and query logs need the same
[privacy review](privacy-and-security.md#diagnostics-and-sharing-logs) as other
content before publication.
