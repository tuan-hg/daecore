# Evaluation

This page explains what Daecore's published measurements show and how to read them.
There are two kinds. Public benchmarks measure Daecore as a whole. The model cards
measure the two search models by themselves. Each score holds only for the questions, the
labels and the device it was measured with, so read those together with the number.

> [!NOTE]
> A model comparison does not establish that an agent will make fewer mistakes,
> finish tasks faster or succeed on your documents.

## Public benchmarks

Each benchmark has a page with its result, its method and its limits. The
[overview](benchmarks/README.md) explains what kind of question each one answers.

| Benchmark | What it measures | Daecore version | Daecore | Compared with |
|---|---|---|---:|---:|
| [EnterpriseRAG-Bench](benchmarks/enterprise-rag-bench.md) | Recall@10: the share of the right documents among the first ten of a single search, from 511,962 documents | 0.3.15 | 79.1% | BM25: 68.4% |
| [LongMemEval-V2](benchmarks/longmemeval-v2.md) | Share of 451 questions answered right from the evidence that an agent found in recordings of earlier work, and the time for each | 0.3.16 | 71.0% in 59 s | AgentRunbook-C v2: 75.2% in 49 s<br>Codex: 73.4% in 156 s |
| [DolphinBench](benchmarks/dolphinbench.md) | Tests of 600 that an agent passes with years of old messages. Daecore as installed: the agent decides when to search. Average of two runs | 0.3.15 | 453.5 | Mem0: 424 |
| [DolphinBench](benchmarks/dolphinbench.md) | The same tests with automatic search: a plugin written for the benchmark adds search results to each request | 0.3.12 | 472 | Mem0: 424 |

## Model cards

| Component | What its comparison measures | Public checks |
|---|---|---|
| [Embedding model, EmbeddingGemma](https://huggingface.co/Daecore/embeddinggemma-300m-memory-ft-v2) | How well it finds passages by meaning. Separate comparisons cover the whole search and smaller vectors | SciFact, FiQA, NFCorpus, SciDocs and ArguAna |
| [Reranker, Ettin](https://huggingface.co/Daecore/ettin-150m-memory-reranker-ft-v1) | How well it orders a fixed list of candidates, apart from the whole search | FiQA and SciFact |

The cards also report where a model got worse:

- **Embedding model:** the card reports gains over the original model at Daecore's own
  task, and losses on public benchmarks. The questions for that task all have a known useful
  passage.
- **Reranker:** its main figure uses only lists that hold a useful passage. So it can't show
  what the search missed before. It lost on FiQA and gained a little on SciFact.

**What limits these results.** Models wrote most of the questions for Daecore's own task,
and models judged the answers. No person checked them as a reference. The same questions
were also used while the models were developed, and so were the public benchmarks. So they
are **development measurements**, and not a final test on unseen questions. The private
questions are not published. Each card has the details.

**What the parts can't show.** A reranker can't bring back a passage that the search didn't
find, so a good score for one part doesn't mean that the whole search finds more. And a
useful passage is not yet a better answer, or an agent that finishes its task.

**Devices.** The cards also check the models on certain hardware. Another device can be
slower, or order results a little differently. [Limitations](limitations.md) describes what
to expect.

<a name="public-reader-fidelity-rerun"></a>

## Check the file readers yourself

Daecore's tests check that its readers take every word, table cell and value out of a file,
in the right place. Anyone can run them, from a source checkout with the development
environment prepared and `src` on `PYTHONPATH`:

```text
python -m pytest tests/indexing/test_fidelity_routes.py tests/documents/test_fidelity.py
```

The tests use
[a set of files](https://github.com/tuan-hg/daecore/blob/main/tests/fixtures/parser/fidelity/README.md)
written for this purpose. For each file, a person wrote down what its reader must find and
what it may leave out.

- Every file goes through each way of indexing, and each way must store exactly the
  passages that the reader and the packer give.
- The reader must find everything on the list, and all of it must reach a passage.
- A file that its reader can't read must be left out for the right reason.
- The tests also check themselves with mistakes that are easy to miss: the right words in
  the wrong place, a value from another row, or a fact without its cell must fail.

The tests use temporary folders and need no private data. They show that files are read
correctly. They say nothing about the quality of a search, a model or an agent's work. The
[test itself](https://github.com/tuan-hg/daecore/blob/main/tests/indexing/test_fidelity_routes.py)
shows the comparison, and the
[guide to the tests](https://github.com/tuan-hg/daecore/blob/main/docs/development/tests.md)
explains how to prepare the environment.

<a name="interpreting-a-local-result"></a>

## Measure it yourself

Compare two runs only if you know that they used the same questions, the same expected
answers, the same workspaces, the same models and the same version of Daecore.

- A test that passes, or an installation without errors, doesn't show how well a search
  does on your documents.
- Before you judge the quality of a result, read its notices. A part of Daecore may not have
  been available.
- Documents and query logs can be private, so
  [read them before you publish them](privacy-and-security.md#diagnostics-and-sharing-logs).

## Related pages

- [Limitations](limitations.md#search-and-models): search on the CPU and
  unconfirmed results.
- [Troubleshooting](troubleshooting.md#search-results): when results look wrong.
