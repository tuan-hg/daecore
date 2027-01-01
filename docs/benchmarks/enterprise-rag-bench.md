# EnterpriseRAG-Bench: document search

With a single search for each question, Daecore 0.3.15 found **79.1%** of the documents
that hold the answers. The benchmark's own word search, BM25, found 68.4%. The lead is
10.6 points, with a 95% interval from 7.4 to 13.9.

> [!NOTE]
> This measures one search: whether the right documents are among its first ten. An
> agent can search again in other words and follow what it finds, which this result
> leaves out. It also covers neither saved memory nor the answers an agent writes.

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) is a
public benchmark by Onyx. It asks 500 questions about 511,962 documents of an
invented company, such as chats, emails, tickets and wiki pages. A language model
wrote the documents.

## Results

Daecore returns passages, the parts of a document that fit the question. The benchmark
scores whole documents, so each document counts once, at its first passage.

| 470 questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Daecore** | **59.7%** | **71.4%** | **75.3%** | **79.1%** | **69.4%** | **78.9%** | **81.3%** | **83.4%** |
| BM25 (enterprise-search) | 45.5% | 57.4% | 62.8% | 70.0% | 54.3% | 65.1% | 70.0% | 76.0% |
| BM25 (benchmark) | 43.7% | 56.5% | 61.5% | 68.4% | 52.6% | 64.3% | 68.9% | 73.8% |
| Voyage 4 embeddings | 34.6% | 49.2% | 54.8% | 62.6% | 42.1% | 57.4% | 61.7% | 68.7% |
| OpenAI embeddings | 24.4% | 37.0% | 40.6% | 45.8% | 31.7% | 44.3% | 47.7% | 52.1% |

- **Recall@10** is the share of a question's right documents among the first ten. It is
  the leaderboard's own measure.
- **Hit@10** is the share of questions with at least one right document among the first
  ten.

Daecore's lead over the benchmark's BM25 grows as the list gets shorter: its first three
documents hold more of the right ones than BM25's first ten. At ten documents, it found
more on 79 questions, less on 19 and the same on 372.

### The other searches

BM25 and OpenAI embeddings are the benchmark's own searches. The other two come from
public projects that asked the same questions about the same documents:

- **BM25 from [enterprise-search](https://github.com/BehroozRazeghi/enterprise-search/blob/a4675f6bdacac2b08db4d49c58de353c5e4fe7c3/docs/evaluation.md)**
  is a second word search over whole documents. Its score is close to the benchmark's own
  BM25, which confirms that result.
- **Voyage 4 embeddings from [enterprise-rag](https://github.com/deepakdantagani/enterprise-rag/blob/eeaf2a71a1646c7dbd9ca681a8cef81675022a76/docs/eval/results.md)**
  search by meaning alone, with a newer model than OpenAI's. The project calls this its
  naive baseline, with nothing tuned. Daecore found 16.4 points more, with a 95% interval
  from 12.5 to 20.3.

The tables hold only searches whose settings were not chosen by testing them on these
questions. Both projects also publish versions that were. Some of those score higher than
Daecore, and none is listed here.

### By type of question

This is Recall@10. The types are the benchmark's own. Daecore comes first in every type,
once level with BM25 from enterprise-search. Most groups are small, so a gap of a few
points in one of them can be chance.

| Type | Questions | Daecore | BM25 (enterprise-search) | BM25 (benchmark) | Voyage 4 embeddings | OpenAI embeddings |
|---|---:|---:|---:|---:|---:|---:|
| Basic | 175 | 88.0% | 82.3% | 77.7% | 69.7% | 48.6% |
| Semantic | 125 | 59.2% | 44.0% | 43.2% | 44.8% | 24.0% |
| Intra-document reasoning | 40 | 95.0% | 95.0% | 90.0% | 72.5% | 57.5% |
| Project related | 40 | 69.5% | 59.0% | 65.5% | 56.4% | 49.2% |
| Constrained | 30 | 93.3% | 81.7% | 85.0% | 90.0% | 83.3% |
| Completeness | 20 | 58.8% | 50.9% | 46.5% | 41.6% | 32.5% |
| Conflicting information | 20 | 90.0% | 82.5% | 82.5% | 52.5% | 55.0% |
| Miscellaneous | 20 | 100.0% | 85.0% | 90.0% | 95.0% | 75.0% |

### What an agent receives

The results above cut every search at ten documents. An agent gets Daecore's normal
reply, whose length follows the estimated relevance of the results. The table compares it
with replies that always show 20 passages.

| | Normal reply | Always 20 passages |
|---|---:|---:|
| Recall | 80.0% | 81.0% |
| Documents per question | 13.0 | 18.2 |
| Documents for the 20 questions without an answer | 7.7 | 16.8 |

The normal reply holds 28% fewer documents and finds 1 point less. A fixed cut after 13
documents would have found as much on these questions.

## From documents to passages

Daecore searches passages, not whole files. It cuts each document at its own
structure and fills a passage up to 1,024 tokens, the
[limit of its models](../architecture/chunking.md#one-limit). The 511,923 documents
became **1,027,474 passages**, 2.0 for each document on average.

| Source | Documents | Passages | Passages per document |
|---|---:|---:|---:|
| Slack | 285,571 | 424,643 | 1.5 |
| Gmail | 121,388 | 348,110 | 2.9 |
| Linear | 35,308 | 74,544 | 2.1 |
| Google Drive | 25,108 | 69,854 | 2.8 |
| HubSpot | 15,016 | 18,363 | 1.2 |
| Fireflies (meeting transcripts) | 10,173 | 45,122 | 4.4 |
| GitHub | 8,052 | 14,558 | 1.8 |
| Jira | 6,118 | 14,754 | 2.4 |
| Confluence | 5,189 | 17,526 | 3.4 |
| **All** | **511,923** | **1,027,474** | **2.0** |

41% of the documents fit in one passage. The longest needed 13.

| Passage size in tokens | Share of passages |
|---|---:|
| 1 to 256 | 15% |
| 257 to 512 | 12% |
| 513 to 768 | 14% |
| 769 to 1,024 | 58% |
| More than 1,024 | 0% |

The sizes come from 20,000 passages chosen at random and counted with Daecore's own
tokenizers. The median is 873 tokens. Shares are rounded.

## Speed and scale

The same 500 questions also went to a smaller index with 10,240 of the documents, chosen
at random. With 50 times as many passages, the median search takes 1.4 times as long.

| | 10,240 documents | 511,962 documents |
|---|---:|---:|
| Passages | 20,616 | 1,027,474 |
| Search, median | 0.96 s | 1.35 s |
| Search, 95% finished within | 1.05 s | 1.98 s |
| Memory after 60 searches | 1.5 GB | 3.0 GB |
| First build of the index | 16 minutes | 18.9 hours |
| Passages built per second | 22 | 15 |
| Index on disk | 0.4 GB | 19 GB |

These are times from one desktop PC with an NVIDIA RTX 3060 Ti (8 GB), an Intel Core
i7-12700F, 16 GB of memory and the index on an SSD. Other hardware gives other times.

- **Search** is the whole `recall` call, reranking included, one at a time. The large index
  answered the 500 questions three times, and the table shows the middle one of the three
  values. The medians were 1.30, 1.35 and 1.42 seconds.
- **After a start,** the first searches are slower, because Daecore still loads its index.
  On the large index, the slowest one took 5 to 10 seconds. After the first 50, 95%
  finished within 1.6 seconds.
- **Memory** is what Daecore's programs held after the same 60 test searches on each index.
  Over 500 searches on the large index, it levelled off at about 3.2 GB, with a peak of
  3.3 GB. The graphics card's own memory is not included.
- **The builds** include every interruption. The large one had four stops for lack of
  memory and one repeated final check, and the PC was in use at times.

## How it was measured

- **Daecore:** version 0.3.15 from PyPI, in a Linux container on Windows 11, on
  December 26, 2026. It left out 39 of the 511,962 documents.
- **Questions:** each one went to the `recall` tool once, word for word. Only the
  first reply counts.
- **First ten:** for the main results, the [`results` setting](../configuring.md#installation-wide-tables) was 20
  passages, its maximum, and the first ten different documents count. The normal
  reply used the default, `auto`.
- **The benchmark's searches:** BM25 and OpenAI embeddings, the second one with
  `text-embedding-3-large`. They were not run again. Their scores are recalculated from
  the document lists on the
  [public leaderboard](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard),
  read on December 24, 2026.
- **The two projects' searches:** they were not run again either. Each covers 511,957
  documents. enterprise-search publishes totals only, and they are copied from its
  [result file](https://github.com/BehroozRazeghi/enterprise-search/blob/a4675f6bdacac2b08db4d49c58de353c5e4fe7c3/results/erb_retrieval.json).
  enterprise-rag publishes
  [scores for each question](https://github.com/deepakdantagani/enterprise-rag/blob/eeaf2a71a1646c7dbd9ca681a8cef81675022a76/docs/eval/runs/2026-09-27-baseline__voyage_4-v0-dense-exact/scored.jsonl)
  at five, ten and twenty documents. The values at one and three documents follow exactly
  from these. Both were read on December 31, 2026.
- **Scores** are averages over questions. 30 of the 500 questions have no right document
  and are left out. 378 have exactly one.
- **No tuning:** the rule for calling a result ahead or behind was fixed before the
  run, and Daecore was not tuned on these questions.

## Check it yourself

The [benchmark folder](https://github.com/tuan-hg/daecore/tree/main/benchmarks/enterprise-rag-bench)
holds the documents that Daecore found for every question. One script recalculates the
scores and search times on this page in a minute, without Daecore. The others repeat the
search with your own installation. The scores of enterprise-search are copied, so the
script leaves them out. The passage counts, build times and memory come from the published
run and are not in the folder.

## Limits

- The documents are synthetic, so results on your own files can differ.
- Other entries on the leaderboard are complete systems, with their own models and
  search steps. This page compares search methods only.

## Related pages

- [Evaluation](../evaluation.md): what the model measurements show and how to read
  them.
- [How search works](../architecture/search.md): scope, ranking and fallbacks.
- [Limitations](../limitations.md#retrieval-and-models): where search needs care.
