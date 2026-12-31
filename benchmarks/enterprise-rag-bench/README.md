# EnterpriseRAG-Bench

These scripts check Daecore's result on
[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), a public
benchmark by Onyx with 500 questions about 511,962 documents. The
[result page](../../docs/benchmarks/enterprise-rag-bench.md) explains the numbers and
their limits.

You need Python 3.12 or newer, and no other packages.

## Check the published scores

This takes a minute and needs no Daecore:

```bash
python score.py
```

It downloads the benchmark's questions with their right documents, and the lists that BM25
and OpenAI embeddings found from the
[public leaderboard](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard).
For Voyage 4 embeddings, it downloads the scores that
[enterprise-rag](https://github.com/deepakdantagani/enterprise-rag) publishes for each
question, and works out at which places the right documents were. Each file has a fixed
version and checksum. Then it scores them all beside Daecore's lists in `results/`:

| File | What it holds |
|---|---|
| `daecore-0.3.15-20-passages.jsonl` | The main result: the reply with 20 passages for each question |
| `daecore-0.3.15-20-passages-repeat.jsonl` | The same again, an hour and a half later, asked by `search.py` |
| `daecore-0.3.15-normal-reply.jsonl` | The reply that an agent gets by default |
| `daecore-0.3.15-20-passages-10240-documents.jsonl` | The same questions on a smaller index, for the search times only |

Each line holds a question's ID, the seconds that the reply took and the documents in
their order.

## Run the search yourself

> [!IMPORTANT]
> Use a computer or container without your own Daecore. The index needs about 20 GB in
> Daecore's folder. Building it took 18.9 hours on an RTX 3060 Ti.

For a quick try of the steps, add `--documents 10240` in step 1. The scores then mean
nothing, because most of the right documents are missing.

1. Unpack the documents into a new folder. This leaves out the questions and answers that
   the archive also holds.

   ```bash
   python prepare.py /path/to/documents
   ```

2. [Install Daecore](../../docs/quickstart.md) and register the folder. It holds only
   plain text, which Daecore does not take by itself, so nothing is indexed yet.

   ```bash
   daecore add /path/to/documents
   ```

3. Open `daecore.toml` in Daecore's folder. Declare the text files under the
   workspace ID that is already there, and ask for 20 passages in each reply:

   ```toml
   [[workspace."ws-example".sources]]
   name = "documents"
   path = "."
   files = ["*.txt"]

   [search]
   results = 20
   ```

4. Build the index. If it stops, the same command goes on where it was.

   ```bash
   daecore refresh --all
   daecore restart
   ```

5. Ask the questions, then score the replies. `search.py` also goes on after a stop.

   ```bash
   python search.py /path/to/documents my-results.jsonl
   python score.py --results my-results.jsonl
   ```

`search.py` connects to Daecore as an agent does. It ends at once if a search ran without
the reranker or on an incomplete index, because such a reply would not measure Daecore.

The published run used Daecore 0.3.15 in a Linux container. Its repeat on the same index
gave the same scores. For 40 of the 500 questions, the first ten documents differed in a
place or in their order. Another version can find other passages, and other hardware gives
other times.
