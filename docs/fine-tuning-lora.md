# Fine-tuning a LoRA on your corpus

The current wheel can load local or pulled LoRA bundles, but it does
not package the trainer. This page documents the workflow for producing
an ONNX bundle outside the shipped CLI, then pointing Daecore at it.
Typical lift: +5pp recall@10 on the corpus used for training.

This is an opt-in step. Daecore works fine without it — the default
embedder is solid, and a poorly-built LoRA can hurt more than help.
The decision rule below is conservative on purpose.

## Decision rule: should you train?

All four must be true:

1. **You have a real golden set with ≥ 100 entries.** See
   [`building-a-golden-set.md`](building-a-golden-set.md). Below 100,
   LoRA training overfits — it memorizes the golden set instead of
   learning your corpus's vocabulary.
2. **Your indexed corpus has ≥ 100 chunks.** `daecore stats` reports
   `chunks: <N>` per source. Below this, the contrastive pairs are too
   sparse to learn from.
3. **You have a CUDA or DirectML GPU available.** CPU training is
   technically possible but takes ~3-4 hours. Not recommended.
4. **The off-the-shelf baseline is missing things you can name.**
   Run `daecore eval --golden-path <golden-set.jsonl>` when you have a
   golden set; otherwise spot-check with `daecore search` against ten
   queries you know the answer to. If recall@5 is already comfortable,
   the LoRA may not move the needle outside its training distribution.

If you can't say yes to all four, skip training. Use `daecore search`
+ threshold tuning instead.

## What the training pipeline does

```
golden_set.jsonl
       │
       ▼
   resolve  — match each entry's matches_substring to a real chunk_id
       │     in the index. Drops entries whose target chunk doesn't
       │     exist (they'd train against nothing).
       ▼
   mine_neg — for each (query, positive_chunk), find N hard negatives:
       │     chunks whose dense similarity to the query is high but
       │     which are NOT the positive. Default N = 7.
       ▼
   train    — sentence-transformers + PEFT LoRA over BGE-base
       │     (lora_r=16, alpha=32, dropout=0.1, lr=2e-4, 5 epochs).
       │     Loss: MultipleNegativesRankingLoss with the mined
       │     hard-negs as in-batch negatives.
       ▼
   export   — merge LoRA weights into the base model, ONNX-export via
              optimum, write a self-contained bundle dir.
```

The resulting bundle (~435 MB) lives at `--output` (default
`models/<repo>-lora/`) and contains:

- `model.onnx` — merged + quantized embedder graph
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`
- `config.json` — model arch metadata
- `1_Pooling/config.json` — sentence-transformers pooling head config

Point daecore at it via `daecore.toml`:

```toml
[embedder]
model = "daecore/<your-name>"   # any value starting with "daecore/" is
                               # treated as a local LoRA bundle
```

And set `DAECORE_LORA_ONNX_DIR=<path-to-output-dir>` in your environment
(or `.mcp.json` env block).

## Cost

On a consumer GPU (RTX 3060 Ti / DML Windows):

| Step | Time | Peak GPU memory |
|---|---|---|
| resolve + mine_neg | ~30 s | ~2 GB |
| train (5 epochs, batch 32) | ~5 min | ~6 GB |
| ONNX export + merge | ~2 min | ~3 GB |
| **total** | **~8 min** | **~6 GB peak** |

CPU-only training is possible (`--no-cuda`) but takes 3-4 hours and is
not recommended.

Disk: the `<output>.workspace/` sibling dir holds intermediate
artifacts (~1.5 GB) during training; it's safe to delete after.

## Training dependencies

The current wheel does not publish a training extra. A source build of
the trainer needs the same dependency families:

- `transformers==4.45.2`
- `peft==0.13.2`
- `accelerate>=0.30`
- `sentence-transformers==3.4.1`
- `optimum[onnxruntime]>=1.24`
- a few smaller deps (`datasets`, `pyarrow`, `onnx`)

The pinned versions are deliberate. Newer transformers / peft combos
have introduced breaking changes mid-train in prior experiments.
Loosen them only after validating the full train/export/eval cycle.

## Produce a bundle

Use a source-build or external training entry point to read
`eval/golden_set.jsonl` and write an ONNX bundle under
`models/<your-repo>-lora/`. The shipped `daecore train` command exits
with guidance instead of running a trainer.

Typical training scripts expose these knobs:

| Flag | Default | When to change |
|---|---|---|
| `--base-model` | `BAAI/bge-base-en-v1.5` | Almost never. Other bases need different LoRA shapes. |
| `--epochs` | `5` | More if loss is still dropping at epoch 5; fewer if recall@5 starts dropping mid-train. |
| `--batch-size` | `32` | Lower if you OOM. Higher only with more GPU memory + a longer-converging schedule. |
| `--lr` | `2e-4` | Lower (e.g. `1e-4`) if loss is unstable / NaN. Higher rarely helps. |
| `--lora-r` | `16` | 8 if you're memory-bound; 32 if you have headroom and want more capacity. |
| `--lora-alpha` | `32` | Keep at `2 × lora_r` per common practice. |
| `--lora-dropout` | `0.1` | 0.0–0.2 range; rarely worth tuning. |
| `--hard-negatives` | `7` | 3–10 range. More = harder samples but slower. |
| `--no-cuda` | (unset) | Set to force CPU training (~3-4 h). |

## Evaluate the result

Always evaluate before/after. Use `daecore eval --golden-path
<golden-set.jsonl>` to compare recall@k, MRR, nDCG, latency, and
bootstrap confidence intervals before and after the model swap. If you
do not have a golden set yet, compare `daecore search` results on a
handful of queries you know the answers to.

A good LoRA shows:

- **+3 to +7pp recall@10 on the training golden set.** Bigger lifts
  often signal overfit.
- **Comparable lift on a held-out set** (split off ~20% of your
  golden set before training; eval on that subset).
- **Stable behavior on out-of-distribution queries** (queries
  unrelated to your corpus shouldn't suddenly spike or collapse).

Bad signs:

- **Training-set recall jumps +15pp; held-out drops** → overfit.
  Reduce epochs (try 2–3) or increase LoRA dropout.
- **Loss plateaus immediately** → the golden set is too easy. The
  embedder already has the right signal; LoRA can only learn what's
  *missing* from the base, and there's nothing missing.
- **NaN loss** → reduce learning rate; check for empty `expected[]`
  entries in the golden set.

## When to retrain

Whenever:

- The corpus has grown by >50% since the last training run, AND
- The golden set has been updated to reflect the new content.

Retraining quarterly with a refreshed golden set is a reasonable
cadence. Retraining weekly is overkill — the corpus + golden-set
updates aren't usually large enough to move the needle.

## Skip the LoRA when

- Your corpus is < 100 chunks. The default embedder generalizes fine.
- You have no GPU. The CPU path works but is slow enough to discourage
  iteration.
- You can't articulate what's missing from baseline retrieval. "It
  feels off" isn't enough — fine-tuning needs a measurable gap.
- You're chasing a recall@5 jump when fusion-mode tuning (`mode = "tm2c2"`,
  `alpha = 0.7-0.8`) hasn't been tried. Sometimes the win is in the
  fusion math, not the embedding space.

## What the training workflow does not do

- Train the cross-encoder reranker. Reranker LoRA experiments live under
  `eval/`, but they are not exposed through the CLI.
- Multilingual fine-tuning. The BGE-base teacher is English-only.
- Continual / online training. Each training run is from-scratch off
  the base model.

## Distribution

The current release does NOT ship pre-trained LoRA weights. The default
`bge-base-en-v1.5` is the universal baseline, and LoRA quality depends
heavily on the corpus used for training. A LoRA trained on someone
else's docs underperforms the off-the-shelf baseline on yours. The
intentional shape: produce a local bundle, point Daecore at it, keep it
local.

If a public benchmark / shared LoRA story emerges later, this doc will
be updated.
