# Distributing LoRA bundles — `daecore pull` and `daecore publish`

A LoRA bundle is the output of a LoRA training workflow packaged for distribution:
a directory containing `model.onnx`, `tokenizer.json`, `config.json`, the
HF tokenizer side-cars, and a SHA256-pinned `manifest.json`. Bundles
ride GitHub Releases, identified by `<namespace>/<name>[@<tag>]`.

This page is the operational spec — schema, trust chain, recipes.

## Why a manifest

The bundle directory by itself is only bytes on disk; nothing inside it
proves *who* trained it, *what* it was trained on, *what improvement* it
delivered, or *whether the bytes have been tampered with* since
publishing. The manifest answers all four:

- `sha256` pins every required file. A tampered byte fails verify.
- `corpus.{url, sha256}` and `golden_set.sha256` make the training
  reproducible — a third party can re-derive the bundle to confirm.
- `eval` carries a held-out recall@k point estimate against the base
  model and a `delta_pp` lift figure; `daecore publish` refuses to write
  the manifest at all if `delta_pp` falls below the configured gate
  (default 3 percentage points).
- `schema_version` lets future Daecore versions break the schema cleanly.

## Trust chain

```
       TLS to github.com
            │
            ▼
   manifest.json (signed by URL — github.com authenticates it)
            │   sha256 entries
            ▼
   model.onnx · tokenizer.json · config.json (verified at install)
```

`daecore pull` fetches the manifest first, validates schema, then
downloads the archive. After extraction it re-hashes every file and
compares against `manifest.sha256`. Any mismatch fails closed: the
partial download is moved to `<cache>/<ns>/<name>/<tag>.rejected/` for
forensics; the install path is never touched.

The default registry allow-list is `tuan-hg` (the default Daecore
publisher). To install bundles from a different namespace — at your own
risk; an arbitrary bundle runs ONNX in your process — set
`DAECORE_ALLOW_ARBITRARY_BUNDLES=1`.

## Manifest schema (`schema_version=1`)

```jsonc
{
  "schema_version": 1,
  "daecore_version": "0.2.0",
  "name": "tuan-hg/bge-base-eng-v1",
  "base_model": "BAAI/bge-base-en-v1.5",
  "embed_dim": 768,
  "sha256": {
    "model.onnx":            "<64 hex chars>",
    "tokenizer.json":        "<64 hex chars>",
    "config.json":           "<64 hex chars>",
    "tokenizer_config.json": "<64 hex chars>",
    "special_tokens_map.json": "<64 hex chars>"
  },
  "lora": { "r": 16, "alpha": 32, "dropout": 0.1, "epochs": 5 },
  "training": {
    "queries": 187,
    "triples": 1309,
    "hard_negatives_per_query": 7
  },
  "corpus": {
    "url": "https://github.com/<corpus-repo>/archive/<sha>.tar.gz",
    "sha256": "<64 hex chars>",
    "license": "Apache-2.0"
  },
  "golden_set": { "sha256": "<64 hex chars>", "size": 187 },
  "eval": {
    "k": 10,
    "base_model_recall": 0.612,
    "this_lora_recall": 0.683,
    "delta_pp": 7.1,
    "lift_gate_pp": 3.0
  }
}
```

`schema_version` is the only field guaranteed stable across major
Daecore releases. New fields will be additive; renames or removals will
bump the schema.

## End-user: `daecore pull`

```sh
daecore pull tuan-hg/bge-base-eng-v1
# or pin a specific tag
daecore pull tuan-hg/bge-base-eng-v1@v0.2.0
```

The bundle installs to `~/.cache/daecore/bundles/<namespace>/<name>/<tag>/`
(override with `--cache <dir>` or `DAECORE_BUNDLE_CACHE`). `daecore pull`
prints the env-var lines you need:

```sh
export DAECORE_EMBED_MODEL=daecore/bge-base-eng-v1
export DAECORE_LORA_ONNX_DIR=~/.cache/daecore/bundles/tuan-hg/bge-base-eng-v1/v0.2.0
daecore refresh
```

Re-running `daecore pull` is idempotent — if the installed copy
already verifies, it's left alone. Pass `--force` to re-download
(useful when a release was re-cut under the same tag).

## Publishing a bundle: `daecore publish`

`publish` does NOT upload — it stamps a `manifest.json` into the bundle
dir, gated on a held-out recall@k lift threshold. Network upload (`gh
release upload`) stays a separate step so CI can run it with scoped
write credentials.

```sh
# 1) Run eval on this LoRA against the held-out split
daecore eval --golden eval/eng-kb/holdout.jsonl \
           --output eval/results-this.json
# 2) Run eval on the BASE model (same golden, same index, same seed)
DAECORE_EMBED_MODEL=BAAI/bge-base-en-v1.5 \
  daecore eval --golden eval/eng-kb/holdout.jsonl \
             --output eval/results-base.json
# 3) Stamp the manifest (refuses if delta < 3pp)
daecore publish ./models/bge-base-eng-v1 \
  --name tuan-hg/bge-base-eng-v1 \
  --base-model BAAI/bge-base-en-v1.5 \
  --embed-dim 768 \
  --eval-json eval/results-this.json \
  --base-eval-json eval/results-base.json \
  --golden eval/eng-kb/golden.jsonl \
  --lora '{"r":16,"alpha":32,"dropout":0.1,"epochs":5}' \
  --training '{"queries":187,"triples":1309,"hard_negatives_per_query":7}' \
  --corpus '{"url":"https://github.com/.../archive/<sha>.tar.gz","sha256":"...","license":"Apache-2.0"}'
# 4) Package + upload (separate step — scoped credentials)
tar -czf bge-base-eng-v1.tar.gz -C models bge-base-eng-v1
gh release upload v0.2.0 \
  bge-base-eng-v1.tar.gz \
  models/bge-base-eng-v1/manifest.json \
  --repo tuan-hg/daecore
```

The release MUST publish the bundle as TWO assets:
`<bundle_name>.tar.gz` and `<bundle_name>.manifest.json`. The pull
client fetches the manifest first (small, fast) so it can fail
loud BEFORE downloading the archive.

### Lift gate

`--lift-gate <pp>` (default `3.0`) sets the minimum recall@k delta over
the base model's eval result. Below the gate, `daecore publish` raises
`BundleLiftGateError` and refuses to write `manifest.json`. The gate is
the "don't ship a no-lift LoRA" insurance — quietly-worse models in
users' hands erode the README claim faster than shipping nothing.

To lower the gate (and document why), pass `--lift-gate 1.5` etc. If
your LoRA legitimately doesn't beat the base model, **don't ship it.**
Improve curation or hyperparams and retry.

### Reproducibility

The fields that earn their place are the ones that let an outsider
re-derive the bundle:

- `corpus.url` + `corpus.sha256` — point at a fixed snapshot, not a
  branch tip.
- `golden_set.sha256` + `golden_set.size` — proves the training data.
- `lora.{r, alpha, dropout, epochs}` + `training.{queries, triples,
  hard_negatives_per_query}` — exact recipe.
- `eval.{base_model_recall, this_lora_recall, delta_pp}` — held-out
  numbers a third party can match (within sampling noise) by re-running
  `daecore eval` against a freshly-rebuilt index.

If any of those fields are missing in a published bundle, treat it as
yellow-flag — a required evidence step was skipped.
