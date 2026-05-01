"""LoRA fine-tune of bge-base-en-v1.5 on training_set_combined_plus_part3.jsonl.

Replaces the corrupted `eval/phase7e_lora.py`. Pipeline:

  prepare   resolve substrings to chunks via the live index, emit (query, positive)
  mine_neg  for each (query, positive), pick K=7 hard negatives via current LoRA
            embedder + cross-encoder filter (drop candidates scoring > 0.5x positive)
  train     SentenceTransformerTrainer + peft LoraConfig on bge-base-en-v1.5,
            CachedMultipleNegativesRankingLoss with in-batch + mined hard negatives
  export    merge_and_unload the LoRA adapter, optimum-cli export to ONNX,
            write a fastembed-shaped bundle to models/bge-base-lora-v2/

Output bundle is parallel to production (`models/bge-base-lora/`) so the new
embedder can be A/B'd via `DAECORE_LORA_ONNX_DIR` before swap. After eval validates,
either rename or update the env-var override.

Constants chosen from the prior phase7e production run; preserved for reproducibility.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = REPO_ROOT / "tools" / "daecore"
EVAL_DIR = TOOLS_DIR / "eval"
TRAINING_SET = EVAL_DIR / "training_set_v4.jsonl"
INDEX_DB = Path.home() / ".claude" / "daecore" / "index.db"

WORKSPACE = EVAL_DIR / "lora_retrain_workspace_v5"
PAIRS_PATH = WORKSPACE / "pairs.jsonl"
TRAIN_PATH = WORKSPACE / "train.jsonl"
MERGED_DIR = WORKSPACE / "bge_base_merged"
ONNX_DIR_OUT = TOOLS_DIR / "models" / "bge-base-lora-v5"

BASE_MODEL = "BAAI/bge-base-en-v1.5"
N_HARD_NEG = 7
# v5: data-only A/B against v3. Hyperparams reverted to the v3 baseline
# (5 epochs, 1 mined neg/pair, lr=2e-4 linear, warmup_steps=50). Only
# the training corpus changes — training_set_v4.jsonl carries v3's
# 2284 question-form pairs plus 609 keyword-form paraphrases, biased
# toward `pattern_recognition`. v4-tuned bundled hyperparam + data
# changes and regressed real on Q/dense (mrr@10 −5.44pp [−8.99, −2.14]
# ✅, see eval/results/v4_tuned_rejected.md). v5 isolates the data
# variable so attribution is unambiguous.
N_NEG_PER_PAIR = 1
TRAIN_EPOCHS = 5
TRAIN_BATCH = 32
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
LR = 2e-4
WARMUP_STEPS = 50

# ---------------------------------------------------------------------------
# prepare: resolve substrings -> (query, positive_chunk_text)
# ---------------------------------------------------------------------------

def cmd_prepare(args):
    sys.path.insert(0, str(TOOLS_DIR / "src"))
    from daecore import storage

    WORKSPACE.mkdir(parents=True, exist_ok=True)
    entries = []
    with TRAINING_SET.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    print(f"loaded {len(entries)} training entries", file=sys.stderr)

    conn = storage.open_db(str(INDEX_DB))
    chunks = [dict(r) for r in conn.execute(
        "SELECT id, source_path, content FROM chunks ORDER BY rowid"
    ).fetchall()]
    conn.close()
    print(f"loaded {len(chunks)} chunks from index", file=sys.stderr)

    def _resolve(source_file, sub):
        candidates = []
        for c in chunks:
            cp = c.get("source_path") or ""
            same = (
                source_file.endswith(cp)
                or cp.endswith(source_file)
                or Path(source_file).name == Path(cp).name
            )
            if same and sub in (c.get("content") or ""):
                candidates.append(c)
        if not candidates:
            return None
        candidates.sort(key=lambda x: len(x["content"]))
        return candidates[0]

    pairs = []
    failed = 0
    for e in entries:
        for exp in e["expected"]:
            chunk = _resolve(exp["source_file"], exp["matches_substring"])
            if chunk is None:
                failed += 1
                continue
            pairs.append({
                "query_id": e["id"],
                "query": e["question"],
                "positive_chunk_id": chunk["id"],
                "positive_text": chunk["content"],
            })

    with PAIRS_PATH.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(pairs)} pairs to {PAIRS_PATH} ({failed} unresolved)", file=sys.stderr)

# ---------------------------------------------------------------------------
# mine_neg: hard negatives via current embedder + cross-encoder filter
# ---------------------------------------------------------------------------

def cmd_mine_neg(args):
    sys.path.insert(0, str(TOOLS_DIR / "src"))
    from daecore import storage
    from daecore.config import load_config
    from daecore.indexer import make_embedder, query_path_providers, rerank_providers
    from daecore.lora_reranker import make_reranker

    pairs = [json.loads(l) for l in PAIRS_PATH.open(encoding="utf-8") if l.strip()]
    print(f"mining negatives for {len(pairs)} pairs (K={N_HARD_NEG})", file=sys.stderr)

    conn = storage.open_db(str(INDEX_DB))
    chunks = [dict(r) for r in conn.execute(
        "SELECT id, content FROM chunks ORDER BY rowid"
    ).fetchall()]
    chunk_by_id = {c["id"]: c for c in chunks}
    positive_ids = {p["positive_chunk_id"] for p in pairs}

    cfg = load_config(REPO_ROOT / "daecore.toml")
    embedder = make_embedder(providers=query_path_providers(), model_id=cfg.embedder_model)
    reranker = make_reranker(providers=rerank_providers(), model_id=cfg.reranker_model)

    # Embed all chunks once (small corpus).
    print("  embedding corpus ...", file=sys.stderr)
    t0 = time.time()
    chunk_vecs = list(embedder.embed([c["content"] for c in chunks]))
    print(f"  {len(chunk_vecs)} chunk vecs in {time.time()-t0:.1f}s", file=sys.stderr)

    import numpy as np
    chunk_mat = np.asarray(chunk_vecs)  # (N, 768) L2-normalized

    out = []
    for i, p in enumerate(pairs, 1):
        q_vec = next(embedder.embed([p["query"]]))
        sims = chunk_mat @ q_vec
        # Top candidates by dense similarity.
        top_idx = np.argsort(-sims)[:N_HARD_NEG * 4]
        candidates = []
        for idx in top_idx:
            cid = chunks[idx]["id"]
            if cid == p["positive_chunk_id"]:
                continue  # the positive itself
            if cid in positive_ids:
                continue  # another query's positive — not a clean negative
            candidates.append(chunks[idx])
            if len(candidates) >= N_HARD_NEG * 3:
                break

        # Reranker filter: drop candidates scoring > 0.5x positive's score
        # (those are likely real positives the substring resolver missed).
        pos_score = next(iter(reranker.rerank(p["query"], [p["positive_text"]])))
        cand_scores = list(reranker.rerank(p["query"], [c["content"] for c in candidates]))
        kept = [
            c for c, s in zip(candidates, cand_scores)
            if s <= 0.5 * pos_score
        ][:N_HARD_NEG]

        out.append({
            "query": p["query"],
            "positive": p["positive_text"],
            "negatives": [c["content"] for c in kept],
        })
        if i % 50 == 0:
            print(f"  {i}/{len(pairs)}", file=sys.stderr)

    with TRAIN_PATH.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} train rows to {TRAIN_PATH}", file=sys.stderr)
    conn.close()

# ---------------------------------------------------------------------------
# train: sentence-transformers + peft LoRA on bge-base
# ---------------------------------------------------------------------------

def cmd_train(args):
    # pyarrow MUST load before torch on Windows + CUDA — torch's shared
    # libs otherwise clash with pyarrow's loader at first datasets import.
    import pyarrow  # noqa: F401
    # Memory-fragmentation defense for long fp16 LoRA runs on CUDA. v4
    # crashed at step 404/445 (91%, 1h29m elapsed) with
    # CUBLAS_STATUS_EXECUTION_FAILED — characteristic signature of a
    # cublasGemmEx unable to find a contiguous fp16 allocation in a
    # fragmented address space. The expandable_segments allocator
    # mitigates by growing existing segments in place. Set BEFORE
    # `import torch` so the allocator picks it up at init.
    import os as _os
    _os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
    from sentence_transformers.training_args import SentenceTransformerTrainingArguments
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
    from peft import LoraConfig, get_peft_model, TaskType

    rows = [json.loads(l) for l in TRAIN_PATH.open(encoding="utf-8") if l.strip()]
    print(f"training on {len(rows)} pairs (each with up to {N_HARD_NEG} negatives)", file=sys.stderr)

    # Flatten to (anchor, positive, negative) triplets. CachedMNRL handles
    # in-batch negatives plus the explicit mined ones via column expansion.
    # `N_NEG_PER_PAIR` controls how many mined negatives expand per pair —
    # each adds another row with the same (anchor, positive) and a
    # different mined negative, giving the loss more diverse contrastive
    # signal. `mine_neg` already wrote up to `N_HARD_NEG` (=7) negatives
    # per pair; the slice bounds cost.
    triplets = {"anchor": [], "positive": [], "negative": []}
    for r in rows:
        for neg in r["negatives"][:N_NEG_PER_PAIR]:
            triplets["anchor"].append(r["query"])
            triplets["positive"].append(r["positive"])
            triplets["negative"].append(neg)
    if not triplets["anchor"]:
        # Pairs-only fallback if mining produced no negatives
        triplets = {"anchor": [r["query"] for r in rows], "positive": [r["positive"] for r in rows]}
    ds = Dataset.from_dict(triplets)

    model = SentenceTransformer(BASE_MODEL)
    # Apply LoRA to the underlying transformer (q/k/v/dense projections).
    transformer = model._first_module().auto_model
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=["query", "key", "value", "dense"],
        bias="none", task_type=TaskType.FEATURE_EXTRACTION,
    )
    peft_model = get_peft_model(transformer, lora_cfg)
    model._first_module().auto_model = peft_model
    peft_model.print_trainable_parameters()

    loss = CachedMultipleNegativesRankingLoss(model)
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(WORKSPACE / "trainer_out"),
        num_train_epochs=TRAIN_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH,
        learning_rate=LR,
        warmup_steps=WARMUP_STEPS,
        fp16=torch.cuda.is_available(),
        logging_steps=20,
        # Save once per epoch, keep last 2 — bounds disk at ~1.2GB and
        # leaves a recovery floor of ~3 min on any cublas/driver crash.
        # Final epoch's merged model is the production candidate; earlier
        # checkpoints exist only as forensic fallbacks.
        save_strategy="epoch",
        save_total_limit=2,
        report_to=["none"],
        dataloader_num_workers=0,
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=targs, train_dataset=ds, loss=loss,
    )
    trainer.train()

    # Merge LoRA back into the base, save merged model for ONNX export.
    print("merging LoRA adapter", file=sys.stderr)
    merged = peft_model.merge_and_unload()
    model._first_module().auto_model = merged
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    model.save(str(MERGED_DIR))
    print(f"saved merged model to {MERGED_DIR}", file=sys.stderr)

# ---------------------------------------------------------------------------
# export: optimum-cli ONNX export -> models/bge-base-lora-v2/
# ---------------------------------------------------------------------------

def cmd_export(args):
    # pyarrow MUST load before torch on Windows + CUDA — same constraint
    # as cmd_train. The optimum-cli.exe entry-point script imports torch
    # before pyarrow internally, which segfaults at ONNX-export time
    # (STATUS_ACCESS_VIOLATION = 0xC0000005). Calling
    # `optimum.commands.optimum_cli.main` inline with pyarrow imported
    # first sidesteps that load-order bug.
    import pyarrow  # noqa: F401
    import os as _os
    if not MERGED_DIR.exists():
        sys.exit(f"missing {MERGED_DIR}; run train first")
    if ONNX_DIR_OUT.exists():
        shutil.rmtree(ONNX_DIR_OUT)
    ONNX_DIR_OUT.mkdir(parents=True)

    # `--library-name sentence_transformers` makes optimum export the
    # full SentenceTransformer pipeline (transformer + pooling + norm),
    # matching `lora_embedder.LoraOnnxEmbedder`'s expected layout.
    cli_argv = [
        "optimum-cli", "export", "onnx",
        "--model", str(MERGED_DIR),
        "--task", "feature-extraction",
        "--library-name", "sentence_transformers",
        str(ONNX_DIR_OUT),
    ]
    # Disable transformers' TF backend — the user-site tensorflow
    # install that's bleeding into the venv loads slowly and isn't
    # needed for PyTorch → ONNX export.
    _os.environ["USE_TF"] = "0"
    _os.environ["TRANSFORMERS_NO_TF"] = "1"
    print(f"running inline: {' '.join(cli_argv)}", file=sys.stderr)
    saved_argv = sys.argv
    sys.argv = cli_argv
    try:
        from optimum.commands.optimum_cli import main as optimum_main
        optimum_main()
    finally:
        sys.argv = saved_argv
    print(f"exported ONNX bundle to {ONNX_DIR_OUT}", file=sys.stderr)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("prepare", cmd_prepare), ("mine_neg", cmd_mine_neg),
                     ("train", cmd_train), ("export", cmd_export)):
        sub = sp.add_parser(name)
        sub.set_defaults(func=fn)
    sub = sp.add_parser("all")
    sub.set_defaults(func=lambda a: [cmd_prepare(a), cmd_mine_neg(a), cmd_train(a), cmd_export(a)])
    args = ap.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
