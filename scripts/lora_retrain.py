"""LoRA fine-tuning of gte-modernbert-base for Daecore retrieval.

Commands:

  prepare   (legacy) read ft_pool_pairs.jsonl (produced by ft_pool_prepare.py)
            and emit (query, positive_chunk_id, positive_text) pairs.jsonl
  mine_neg  (legacy) embed all index chunks with the GPU embedder provider;
            for each pair select K=7 hard negatives by dense similarity then
            filter with the reranker (keep candidates scoring at least
            NEG_MARGIN raw logits below the positive); write train.jsonl
  train     peft LoraConfig on gte-modernbert-base with listwise soft-label
            distillation: CLS-pooled, L2-normalized cosine sims scored against
            a graded teacher's relevance scores via temperature-scaled soft
            cross-entropy. Consumes the graded distill train/dev JSONL from
            ``eval/scripts/retrieval/build_distill_trainset.py``. Soft-grade
            distillation is scale-invariant, so it sidesteps MarginMSE
            scale-matching and the base-anchored-negative failure mode of
            margin mining — prepare/mine_neg are retained for reference only.
            ``--objective infonce`` instead trains a multi-positive supervised
            contrastive loss with in-batch negatives — a retriever-shaped
            objective where positives must beat the whole batch's passage pool,
            not just re-order one candidate list — selected on a global dev MRR.
  export    merge_and_unload the LoRA adapter, optimum-cli ONNX export,
            dynamic int8 quantization via _ft_onnx.quantize_to_int8

The output bundle ``models/gte-modernbert-lora/`` is parallel to any existing
bundle so it can be A/B tested through ``[embedder].lora_dir`` before swapping
the configured embedder. Mining/training constants are exposed as argparse flags.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from daecore.inference.sequence_budget import DENSE_SEQUENCE_BUDGET  # noqa: E402

TRAINING_DIR = REPO_ROOT / "eval" / "private" / "training_sets"
POOL_PAIRS_PATH = TRAINING_DIR / "ft_pool_pairs.jsonl"
INDEX_DB = Path.home() / ".claude" / "daecore" / "index.db"

WORKSPACE = REPO_ROOT / "eval" / "private" / "training_sets" / "lora_retrain_workspace_gte"
PAIRS_PATH = WORKSPACE / "pairs.jsonl"
TRAIN_PATH = WORKSPACE / "train.jsonl"
MERGED_DIR = WORKSPACE / "gte_modernbert_merged"
ONNX_DIR_OUT = REPO_ROOT / "models" / "gte-modernbert-lora"

# Distillation sets (graded teacher), built by
# eval/scripts/retrieval/build_distill_trainset.py. Train and dev are SEPARATE
# files; the builder removes cross-split source lineage and the trainer never
# splits internally, so dev-checkpoint selection stays honest.
_DISTILL_SET_DIR = TRAINING_DIR / "retrieval_v8"
_DEFAULT_DISTILL_TRAIN = _DISTILL_SET_DIR / "train.jsonl"
_DEFAULT_DISTILL_DEV = _DISTILL_SET_DIR / "dev.jsonl"

BASE_MODEL = "Alibaba-NLP/gte-modernbert-base"
# ModernBERT LoRA target: "all-linear" lets peft discover every nn.Linear,
# including both the attention projections (Wqkv/Wo) and the FFN layers (Wi).
# The operator can narrow to explicit layer names after `print(model)` if
# training is slow or adapters are overly large.
LORA_TARGET_MODULES = "all-linear"
N_HARD_NEG = 7
# A clean hard negative must score this many reranker logits BELOW the positive.
# 1.0 (vs the earlier 2.0) widens mining into the harder confusable band:
# candidates scoring >=1.0 reranker-logit below the positive now qualify, where
# 2.0 kept only easy negatives the model already separates. Anything scoring
# at/above the positive is still excluded as a likely false-negative the
# substring resolver missed. A margin — not a 0.5x multiplier — because the
# reranker emits signed raw logits: a multiplicative gate inverts when the
# positive's logit is <= 0 (common on synthetic pairs the base reranker scores
# low) and would keep candidates scoring ABOVE the positive as "negatives".
NEG_MARGIN = 1.0
N_NEG_PER_PAIR = 1
TRAIN_EPOCHS = 2
TRAIN_BATCH = 32
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
LR = 2e-5
WARMUP_STEPS = 50
MAX_LENGTH = DENSE_SEQUENCE_BUDGET
# Distillation temperature (mirrors the reranker). Softens teacher and student
# distributions so the loss carries the full graded shape; T^2 in the loss keeps
# the gradient magnitude ~constant across T.
TEMP = 2.0
# Logit scale for the bi-encoder. Cosine sims of L2-normalized embeddings live in
# [-1, 1] — too flat to act as softmax logits directly. Multiplying by SIM_SCALE
# (20.0 is the standard normalized-embedding temperature, == 1/0.05) sharpens
# them into usable logits before the temperature softmax. Constant (not learned)
# for reproducibility.
SIM_SCALE = 20.0

# Retriever (InfoNCE) objective. SIM_SCALE doubles as the contrastive logit
# scale: 20.0 == temperature 0.05, the standard for L2-normalized embeddings.
# The batch IS the contrastive batch — every other query's passages are in-batch
# negatives — so a larger batch means more negatives, bounded by GPU memory.
# Positives and negatives are defined by the graded teacher, never by the
# student's own similarity, so the objective carries no self-distillation loop.
INFONCE_SCALE = SIM_SCALE
INFONCE_BATCH = 8
SHUFFLE_SEED = 13


def _tokenize_texts(tokenizer, texts: list[str]):
    """Tokenize training text with the exact served input geometry."""
    return tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )


# ---------------------------------------------------------------------------
# prepare: read pool pairs -> emit pairs.jsonl for mine_neg
# ---------------------------------------------------------------------------

def cmd_prepare(args) -> None:
    if not POOL_PAIRS_PATH.is_file():
        sys.exit(
            f"missing {POOL_PAIRS_PATH}; run ft_pool_prepare.py first:\n"
            f"  python scripts/ft_pool_prepare.py"
        )
    pool = [json.loads(line) for line in POOL_PAIRS_PATH.open(encoding="utf-8") if line.strip()]
    print(f"loaded {len(pool)} pool pairs", file=sys.stderr)

    WORKSPACE.mkdir(parents=True, exist_ok=True)
    pairs = [
        {
            "query": p["query"],
            "positive_chunk_id": p["positive_chunk_id"],
            "positive_text": p["positive_text"],
        }
        for p in pool
    ]
    with PAIRS_PATH.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(pairs)} pairs to {PAIRS_PATH}", file=sys.stderr)


# ---------------------------------------------------------------------------
# mine_neg: hard negatives via GPU embedder + reranker filter
# ---------------------------------------------------------------------------

def cmd_mine_neg(args) -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from daecore import storage
    from daecore.config import load_config
    from daecore.inference.lora_reranker import make_reranker
    from daecore.inference.providers import _embedder_providers, rerank_providers
    from daecore.retrieval.indexer import make_embedder

    pairs = [json.loads(line) for line in PAIRS_PATH.open(encoding="utf-8") if line.strip()]
    print(f"mining negatives for {len(pairs)} pairs (K={N_HARD_NEG})", file=sys.stderr)

    conn = storage.open_db(str(INDEX_DB))
    chunks = [
        dict(r) for r in conn.execute(
            "SELECT id, content FROM chunks ORDER BY rowid"
        ).fetchall()
    ]
    conn.close()
    positive_ids = {p["positive_chunk_id"] for p in pairs}

    cfg = load_config(REPO_ROOT / "daecore.toml")
    # GPU providers for bulk corpus embedding — single-query CPU overhead would
    # dominate at 1000+ chunks; _embedder_providers() picks DML > CUDA > CPU.
    embedder = make_embedder(providers=_embedder_providers(), model_id=cfg.embedder_model)
    reranker = make_reranker(providers=rerank_providers(), model_id=cfg.reranker_model)

    print("  embedding corpus ...", file=sys.stderr)
    t0 = time.time()
    chunk_vecs = list(embedder.embed([c["content"] for c in chunks]))
    print(f"  {len(chunk_vecs)} chunk vecs in {time.time()-t0:.1f}s", file=sys.stderr)

    import numpy as np
    chunk_mat = np.asarray(chunk_vecs)  # (N, 768) L2-normalised

    out = []
    low_neg = 0
    for i, p in enumerate(pairs, 1):
        q_vec = next(iter(embedder.embed([p["query"]])))
        sims = chunk_mat @ q_vec
        top_idx = np.argsort(-sims)[:N_HARD_NEG * 4]
        candidates = []
        for idx in top_idx:
            cid = chunks[idx]["id"]
            if cid == p["positive_chunk_id"]:
                continue
            if cid in positive_ids:
                continue  # another pair's positive — ambiguous negative
            candidates.append(chunks[idx])
            if len(candidates) >= N_HARD_NEG * 3:
                break

        # Reranker filter: a clean hard negative must score a clear margin
        # BELOW the positive on the reranker's raw signed logits. Candidates
        # within NEG_MARGIN of (or above) the positive are likely true positives
        # the substring resolver missed, so they are dropped rather than mined.
        pos_score = next(iter(reranker.rerank(p["query"], [p["positive_text"]])))
        cand_scores = list(reranker.rerank(p["query"], [c["content"] for c in candidates]))
        kept = [
            c for c, s in zip(candidates, cand_scores, strict=False)
            if pos_score - s >= NEG_MARGIN
        ][:N_HARD_NEG]
        if len(kept) < 2:
            low_neg += 1

        out.append({
            "query": p["query"],
            "positive": p["positive_text"],
            "negatives": [c["content"] for c in kept],
        })
        if i % 50 == 0:
            print(f"  {i}/{len(pairs)}", file=sys.stderr)

    print(f"  {low_neg}/{len(pairs)} pairs left <2 hard negatives (margin={NEG_MARGIN}) — "
          f"the reranker trainer skips those; the embedder trainer still uses the pair",
          file=sys.stderr)
    with TRAIN_PATH.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} train rows to {TRAIN_PATH}", file=sys.stderr)


# ---------------------------------------------------------------------------
# train: sentence-transformers + peft LoRA on gte-modernbert-base
# ---------------------------------------------------------------------------

def _ndcg_at_10(scores, teacher) -> float:
    """Graded NDCG@10 of a ranking induced by `scores` against `teacher` gains.

    `scores` ranks the candidates (descending); `teacher` holds the relevance
    grade per candidate (the gain). DCG uses gain `2**g - 1` discounted by
    `log2(rank+2)` (0-indexed rank). IDCG is the same with candidates sorted by
    teacher grade descending. Returns DCG/IDCG, or 0.0 when IDCG==0 (no graded
    candidate to reward). `scores` may be a torch tensor or a python list.
    """
    import math

    order = sorted(range(len(scores)), key=lambda j: float(scores[j]), reverse=True)
    dcg = sum(
        (2 ** teacher[idx] - 1) / math.log2(rank + 2)
        for rank, idx in enumerate(order[:10])
    )
    ideal = sorted(teacher, reverse=True)
    idcg = sum(
        (2 ** g - 1) / math.log2(rank + 2)
        for rank, g in enumerate(ideal[:10])
    )
    return dcg / idcg if idcg > 0 else 0.0


def _infonce_dev_mrr(encode, dev_rows, dev, amp):
    """Global dev MRR for the retriever objective: each dev query's positives
    ranked against the ENTIRE dev passage bank, not a per-row candidate list.
    Retrieval-shaped, so checkpoint selection tracks corpus ranking rather than
    local re-ordering of an already-retrieved list."""
    import torch

    rows = [r for r in dev_rows
            if any(c["teacher_score"] >= 2 for c in r["candidates"]) and len(r["candidates"]) >= 2]
    if not rows:
        return 0.0
    qtexts = [r["query"] for r in rows]
    texts, owner, is_pos = [], [], []
    for ri, r in enumerate(rows):
        for c in r["candidates"]:
            texts.append(c["text"])
            owner.append(ri)
            is_pos.append(c["teacher_score"] >= 2)

    def _bank(items, sub=128):
        return torch.cat([encode(items[i:i + sub]) for i in range(0, len(items), sub)], dim=0)

    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
        q_emb = _bank(qtexts)              # (Nq, d)
        p_emb = _bank(texts)              # (P, d)
        sims = (q_emb @ p_emb.T).float()  # (Nq, P)
    owner_t = torch.tensor(owner, device=sims.device)
    pos_t = torch.tensor(is_pos, device=sims.device)
    order = sims.argsort(dim=1, descending=True)
    mrr = 0.0
    for i in range(len(rows)):
        tgt = (owner_t == i) & pos_t            # this query's positives in the bank
        hit = tgt[order[i]].nonzero()           # ranked positions of those positives
        if len(hit):
            mrr += 1.0 / (int(hit[0]) + 1)
    return mrr / len(rows)


def _infonce_loss(logits, owner_t, gain_t, gain_weight):
    """Multi-positive InfoNCE from a (B, P) query-passage logit matrix.

    owner_t (P,): which query 0..B-1 owns each passage. gain_t (P,): graded gain
    per passage, >0 iff it is a positive. For each query, its positives must beat
    a negative pool = every passage EXCEPT that query's own positives (its own
    graded non-positives + all other queries' passages). Each positive
    contributes log P(positive over its pool), weighted by gain unless
    gain_weight is off. Other positives of the same query are excluded from its
    own denominator so positives are not pushed apart."""
    import torch

    B = logits.shape[0]
    own = owner_t.unsqueeze(0) == torch.arange(B, device=logits.device).unsqueeze(1)  # (B,P)
    pos_mask = own & (gain_t.unsqueeze(0) > 0)                    # query i's own positives
    neg_logits = logits.masked_fill(pos_mask, float("-inf"))
    lse_neg = torch.logsumexp(neg_logits, dim=1)                  # (B,) over each query's negatives
    pos_idx = pos_mask.nonzero(as_tuple=False)                   # (Npos, 2): (query, passage)
    i_ix, j_ix = pos_idx[:, 0], pos_idx[:, 1]
    s_ip = logits[i_ix, j_ix]                                    # (Npos,)
    logp = s_ip - torch.logaddexp(s_ip, lse_neg[i_ix])          # log P(positive over its neg pool)
    w = gain_t[j_ix] if gain_weight else torch.ones_like(logp)
    return -(w * logp).sum() / w.sum().clamp_min(1e-6)


def _train_infonce(peft_model, encode, train_rows, dev_rows, opt, scaler, sched,
                   dev, amp, epochs, batch, scale, gain_weight):
    """Multi-positive supervised InfoNCE for the bi-encoder retriever.

    Each batch is a real contrastive batch. A query's graded positives
    (teacher_score >= 2) must out-score a pool of negatives drawn from the rest
    of the batch: the query's own teacher-graded non-positives AND every other
    query's passages (cross-query in-batch negatives). The distillation
    objective's per-row softmax only ever saw one base-retrieved candidate list;
    here the negatives are global to the batch, so the encoder gets pressure to
    separate positives from unrelated chunks corpus-wide, not just to re-order a
    list it already ranks well. Positives and negatives are defined by the graded
    teacher, never the student's own similarity, so there is no self-distillation
    loop.

    Multi-positive: each positive contributes a term, weighted by its graded gain
    (2**score - 1) unless gain_weight is off. Checkpoint selection uses the global
    dev MRR from _infonce_dev_mrr."""
    import copy
    import random

    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    rng = random.Random(SHUFFLE_SEED)
    rows = [r for r in train_rows
            if any(c["teacher_score"] >= 2 for c in r["candidates"]) and len(r["candidates"]) >= 2]

    def _bank(items, sub=64):
        return torch.cat([encode(items[i:i + sub]) for i in range(0, len(items), sub)], dim=0)

    best_dev, best_state = -1.0, None
    for ep in range(epochs):
        rng.shuffle(rows)
        peft_model.train()
        total_loss, n_steps = 0.0, 0
        for bstart in range(0, len(rows), batch):
            brows = rows[bstart:bstart + batch]
            if len(brows) < 2:
                continue   # need >=2 queries for cross-query in-batch negatives
            queries = [r["query"] for r in brows]
            texts, owner, gain = [], [], []
            for ri, r in enumerate(brows):
                for c in r["candidates"]:
                    texts.append(c["text"])
                    owner.append(ri)
                    s = c["teacher_score"]
                    gain.append((2.0 ** s - 1.0) if s >= 2 else 0.0)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                q_emb = encode(queries)        # (B, d)
                p_emb = _bank(texts)           # (P, d)
                # fp32 for a numerically stable masked logsumexp over negatives.
                logits = (q_emb @ p_emb.T).float() * scale     # (B, P)
            owner_t = torch.tensor(owner, device=logits.device)
            gain_t = torch.tensor(gain, device=logits.device, dtype=torch.float32)
            loss = _infonce_loss(logits, owner_t, gain_t, gain_weight)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()
            total_loss += float(loss)
            n_steps += 1

        peft_model.eval()
        dev_mrr = _infonce_dev_mrr(encode, dev_rows, dev, amp)
        peft_model.train()
        print(f"epoch {ep + 1}/{epochs} loss {total_loss / max(n_steps, 1):.4f} "
              f"({len(rows)} rows / {n_steps} batches) dev_mrr {dev_mrr:.4f} "
              f"(n_dev={len(dev_rows)})", file=sys.stderr)
        if dev_mrr > best_dev:
            best_dev = dev_mrr
            best_state = copy.deepcopy(get_peft_model_state_dict(peft_model))

    if best_state is not None:
        set_peft_model_state_dict(peft_model, best_state)
        print(f"restored best-dev adapter (dev_mrr {best_dev:.4f})", file=sys.stderr)
    return best_state, best_dev


def _train_distill(peft_model, encode, train_rows, dev_rows, opt, scaler, sched,
                   dev, amp, epochs, batch, temp):
    """Listwise soft-label distillation of the bi-encoder (the default objective).

    Embed the query and its candidates, take cosine sims, and match the student's
    softmax over candidates to the teacher's softmax over teacher_score —
    temperature-scaled soft cross-entropy. One row at a time (query + ~12
    candidates), grad-accumulated over `batch` rows. Selected on a graded
    candidate-list NDCG@10."""
    import copy

    import torch
    import torch.nn.functional as F
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    best_dev = -1.0
    best_state = None
    peft_model.train()
    for ep in range(epochs):
        total_loss = 0.0
        opt.zero_grad()
        n_contrib = 0     # contributing (non-skipped) rows in this accum window
        contributed = 0   # epoch total, for the log line
        for row in train_rows:
            candidates = row["candidates"]
            if len(candidates) < 2:
                # Soft-CE over a single candidate is degenerate. Skipped rows
                # must NOT advance the accumulation window.
                continue

            texts = [c["text"] for c in candidates]
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                q_emb = encode([row["query"]])           # (1, dim)
                cand_emb = encode(texts)                 # (n, dim)
                sims = (q_emb @ cand_emb.T).squeeze(0)   # (n,) cosine sims in [-1, 1]
                teacher = torch.tensor(
                    [c["teacher_score"] for c in candidates],
                    dtype=torch.float32, device=dev,
                )
                t_prob = F.softmax(teacher / temp, dim=0)               # soft target
                s_logp = F.log_softmax(sims * SIM_SCALE / temp, dim=0)  # student log-probs
                # T^2 keeps grad scale ~constant across T; /batch folds the
                # grad-accumulation window into the loss.
                loss = -(t_prob * s_logp).sum() * (temp * temp) / batch

            scaler.scale(loss).backward()
            total_loss += float(loss) * batch
            n_contrib += 1
            contributed += 1
            if n_contrib == batch:
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
                n_contrib = 0

        if n_contrib > 0:   # flush the final partial accumulation window
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()

        # Dev pass: graded NDCG@10 of the student ranking against teacher gains.
        peft_model.eval()
        ndcg_sum = 0.0
        with torch.no_grad():
            for row in dev_rows:
                candidates = row["candidates"]
                if len(candidates) < 2:
                    continue
                texts = [c["text"] for c in candidates]
                teacher = [c["teacher_score"] for c in candidates]
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                    q_emb = encode([row["query"]])
                    cand_emb = encode(texts)
                    sims = (q_emb @ cand_emb.T).squeeze(0)
                ndcg_sum += _ndcg_at_10(sims.float().tolist(), teacher)
        peft_model.train()
        dev_ndcg = ndcg_sum / max(1, len(dev_rows))
        print(f"epoch {ep + 1}/{epochs} loss {total_loss:.3f} "
              f"({contributed}/{len(train_rows)} contributing) "
              f"dev_ndcg@10 {dev_ndcg:.4f} (n_dev={len(dev_rows)})",
              file=sys.stderr)

        if dev_ndcg > best_dev:
            best_dev = dev_ndcg
            best_state = copy.deepcopy(get_peft_model_state_dict(peft_model))

    if best_state is not None:
        set_peft_model_state_dict(peft_model, best_state)
        print(f"restored best-dev adapter (dev_ndcg@10 {best_dev:.4f})", file=sys.stderr)
    return best_state, best_dev


def cmd_train(args) -> None:
    # pyarrow MUST load before torch on Windows + CUDA — torch's shared libs
    # clash with pyarrow's loader at the first datasets import otherwise.
    import os as _os

    import pyarrow  # noqa: F401
    # Expandable-segments allocator mitigates CUDA address-space fragmentation
    # on long fp16 LoRA runs (seen as CUBLAS_STATUS_EXECUTION_FAILED near the
    # end of a run). Must be set before `import torch`.
    _os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import torch.nn.functional as F
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
    )
    from sentence_transformers import SentenceTransformer
    from transformers import get_cosine_schedule_with_warmup

    train_file = Path(getattr(args, 'train_file', None) or _DEFAULT_DISTILL_TRAIN)
    dev_file = Path(getattr(args, 'dev_file', None) or _DEFAULT_DISTILL_DEV)
    epochs = getattr(args, 'epochs', TRAIN_EPOCHS)
    lr = getattr(args, 'lr', LR)
    temp = getattr(args, 'temp', TEMP)
    objective = getattr(args, 'objective', 'distill')
    infonce_scale = getattr(args, 'infonce_scale', INFONCE_SCALE)
    gain_weight = not getattr(args, 'no_gain_weight', False)
    base_model = getattr(args, 'base_model', None) or BASE_MODEL
    # Batch default is objective-dependent: the contrastive forward encodes the
    # whole batch's passages at once, so it needs a smaller batch than the
    # one-row-at-a-time distillation. An explicit --batch overrides either.
    batch = getattr(args, 'batch', None) or (INFONCE_BATCH if objective == "infonce" else TRAIN_BATCH)

    # Train and dev are SEPARATE, source-lineage-isolated graded-teacher sets.
    # No internal split: a random slice would leak source families and passage
    # revisions into checkpoint selection.
    train_rows = [json.loads(line) for line in train_file.open(encoding="utf-8") if line.strip()]
    dev_rows = [json.loads(line) for line in dev_file.open(encoding="utf-8") if line.strip()]
    print(f"training on {len(train_rows)} rows from {train_file}; "
          f"{len(dev_rows)} dev rows from {dev_file}", file=sys.stderr)

    WORKSPACE.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    print(f"device: {dev}", file=sys.stderr)

    print(f"base model: {base_model}", file=sys.stderr)
    model = SentenceTransformer(base_model)
    # Cap sequence length to the serving length. ModernBERT's native context is
    # very large; leaving it uncapped lets a long chunk balloon activation memory
    # and OOM the GPU.
    model.max_seq_length = MAX_LENGTH
    model.to(dev)
    transformer = model._first_module().auto_model
    tok = model.tokenizer
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        # "all-linear" targets every nn.Linear in the model, including attention
        # projections and FFN layers. Narrow to explicit ModernBERT names
        # (e.g. ["Wqkv", "Wo", "Wi"]) after print(model) if adapter size is too
        # large or training is slow.
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    peft_model = get_peft_model(transformer, lora_cfg)
    model._first_module().auto_model = peft_model
    peft_model.print_trainable_parameters()
    if objective == "infonce":
        # The contrastive forward holds every passage in the batch live for the
        # backward (the InfoNCE denominator couples them, so sub-batching the
        # forward cannot bound it). Gradient checkpointing trades recompute for
        # the activation memory that keeps the batch within a 16 GB T4.
        # enable_input_require_grads must come first: with a frozen base + LoRA,
        # checkpointed segments otherwise see no input requiring grad and the
        # backward breaks.
        peft_model.enable_input_require_grads()
        peft_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    def _encode(texts: list[str]) -> torch.Tensor:
        """CLS-pool + L2-normalize embeddings for `texts`, mirroring serving.

        LoraOnnxEmbedder serves the raw backbone's last_hidden_state CLS token
        (`outputs[0][:, 0, :]`) then L2-normalizes; the ONNX export emits that
        same rank-3 backbone output. So training must pool the SAME way —
        ignoring SentenceTransformer's own pooling module, which never enters the
        export/serve path. CLS is position 0, so no attention-mask pooling math.
        """
        enc = _tokenize_texts(tok, texts)
        enc = {k: v.to(dev) for k, v in enc.items()}
        out = peft_model(**enc)
        cls = out.last_hidden_state[:, 0, :]
        return F.normalize(cls, p=2, dim=1)

    # Fused AdamW on CUDA — identical math, faster optimizer step. The HF
    # SentenceTransformerTrainer previously handled the optimizer/scheduler/fp16;
    # the custom distillation loop owns them now.
    opt = torch.optim.AdamW(
        peft_model.parameters(), lr=lr,
        **({"fused": True} if dev.type == "cuda" else {}),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # Cosine LR schedule with warmup over the optimizer steps. total_steps counts
    # only contributing rows (>=2 candidates) batched by `batch`.
    if objective == "infonce":
        n_units = sum(1 for r in train_rows
                      if any(c["teacher_score"] >= 2 for c in r["candidates"])
                      and len(r["candidates"]) >= 2)
    else:
        n_units = sum(1 for r in train_rows if len(r.get("candidates", [])) >= 2)
    total_steps = max(1, epochs * ((n_units + batch - 1) // batch))
    warmup_steps = max(1, getattr(args, 'warmup_steps', WARMUP_STEPS))
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=min(warmup_steps, total_steps), num_training_steps=total_steps,
    )
    print(f"  cosine schedule: {total_steps} optimizer steps, "
          f"{min(warmup_steps, total_steps)} warmup", file=sys.stderr)

    if objective == "infonce":
        best_state, best_dev = _train_infonce(
            peft_model, _encode, train_rows, dev_rows, opt, scaler, sched,
            dev, amp, epochs, batch, infonce_scale, gain_weight)
    else:
        best_state, best_dev = _train_distill(
            peft_model, _encode, train_rows, dev_rows, opt, scaler, sched,
            dev, amp, epochs, batch, temp)

    print("merging LoRA adapter ...", file=sys.stderr)
    # Keep the ST directory shape: cmd_export (UNCHANGED) opens
    # SentenceTransformer(MERGED_DIR) and reads _st[0].auto_model. Merge the
    # adapter back into the backbone and save through the ST wrapper so the
    # export seam is preserved (the saved pooling module is irrelevant — export
    # only reads auto_model — but the on-disk format must be ST).
    merged = peft_model.merge_and_unload()
    model._first_module().auto_model = merged
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    model.save(str(MERGED_DIR))
    print(f"saved merged model to {MERGED_DIR}", file=sys.stderr)


# ---------------------------------------------------------------------------
# export: optimum-cli ONNX + int8 quantization -> models/gte-modernbert-lora/
# ---------------------------------------------------------------------------

def cmd_export(args) -> None:
    # pyarrow before torch — same constraint as cmd_train; optimum-cli imports
    # torch internally and can segfault (STATUS_ACCESS_VIOLATION) on Windows
    # when pyarrow loads after. Importing inline (not via `optimum-cli` binary)
    # with pyarrow already loaded sidesteps the ordering bug.
    import os as _os

    import pyarrow  # noqa: F401

    if not MERGED_DIR.exists():
        sys.exit(f"missing {MERGED_DIR}; run train first")
    if ONNX_DIR_OUT.exists():
        shutil.rmtree(ONNX_DIR_OUT)
    ONNX_DIR_OUT.mkdir(parents=True)

    # Export the merged model's ModernBERT BACKBONE directly via the
    # transformers library. The "--library-name sentence_transformers" path is
    # broken on current optimum: standardize_model_attributes runs
    # `model.config = ...` but SentenceTransformer.config is a read-only
    # property -> AttributeError. feature-extraction on the raw transformer
    # emits last_hidden_state (batch, seq, hidden) — the token-level output[0]
    # LoraOnnxEmbedder CLS-slices + L2-norms at serving — so the backbone export
    # is equivalent for this serving path and sidesteps the wrapper bug. The rank-3
    # sanity check below still guards a mean-pooled regression.
    from sentence_transformers import SentenceTransformer
    _st = SentenceTransformer(str(MERGED_DIR))
    _backbone_dir = MERGED_DIR.parent / "gte_modernbert_backbone"
    if _backbone_dir.exists():
        shutil.rmtree(_backbone_dir)
    _st[0].auto_model.save_pretrained(_backbone_dir)
    _st.tokenizer.save_pretrained(_backbone_dir)
    cli_argv = [
        "optimum-cli", "export", "onnx",
        "--model", str(_backbone_dir),
        "--task", "feature-extraction",
        "--library-name", "transformers",
        str(ONNX_DIR_OUT),
    ]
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

    fp32_path = ONNX_DIR_OUT / "model.onnx"
    int8_path = ONNX_DIR_OUT / "model_int8.onnx"
    # Fail loud here if the exported graph is not the token-level
    # (batch, seq, hidden) output LoraOnnxEmbedder's CLS-slice expects. Guards a
    # future reuse on a mean-pooled model, which would otherwise IndexError only
    # at first embed instead of at export time.
    import onnxruntime as _ort
    _out0 = _ort.InferenceSession(
        str(fp32_path), providers=["CPUExecutionProvider"]
    ).get_outputs()[0]
    if len(_out0.shape) != 3:
        sys.exit(
            f"export sanity check failed: model.onnx output[0] rank "
            f"{len(_out0.shape)} != 3 — expected token-level (batch, seq, hidden) "
            f"for CLS pooling; the exported graph may be pre-pooled"
        )
    print("quantising to int8 ...", file=sys.stderr)
    # Put the repo root on sys.path so `scripts` resolves as a namespace package
    # on a direct `python scripts/lora_retrain.py` run, where sys.path[0] is the
    # scripts/ dir (not the repo root) and the bare `from scripts...` would fail.
    sys.path.insert(0, str(REPO_ROOT))
    from scripts._ft_onnx import quantize_to_int8
    quantize_to_int8(fp32_path, int8_path)
    print(f"exported ONNX bundle to {ONNX_DIR_OUT}", file=sys.stderr)
    print("  bundle id: daecore/gte-modernbert-lora", file=sys.stderr)
    lora_dir = ONNX_DIR_OUT.resolve().as_posix()
    print("  add to the active daecore.toml:", file=sys.stderr)
    print("    [embedder]", file=sys.stderr)
    print(f'    lora_dir = "{lora_dir}"', file=sys.stderr)
    print("  then run: daecore refresh", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)

    sp.add_parser("prepare", help="Build pairs.jsonl from ft_pool_pairs.jsonl").set_defaults(
        func=cmd_prepare
    )
    sp.add_parser("mine_neg", help="Mine hard negatives into train.jsonl").set_defaults(
        func=cmd_mine_neg
    )

    p_train = sp.add_parser("train", help="Train LoRA adapter (distillation)")
    p_train.set_defaults(func=cmd_train)
    p_train.add_argument(
        "--train-file", dest="train_file", default=None,
        help=f"path to distill train JSONL (default: {_DEFAULT_DISTILL_TRAIN})",
    )
    p_train.add_argument(
        "--dev-file", dest="dev_file", default=None,
        help=f"path to distill dev JSONL (default: {_DEFAULT_DISTILL_DEV})",
    )
    p_train.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    p_train.add_argument("--lr", type=float, default=LR)
    p_train.add_argument("--batch", type=int, default=None,
                         help="train batch size; defaults per --objective (infonce smaller)")
    p_train.add_argument("--temp", type=float, default=TEMP,
                         help="distillation temperature for the soft-CE loss")
    p_train.add_argument("--warmup-steps", dest="warmup_steps", type=int, default=WARMUP_STEPS)
    p_train.add_argument("--objective", choices=["distill", "infonce"], default="distill",
                         help="distill = listwise soft-CE (default); infonce = multi-positive "
                              "retriever contrastive with in-batch negatives")
    p_train.add_argument("--infonce-scale", dest="infonce_scale", type=float, default=INFONCE_SCALE,
                         help="infonce logit scale (== 1/temperature for L2-normalized embeddings)")
    p_train.add_argument("--no-gain-weight", dest="no_gain_weight", action="store_true",
                         help="infonce: weight positives equally instead of by graded gain")
    p_train.add_argument("--base-model", dest="base_model", default=None,
                         help=f"base encoder to fine-tune (default: {BASE_MODEL})")

    sp.add_parser("export", help="Export merged model to ONNX + int8").set_defaults(
        func=cmd_export
    )

    p_all = sp.add_parser("all", help="Run prepare → mine_neg → train → export")
    p_all.set_defaults(func=lambda a: [
        cmd_prepare(a), cmd_mine_neg(a), cmd_train(a), cmd_export(a),
    ])
    p_all.add_argument("--train-file", dest="train_file", default=None)
    p_all.add_argument("--dev-file", dest="dev_file", default=None)
    p_all.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    p_all.add_argument("--lr", type=float, default=LR)
    p_all.add_argument("--batch", type=int, default=TRAIN_BATCH)
    p_all.add_argument("--temp", type=float, default=TEMP)
    p_all.add_argument("--warmup-steps", dest="warmup_steps", type=int, default=WARMUP_STEPS)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
