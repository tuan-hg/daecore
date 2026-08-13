"""LoRA fine-tuning of gte-reranker-modernbert-base for Daecore retrieval.

Objective: listwise soft-label distillation from a graded LLM teacher. Each
train row carries a judged candidate list, each with a teacher_score in 0..3 (3=direct
answer, 2=partial, 1=topical distractor, 0=unrelated). The student cross-encoder
scores all candidates jointly and is trained to match the teacher's soft
distribution over them (temperature-scaled soft cross-entropy), not merely to
rank one designated positive first. Soft-label distillation over graded
candidates avoids the failure mode of base-anchored negative mining, where the
student only ever sees pairs the base model already separates.

Pipeline:

  train   load distill train/dev JSONL, apply LoRA to
          AutoModelForSequenceClassification (num_labels=1), listwise soft-CE
          distillation against teacher_score, merge_and_unload, save
  export  optimum-cli ONNX export (--task text-classification);
          bundle at models/gte-reranker-modernbert-lora/ is ready for
          LoraOnnxReranker (model.onnx + tokenizer files)

Usage:
    <python> scripts/lora_reranker_finetune.py train [--train-file P] [--dev-file P]
                                                      [--epochs N] [--lr F] [--batch N] [--temp F]
                                                      [--loss flat|gain|lambda]
    <python> scripts/lora_reranker_finetune.py export
    <python> scripts/lora_reranker_finetune.py all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from daecore.inference.sequence_budget import (  # noqa: E402
    MODERNBERT_CONTENT_TOKENIZER_SHA256,
    MODERNBERT_PAIR_TEMPLATE_SHA256,
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    PRODUCTION_RERANK_SEQUENCE_PROFILE,
    rerank_contract_identity,
    tokenize_hf_rerank_pairs,
    verify_hf_tokenizer_contract,
)

# Graded-teacher distillation sets: train/dev built by
# eval/scripts/retrieval/build_distill_trainset.py. Train and dev are SEPARATE
# files (the builder holds out source-lineage-isolated dev components) — the
# trainer never splits internally, so dev-checkpoint selection is honest.
_TRAINING_SET_DIR = (
    REPO_ROOT / "eval" / "private" / "training_sets" / "retrieval_v8"
)
_DEFAULT_TRAIN_FILE = _TRAINING_SET_DIR / "train.jsonl"
_DEFAULT_DEV_FILE = _TRAINING_SET_DIR / "dev.jsonl"

WORKSPACE = (
    REPO_ROOT / "eval" / "private" / "training_sets"
    / "lora_reranker_workspace_gte"
)
MERGED_DIR = WORKSPACE / "gte_reranker_merged"
ONNX_DIR_OUT = REPO_ROOT / "models" / "gte-reranker-modernbert-lora"

BASE_MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"
BASE_REVISION = "f7481e6055501a30fb19d090657df9ec1f79ab2c"
LORA_TARGET_MODULES = "all-linear"
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
TRAIN_EPOCHS = 2
TRAIN_BATCH = 8   # (query, candidate) pairs are long; keep memory pressure low
LR = 1e-5
MAX_LENGTH = PRODUCTION_RERANK_PAIR_TOTAL_TOKENS
TRAINING_SEQUENCE_IDENTITY = rerank_contract_identity(
    profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
    reranker_model=BASE_MODEL,
    reranker_revision=BASE_REVISION,
    content_tokenizer_sha256=MODERNBERT_CONTENT_TOKENIZER_SHA256,
    pair_template_sha256=MODERNBERT_PAIR_TEMPLATE_SHA256,
)
# Distillation temperature. Softens both the teacher's score distribution and
# the student's logits so the loss carries the teacher's full graded shape (a 3
# vs a 2 vs a 1), not just an argmax. T^2 in the loss keeps the gradient
# magnitude ~constant across T (Hinton et al. KD convention).
TEMP = 2.0
SEED = 12


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------

def _tokenize_pairs(tokenizer, query: str, passages: list[str]):
    """Tokenize one listwise row with the registered input geometry."""
    return tokenize_hf_rerank_pairs(
        tokenizer,
        query,
        passages,
        profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _training_recipe(
    *,
    train_file: Path,
    dev_file: Path,
    epochs: int,
    learning_rate: float,
    batch: int,
    temperature: float,
    loss: str,
    seed: int,
) -> dict[str, object]:
    return {
        "schema": "daecore.reranker-training-recipe.v2",
        "model": {"id": BASE_MODEL, "revision": BASE_REVISION},
        "data": {
            "train": {"path": str(train_file), "sha256": _file_sha256(train_file)},
            "dev": {"path": str(dev_file), "sha256": _file_sha256(dev_file)},
        },
        "sequence_profile": TRAINING_SEQUENCE_IDENTITY,
        "training": {
            "epochs": epochs,
            "gradient_accumulation_rows": batch,
            "learning_rate": learning_rate,
            "loss": loss,
            "seed": seed,
            "temperature": temperature,
        },
    }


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


def _lambda_loss(logits, teacher):
    """LambdaRank loss: pairwise logistic loss weighted by the |ΔNDCG| of swapping
    each pair at the student's CURRENT ranking — optimizes NDCG directly rather than
    matching a soft distribution. `logits` = student scores (n,), `teacher` = graded
    relevance (n,). Returns the summed per-row loss (caller divides by the grad-accum
    batch). The ΔNDCG weight is detached (a constant multiplier; the gradient flows
    only through the pairwise score margin)."""
    import torch
    import torch.nn.functional as F

    n = logits.shape[0]
    g = 2.0 ** teacher - 1.0                                     # gains
    order = torch.argsort(logits, descending=True)
    ranks = torch.empty(n, device=logits.device, dtype=torch.float32)
    ranks[order] = torch.arange(1, n + 1, device=logits.device, dtype=torch.float32)
    disc = 1.0 / torch.log2(1.0 + ranks)                        # discount at the student rank
    ideal_g, _ = torch.sort(g, descending=True)
    ideal_disc = 1.0 / torch.log2(2.0 + torch.arange(n, device=logits.device, dtype=torch.float32))
    maxdcg = (ideal_g * ideal_disc).sum().clamp_min(1e-8)
    g_diff = g.unsqueeze(1) - g.unsqueeze(0)                     # (n,n) g_i - g_j
    delta_ndcg = (g_diff.abs() * (disc.unsqueeze(1) - disc.unsqueeze(0)).abs() / maxdcg).detach()
    s_diff = logits.unsqueeze(1) - logits.unsqueeze(0)          # (n,n) s_i - s_j
    pos = (g_diff > 0).float()                                  # 1 where i is more relevant than j
    # For each such pair, want s_i > s_j: log(1+exp(-(s_i-s_j))) = softplus(-s_diff).
    return (pos * delta_ndcg * F.softplus(-s_diff)).sum()


def cmd_train(args) -> None:
    # pyarrow before torch — same load-order guard as lora_retrain.py.
    import copy
    import os as _os

    import pyarrow  # noqa: F401
    _os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import torch.nn.functional as F
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    train_file = Path(getattr(args, 'train_file', None) or _DEFAULT_TRAIN_FILE)
    dev_file = Path(getattr(args, 'dev_file', None) or _DEFAULT_DEV_FILE)
    epochs = getattr(args, 'epochs', TRAIN_EPOCHS)
    lr = getattr(args, 'lr', LR)
    batch = getattr(args, 'batch', TRAIN_BATCH)
    temp = getattr(args, 'temp', TEMP)
    loss_mode = getattr(args, 'loss', 'flat')   # 'flat' = unweighted soft-CE (gate winner); 'gain'/'lambda' = alternatives
    seed = getattr(args, 'seed', SEED)
    print(f"loss mode: {loss_mode}", file=sys.stderr)

    # Train and dev are SEPARATE, source-lineage-isolated files. No internal
    # split: a random slice of the same source families and passage revisions
    # would leak model supervision into checkpoint selection.
    train_rows = [json.loads(line) for line in train_file.open(encoding="utf-8") if line.strip()]
    dev_rows = [json.loads(line) for line in dev_file.open(encoding="utf-8") if line.strip()]
    print(f"training on {len(train_rows)} rows from {train_file}; "
          f"{len(dev_rows)} dev rows from {dev_file}", file=sys.stderr)

    WORKSPACE.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"device: {dev}", file=sys.stderr)

    tok = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
    )
    verify_hf_tokenizer_contract(
        tok,
        content_tokenizer_sha256=MODERNBERT_CONTENT_TOKENIZER_SHA256,
        pair_template_sha256=MODERNBERT_PAIR_TEMPLATE_SHA256,
    )
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        num_labels=1,
    ).to(dev)

    # ModernBERT LoRA: "all-linear" finds every nn.Linear automatically.
    # Narrow to explicit layer names (Wqkv/Wo/Wi) after print(base_model) if
    # adapter size or training time is a concern.
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        task_type=TaskType.SEQ_CLS,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # Fused AdamW on CUDA — identical math, faster optimizer step.
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr,
        **({"fused": True} if dev.type == "cuda" else {}),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # Cosine LR schedule with a short warmup over the optimizer steps. A LoRA
    # adapter trains better with warmup-then-decay than a constant LR. total_steps
    # counts only contributing rows (>=2 candidates) batched by `batch`;
    # <2-candidate rows are skipped in the loop and never trigger an optimizer step.
    from transformers import get_cosine_schedule_with_warmup
    n_contrib_total = sum(1 for r in train_rows if len(r.get("candidates", [])) >= 2)
    total_steps = max(1, epochs * ((n_contrib_total + batch - 1) // batch))
    warmup_steps = max(1, int(0.06 * total_steps))
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )
    print(f"  cosine schedule: {total_steps} optimizer steps, {warmup_steps} warmup", file=sys.stderr)

    # Listwise soft-label distillation: for each row, score all (query,
    # candidate) pairs jointly and match the student's softmax over candidates
    # to the teacher's softmax over teacher_score (both temperature-softened).
    # This teaches the full graded shape (3 vs 2 vs 1) rather than only "rank
    # the designated positive first" — an objective that overfits a
    # base-anchored positive/negative split.
    #
    # Processed one row at a time to handle variable candidate counts without
    # padding/masking complexity. Gradient accumulation across `batch` rows
    # simulates a larger effective batch.
    # Track the best-dev adapter in memory: the merged/exported model must come
    # from the epoch with the highest dev NDCG@10, not whichever epoch ran last.
    best_dev = -1.0
    best_state = None

    model.train()
    for ep in range(epochs):
        total_loss = 0.0
        opt.zero_grad()
        n_contrib = 0     # contributing (non-skipped) rows in this accum window
        contributed = 0   # epoch total, for the log line
        for row in train_rows:
            candidates = row["candidates"]
            if len(candidates) < 2:
                # Soft-CE over a single candidate is degenerate (softmax of one
                # element is 1.0, zero gradient). Skipped rows must NOT advance
                # the accumulation window — counting them would under-scale the
                # step's effective batch (a smaller LR on tail windows).
                continue

            texts = [c["text"] for c in candidates]
            # Tokenise all (query, candidate) pairs for this row together.
            encodings = _tokenize_pairs(tok, row["query"], texts)
            encodings = {k: v.to(dev) for k, v in encodings.items()}

            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                outputs = model(**encodings)
                # outputs.logits shape: (len(candidates), 1); squeeze to (len(candidates),)
                logits = outputs.logits.squeeze(-1)
                teacher = torch.tensor(
                    [c["teacher_score"] for c in candidates],
                    dtype=torch.float32, device=dev,
                )
                if loss_mode == "lambda":
                    # LambdaRank: pairwise logistic loss weighted by the |ΔNDCG| of
                    # swapping each pair at the student's current ranking — optimizes
                    # NDCG directly. Unlike gain-weighting (which scales per-candidate
                    # soft-CE magnitude), it targets PAIR ORDER, concentrating capacity
                    # on the swaps that most move the ranking metric. Raw logits (no
                    # temperature); /batch folds the grad-accum window.
                    loss = _lambda_loss(logits.float(), teacher) / batch
                else:
                    # Listwise soft cross-entropy (distillation): soft teacher target
                    # over candidates vs student log-probs, both at temperature T.
                    t_prob = F.softmax(teacher / temp, dim=0)        # soft target
                    s_logp = F.log_softmax(logits / temp, dim=0)     # student log-probs
                    # T^2 keeps the gradient scale ~constant across T; /batch folds
                    # the grad-accumulation window into the loss.
                    if loss_mode == "flat":
                        # Unweighted listwise soft-CE: every candidate term weighs equally.
                        loss = -(t_prob * s_logp).sum() * (temp * temp) / batch
                    else:  # gain
                        # Gain-weighted: scale each term by graded GAIN (2**score-1).
                        # NOTE: lost the served gate to flat — retained for ablation only.
                        gains = 2.0 ** teacher - 1.0
                        loss = -(gains * t_prob * s_logp).sum() * (temp * temp) / batch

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

        # Dev pass: graded NDCG@10 of the student ranking against teacher_score
        # gains (NOT hit@1-on-positive — that metric saturates when the dev is
        # sliced from the train pool). For each dev row, score every candidate,
        # rank by score, score the ranking.
        model.eval()
        ndcg_sum = 0.0
        with torch.no_grad():
            for row in dev_rows:
                candidates = row["candidates"]
                if len(candidates) < 2:
                    continue
                texts = [c["text"] for c in candidates]
                teacher = [c["teacher_score"] for c in candidates]
                encodings = _tokenize_pairs(tok, row["query"], texts)
                encodings = {k: v.to(dev) for k, v in encodings.items()}
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                    logits = model(**encodings).logits.squeeze(-1)
                ndcg_sum += _ndcg_at_10(logits.float().tolist(), teacher)
        model.train()
        n_dev_eval = max(1, len(dev_rows))
        dev_ndcg = ndcg_sum / n_dev_eval
        print(f"epoch {ep + 1}/{epochs} loss {total_loss:.3f} "
              f"({contributed}/{len(train_rows)} contributing) "
              f"dev_ndcg@10 {dev_ndcg:.4f} (n_dev={len(dev_rows)})",
              file=sys.stderr)

        if dev_ndcg > best_dev:
            best_dev = dev_ndcg
            best_state = copy.deepcopy(get_peft_model_state_dict(model))

    # Restore the best-dev adapter before merging so a later overfit epoch never
    # ships. best_state is None only when there were no dev rows at all.
    if best_state is not None:
        set_peft_model_state_dict(model, best_state)
        print(f"restored best-dev adapter (dev_ndcg@10 {best_dev:.4f})", file=sys.stderr)

    print("merging LoRA adapter ...", file=sys.stderr)
    merged = model.merge_and_unload()
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    MERGED_DIR.mkdir(parents=True)
    merged.save_pretrained(str(MERGED_DIR))
    tok.save_pretrained(str(MERGED_DIR))
    (MERGED_DIR / "daecore-training-recipe.json").write_text(
        json.dumps(
            _training_recipe(
                train_file=train_file,
                dev_file=dev_file,
                epochs=epochs,
                learning_rate=lr,
                batch=batch,
                temperature=temp,
                loss=loss_mode,
                seed=seed,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"saved merged model to {MERGED_DIR}", file=sys.stderr)


# ---------------------------------------------------------------------------
# export: optimum-cli ONNX (text-classification)
# ---------------------------------------------------------------------------

def cmd_export(args) -> None:
    import os as _os

    import pyarrow  # noqa: F401

    if not MERGED_DIR.exists():
        sys.exit(f"missing {MERGED_DIR}; run train first")
    if ONNX_DIR_OUT.exists():
        shutil.rmtree(ONNX_DIR_OUT)
    ONNX_DIR_OUT.mkdir(parents=True)

    # "--task text-classification" exports the SEQ_CLS head; optimum produces
    # logits of shape (batch, 1) which LoraOnnxReranker squeezes with [-1].
    cli_argv = [
        "optimum-cli", "export", "onnx",
        "--model", str(MERGED_DIR),
        "--task", "text-classification",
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

    print(f"exported bundle to {ONNX_DIR_OUT}", file=sys.stderr)
    print("  bundle id: daecore/gte-reranker-modernbert-lora", file=sys.stderr)
    lora_dir = ONNX_DIR_OUT.resolve().as_posix()
    print("  add to the active daecore.toml:", file=sys.stderr)
    print("    [reranker]", file=sys.stderr)
    print(f'    lora_dir = "{lora_dir}"', file=sys.stderr)
    print("  then run: daecore refresh", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_train = sp.add_parser("train", help="Train the reranker LoRA adapter")
    p_train.set_defaults(func=cmd_train)
    p_train.add_argument(
        "--train-file", dest="train_file", default=None,
        help=f"path to distill train JSONL (default: {_DEFAULT_TRAIN_FILE})",
    )
    p_train.add_argument(
        "--dev-file", dest="dev_file", default=None,
        help=f"path to distill dev JSONL (default: {_DEFAULT_DEV_FILE})",
    )
    p_train.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    p_train.add_argument("--lr", type=float, default=LR)
    p_train.add_argument("--batch", type=int, default=TRAIN_BATCH,
                         help="gradient-accumulation step count (not tokeniser batch)")
    p_train.add_argument("--temp", type=float, default=TEMP,
                         help="distillation temperature for the soft-CE loss")
    p_train.add_argument("--seed", type=int, default=SEED)
    p_train.add_argument("--loss", choices=("gain", "flat", "lambda"), default="flat",
                         help="flat=unweighted soft-CE (default, gate winner); gain=relevance-weighted "
                              "(lost the gate); lambda=LambdaRank pairwise NDCG-direct")

    sp.add_parser("export", help="Export merged model to ONNX").set_defaults(
        func=cmd_export
    )

    p_all = sp.add_parser("all", help="Run train → export")
    p_all.set_defaults(func=lambda a: [cmd_train(a), cmd_export(a)])
    p_all.add_argument("--train-file", dest="train_file", default=None)
    p_all.add_argument("--dev-file", dest="dev_file", default=None)
    p_all.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    p_all.add_argument("--lr", type=float, default=LR)
    p_all.add_argument("--batch", type=int, default=TRAIN_BATCH)
    p_all.add_argument("--temp", type=float, default=TEMP)
    p_all.add_argument("--seed", type=int, default=SEED)
    p_all.add_argument("--loss", choices=("gain", "flat", "lambda"), default="flat")

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
