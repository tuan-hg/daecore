"""LoRA fine-tune the modular Ettin 150M reranker for Daecore.

This trainer matches ``lora_reranker_finetune.py`` on the same governed v8
train/dev bytes, listwise soft-label objective, sequence budget, adapter shape,
epochs, effective row batch, learning rate, temperature, scheduler, and seed.
The pinned Ettin tokenizer requires a newer dependency stack than Daecore's
general training extra, so this candidate must run in its own exact environment.
Its result is therefore not evidence for a dependency-controlled,
architecture-only comparison.

Ettin is a modular Sentence Transformers CrossEncoder, not an
AutoModelForSequenceClassification checkpoint. Its transformer backbone is
wrapped with PEFT while the modular scoring head remains trainable.

Usage:
    <python> scripts/ettin_reranker_finetune.py plan
    <python> scripts/ettin_reranker_finetune.py train [--train-file P]
        [--dev-file P] [--epochs N] [--lr F] [--batch N] [--temp F]
        [--loss flat|gain|lambda] [--seed N]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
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
from scripts.lora_reranker_finetune import (  # noqa: E402
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    LR,
    TEMP,
    TRAIN_BATCH,
    TRAIN_EPOCHS,
    _lambda_loss,
    _ndcg_at_10,
)

_TRAINING_SET_DIR = (
    REPO_ROOT / "eval" / "private" / "training_sets" / "retrieval_v8"
)
_DEFAULT_TRAIN_FILE = _TRAINING_SET_DIR / "train.jsonl"
_DEFAULT_DEV_FILE = _TRAINING_SET_DIR / "dev.jsonl"

WORKSPACE = (
    REPO_ROOT
    / "eval"
    / "private"
    / "training_sets"
    / "lora_reranker_workspace_ettin"
)
MERGED_DIR = WORKSPACE / "ettin_reranker_merged"

BASE_MODEL = "cross-encoder/ettin-reranker-150m-v1"
BASE_REVISION = "025501c4e0f9bbeb4c5b198318e0089ff061cc14"
RUNTIME_PACKAGES = {
    "huggingface-hub": "1.26.0",
    "peft": "0.19.1",
    "sentence-transformers": "5.5.1",
    "transformers": "5.2.0",
}
RUNTIME_MODE = "isolated-candidate-environment"
MAX_LENGTH = PRODUCTION_RERANK_PAIR_TOTAL_TOKENS
TRAINING_SEQUENCE_IDENTITY = rerank_contract_identity(
    profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
    reranker_model=BASE_MODEL,
    reranker_revision=BASE_REVISION,
    content_tokenizer_sha256=MODERNBERT_CONTENT_TOKENIZER_SHA256,
    pair_template_sha256=MODERNBERT_PAIR_TEMPLATE_SHA256,
)
SEED = 12


def _preprocess_pairs(model, query: str, passages: list[str]):
    """Preprocess one listwise row with the registered input envelopes."""

    return tokenize_hf_rerank_pairs(
        model[0].tokenizer,
        query,
        passages,
        profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
    )


def _move_features(features, device):
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in features.items()
    }


def _model_scores(model, features):
    output = model(features)
    scores = output.get("scores")
    if scores is None:
        raise RuntimeError("Ettin CrossEncoder did not return scores")
    return scores.reshape(-1)


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise SystemExit(f"missing governed training asset: {path}")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise SystemExit(f"governed training asset is empty: {path}")
    return rows


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _runtime_mismatches() -> dict[str, tuple[str, str | None]]:
    """Return packages that do not match the candidate's exact runtime."""

    mismatches: dict[str, tuple[str, str | None]] = {}
    for package, expected in RUNTIME_PACKAGES.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        if actual != expected:
            mismatches[package] = (expected, actual)
    return mismatches


def _require_isolated_runtime() -> None:
    mismatches = _runtime_mismatches()
    if not mismatches:
        return
    detail = ", ".join(
        f"{package}={actual or 'missing'} (required {expected})"
        for package, (expected, actual) in sorted(mismatches.items())
    )
    raise SystemExit(
        "Ettin training requires its isolated, exactly pinned candidate "
        f"environment; runtime mismatch: {detail}"
    )


def _recipe(args) -> dict[str, object]:
    train_file = Path(
        getattr(args, "train_file", None) or _DEFAULT_TRAIN_FILE
    )
    dev_file = Path(
        getattr(args, "dev_file", None) or _DEFAULT_DEV_FILE
    )
    return {
        "schema": "daecore.reranker-training-recipe.v2",
        "comparison": "matched-v8-training-semantics",
        "model": {
            "id": BASE_MODEL,
            "revision": BASE_REVISION,
            "architecture": "sentence-transformers-modular-cross-encoder",
        },
        "data": {
            "train": {
                "path": str(train_file),
                "sha256": _file_sha256(train_file),
            },
            "dev": {
                "path": str(dev_file),
                "sha256": _file_sha256(dev_file),
            },
        },
        "training": {
            "adapter": {
                "target_modules": LORA_TARGET_MODULES,
                "rank": LORA_R,
                "alpha": LORA_ALPHA,
                "dropout": LORA_DROPOUT,
            },
            "epochs": getattr(args, "epochs", TRAIN_EPOCHS),
            "gradient_accumulation_rows": getattr(
                args, "batch", TRAIN_BATCH
            ),
            "learning_rate": getattr(args, "lr", LR),
            "loss": getattr(args, "loss", "flat"),
            "max_length": MAX_LENGTH,
            "sequence_profile": TRAINING_SEQUENCE_IDENTITY,
            "seed": getattr(args, "seed", SEED),
            "temperature": getattr(args, "temp", TEMP),
        },
        "runtime_packages": dict(RUNTIME_PACKAGES),
        "runtime_mode": RUNTIME_MODE,
    }


def cmd_plan(args) -> None:
    print(json.dumps(_recipe(args), indent=2, sort_keys=True))


def cmd_train(args) -> None:
    _require_isolated_runtime()

    # pyarrow before torch avoids the Windows DLL load-order crash seen by the
    # existing GTE trainer. This is harmless on Kaggle/Linux.
    import os

    import pyarrow  # noqa: F401

    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True",
    )
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from sentence_transformers import CrossEncoder
    from transformers import get_cosine_schedule_with_warmup

    train_file = Path(args.train_file or _DEFAULT_TRAIN_FILE)
    dev_file = Path(args.dev_file or _DEFAULT_DEV_FILE)
    train_rows = _load_jsonl(train_file)
    dev_rows = _load_jsonl(dev_file)
    print(
        f"training on {len(train_rows)} rows from {train_file}; "
        f"{len(dev_rows)} dev rows from {dev_file}",
        file=sys.stderr,
    )

    seed = int(args.seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    amp = device.type == "cuda"
    print(f"device: {device}; loss mode: {args.loss}", file=sys.stderr)

    model = CrossEncoder(
        BASE_MODEL,
        revision=BASE_REVISION,
        max_length=MAX_LENGTH,
        model_kwargs={"dtype": torch.float32},
    )
    verify_hf_tokenizer_contract(
        model[0].tokenizer,
        content_tokenizer_sha256=MODERNBERT_CONTENT_TOKENIZER_SHA256,
        pair_template_sha256=MODERNBERT_PAIR_TEMPLATE_SHA256,
    )
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    model[0].model = get_peft_model(
        model[0].model,
        lora_config,
    )
    model[0].model.print_trainable_parameters()
    model.to(device)

    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        **({"fused": True} if device.type == "cuda" else {}),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    contributing_rows = sum(
        len(row.get("candidates", [])) >= 2
        for row in train_rows
    )
    total_steps = max(
        1,
        args.epochs
        * ((contributing_rows + args.batch - 1) // args.batch),
    )
    warmup_steps = max(1, int(0.06 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(
        f"cosine schedule: {total_steps} optimizer steps, "
        f"{warmup_steps} warmup",
        file=sys.stderr,
    )

    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    best_dev = -1.0
    best_state: dict[str, object] | None = None

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        in_window = 0
        contributed = 0
        optimizer.zero_grad()
        for row in train_rows:
            candidates = row["candidates"]
            if len(candidates) < 2:
                continue
            passages = [candidate["text"] for candidate in candidates]
            features = _move_features(
                _preprocess_pairs(model, row["query"], passages),
                device,
            )
            teacher = torch.tensor(
                [
                    candidate["teacher_score"]
                    for candidate in candidates
                ],
                dtype=torch.float32,
                device=device,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp,
            ):
                logits = _model_scores(model, features)
                if args.loss == "lambda":
                    loss = (
                        _lambda_loss(logits.float(), teacher)
                        / args.batch
                    )
                else:
                    teacher_probability = F.softmax(
                        teacher / args.temp,
                        dim=0,
                    )
                    student_log_probability = F.log_softmax(
                        logits / args.temp,
                        dim=0,
                    )
                    weights = (
                        torch.ones_like(teacher)
                        if args.loss == "flat"
                        else 2.0**teacher - 1.0
                    )
                    loss = -(
                        weights
                        * teacher_probability
                        * student_log_probability
                    ).sum()
                    loss = (
                        loss
                        * (args.temp * args.temp)
                        / args.batch
                    )

            scaler.scale(loss).backward()
            total_loss += float(loss) * args.batch
            in_window += 1
            contributed += 1
            if in_window == args.batch:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                in_window = 0

        if in_window:
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        model.eval()
        ndcg_sum = 0.0
        with torch.no_grad():
            for row in dev_rows:
                candidates = row["candidates"]
                if len(candidates) < 2:
                    continue
                features = _move_features(
                    _preprocess_pairs(
                        model,
                        row["query"],
                        [
                            candidate["text"]
                            for candidate in candidates
                        ],
                    ),
                    device,
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp,
                ):
                    logits = _model_scores(model, features)
                ndcg_sum += _ndcg_at_10(
                    logits.float().tolist(),
                    [
                        candidate["teacher_score"]
                        for candidate in candidates
                    ],
                )
        model.train()
        dev_ndcg = ndcg_sum / max(1, len(dev_rows))
        print(
            f"epoch {epoch + 1}/{args.epochs} loss "
            f"{total_loss:.3f} "
            f"({contributed}/{len(train_rows)} contributing) "
            f"dev_ndcg@10 {dev_ndcg:.4f} "
            f"(n_dev={len(dev_rows)})",
            file=sys.stderr,
        )
        if dev_ndcg > best_dev:
            best_dev = dev_ndcg
            state = model.state_dict()
            best_state = {
                name: copy.deepcopy(value.detach().cpu())
                for name, value in state.items()
                if name in trainable_names
            }

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
        print(
            f"restored best-dev trainable state "
            f"(dev_ndcg@10 {best_dev:.4f})",
            file=sys.stderr,
        )

    print("merging Ettin LoRA adapter ...", file=sys.stderr)
    model[0].model = model[0].model.merge_and_unload()
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    MERGED_DIR.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MERGED_DIR)
    (MERGED_DIR / "daecore-training-recipe.json").write_text(
        json.dumps(_recipe(args), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"saved merged model to {MERGED_DIR}", file=sys.stderr)


def _add_recipe_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--dev-file", default=None)
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch", type=int, default=TRAIN_BATCH)
    parser.add_argument("--temp", type=float, default=TEMP)
    parser.add_argument(
        "--loss",
        choices=("gain", "flat", "lambda"),
        default="flat",
    )
    parser.add_argument("--seed", type=int, default=SEED)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    plan = subcommands.add_parser(
        "plan",
        help="Print the pinned run recipe without loading ML libraries",
    )
    _add_recipe_args(plan)
    plan.set_defaults(func=cmd_plan)
    train = subcommands.add_parser(
        "train",
        help="Train and save the merged Ettin CrossEncoder",
    )
    _add_recipe_args(train)
    train.set_defaults(func=cmd_train)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
