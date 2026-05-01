"""LoRA fine-tune pipeline for `daecore train`.

Adapter-based fine-tune of a bge-base-style sentence encoder against a
user-supplied `golden_set.jsonl`. Heavy deps (`torch`, `transformers`,
`peft`, `sentence-transformers`, `optimum`) are imported inside `train_embedder`
so `import daecore.training` works without `[training]` extras.

Pipeline (one function call covers all stages):

  resolve   read golden, look up positive chunks in the existing daecore index
            (you must run `daecore refresh` first so the index exists).
  mine_neg  for each (query, positive), pick K hard negatives via dense
            similarity against the current index. The reranker filters
            false negatives (candidates whose reranker score is too close
            to the positive's score get dropped).
  train     SentenceTransformerTrainer with peft LoraConfig on the base
            model. CachedMultipleNegativesRankingLoss for in-batch + mined
            hard negatives.
  export    merge_and_unload() the LoRA adapter into a single set of
            weights, then `optimum-cli export onnx` to produce a
            fastembed-compatible ONNX bundle.

Output: a directory with `model.onnx`, `config.json`, `tokenizer.json`,
`tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt` — exactly
what `LoraOnnxEmbedder` consumes when pointed at it via `DAECORE_LORA_ONNX_DIR`.

Golden-set format (JSONL, one entry per line). Either `question` or
`query` is accepted as the natural-language input — phase7e legacy
files used `question`; new docs/templates use `query`:

    {
      "id": "g001",
      "question": "natural language question",   // or "query": "..."
      "expected": [{
        "source_file": "docs/path/to/file.md",
        "heading_path": "## H2 heading",
        "matches_substring": "verbatim text from chunk content"
      }],
    }

The `expected[0].matches_substring` is used to find the positive chunk
in the index. If multiple expected entries are listed, the FIRST one is
used as the positive (extra entries are ignored — for v1.0 we keep the
contrastive pair shape simple).
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    """Inputs to `train_embedder`. All are user-controllable."""
    golden_path: Path
    output_dir: Path
    base_model: str = "BAAI/bge-base-en-v1.5"
    index_db: Path | None = None       # defaults to config.index_path
    epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    hard_negatives: int = 7
    use_cuda: bool = True

    @property
    def workspace(self) -> Path:
        """Scratch dir for intermediate jsonl + merged-model checkpoints.

        Placed *sibling* to output_dir so the ONNX export step can wipe
        output_dir's contents without losing the merged model. (Earlier
        version put workspace inside output_dir; the export's pre-clear
        deleted the merged model before optimum could read it.)
        """
        return self.output_dir.parent / f"{self.output_dir.name}.workspace"


def _read_golden(golden_path: Path) -> list[dict]:
    if not golden_path.exists():
        raise FileNotFoundError(
            f"golden set not found at {golden_path}. Build one with "
            f"`daecore bootstrap-golden-set` or write your own (see "
            f"docs/building-a-golden-set.md)."
        )
    entries: list[dict] = []
    with open(golden_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    if not entries:
        raise ValueError(f"golden set {golden_path} is empty")
    return entries


def _resolve_pairs(entries: list[dict], index_db: Path) -> list[dict]:
    """Resolve each (query, expected.matches_substring) → (query, positive_chunk).

    Looks up the substring against `chunks.content` in the index. The
    first matching chunk wins. Entries that don't resolve are skipped
    with a warning.
    """
    from daecore import storage
    conn = storage.open_db(str(index_db))
    try:
        all_chunks = conn.execute(
            'SELECT id, source_path, content FROM chunks ORDER BY rowid'
        ).fetchall()
    finally:
        conn.close()
    chunks_list = [dict(r) for r in all_chunks]

    pairs: list[dict] = []
    skipped = 0
    for entry in entries:
        # Accept both `question` (legacy phase7e shape) and `query`
        # (new docs/templates shape).
        query_text = entry.get('question') or entry.get('query')
        if not query_text:
            skipped += 1
            continue
        expected = entry.get('expected') or []
        if not expected:
            skipped += 1
            continue
        substr = expected[0].get('matches_substring', '').strip()
        if not substr:
            skipped += 1
            continue
        match = next(
            (c for c in chunks_list if substr in (c['content'] or '')), None,
        )
        if match is None:
            skipped += 1
            continue
        pairs.append({
            'query': query_text,
            'positive_chunk_id': match['id'],
            'positive_text': match['content'],
        })
    if skipped:
        print(
            f"  skipped {skipped}/{len(entries)} golden entries "
            f"(substring not found in index — re-run `daecore refresh`)",
            file=sys.stderr,
        )
    if not pairs:
        raise ValueError(
            "no golden entries resolved. Ensure `daecore refresh` ran first "
            "and that golden_set.jsonl substrings appear verbatim in your corpus."
        )
    return pairs


def _mine_hard_negatives(
    pairs: list[dict],
    index_db: Path,
    *,
    n_per_query: int,
    base_model: str,
    use_cuda: bool,
) -> list[dict]:
    """For each pair, pull dense-similar candidates from the index, drop
    the positive itself, and (best-effort) drop reranker-likely-positives.

    Returns: [{query, positive, hard_negatives: [str, ...]}, ...]
    """
    import sqlite3

    import sqlite_vec
    from fastembed import TextEmbedding
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        reranker = TextCrossEncoder('jinaai/jina-reranker-v1-turbo-en')
        rerank_available = True
    except Exception as e:
        print(
            f"  reranker unavailable ({type(e).__name__}); using dense-only "
            f"hard-negative mining (may include some false negatives)",
            file=sys.stderr,
        )
        reranker = None
        rerank_available = False

    providers = ['CUDAExecutionProvider'] if use_cuda else ['CPUExecutionProvider']
    try:
        embedder = TextEmbedding(base_model, providers=providers)
    except Exception:
        embedder = TextEmbedding(base_model, providers=['CPUExecutionProvider'])

    conn = sqlite3.connect(str(index_db), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    chunks_by_rowid = {
        int(r['rowid']): dict(r) for r in conn.execute(
            'SELECT rowid, id, source_path, content FROM chunks'
        ).fetchall()
    }

    out: list[dict] = []
    for i, p in enumerate(pairs):
        q_emb = list(embedder.embed([p['query']]))[0]
        blob = sqlite_vec.serialize_float32(list(q_emb))
        # sqlite-vec rejects k > 4096; clamp to mirror searcher's call site.
        knn_k = min(n_per_query * 4 + 5, 4096)
        rows = conn.execute(
            'SELECT rowid, distance FROM vec_chunks '
            'WHERE embedding MATCH ? AND k = ? ORDER BY distance',
            (blob, knn_k),
        ).fetchall()

        candidates: list[dict] = []
        for r in rows:
            ch = chunks_by_rowid.get(int(r['rowid']))
            if not ch:
                continue
            if ch['id'] == p['positive_chunk_id']:
                continue
            candidates.append({'content': ch['content']})

        if rerank_available:
            try:
                pos_score = float(list(reranker.rerank(p['query'], [p['positive_text']]))[0])
            except Exception:
                pos_score = 0.0
            kept: list[str] = []
            for c in candidates:
                try:
                    cs = float(list(reranker.rerank(p['query'], [c['content']]))[0])
                except Exception:
                    cs = 0.0
                if pos_score > 0 and cs > 0.5 * pos_score:
                    continue  # likely false negative
                kept.append(c['content'])
                if len(kept) >= n_per_query:
                    break
        else:
            kept = [c['content'] for c in candidates[:n_per_query]]

        out.append({
            'query': p['query'],
            'positive': p['positive_text'],
            'hard_negatives': kept,
        })
        if (i + 1) % 50 == 0:
            print(f"    mined {i + 1}/{len(pairs)}", file=sys.stderr)

    conn.close()
    return out


def _train_lora(
    triples_dataset_rows: list[dict],
    *,
    cfg: TrainConfig,
) -> Path:
    """Run the LoRA fine-tune. Returns the merged-model directory."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )
    from sentence_transformers.training_args import BatchSamplers

    triples: list[dict] = []
    for r in triples_dataset_rows:
        for neg in r.get('hard_negatives', []):
            triples.append({
                'anchor': r['query'],
                'positive': r['positive'],
                'negative': neg,
            })
    print(
        f"  built {len(triples)} (anchor, positive, negative) triples from "
        f"{len(triples_dataset_rows)} queries",
        file=sys.stderr,
    )
    if not triples:
        raise ValueError(
            "no triples produced — likely zero hard negatives mined. "
            "Check that the golden set positives exist in the index, and "
            "that the index has at least 100+ chunks for negative mining."
        )

    ds = Dataset.from_list(triples)

    print(f"  loading base model {cfg.base_model}", file=sys.stderr)
    model = SentenceTransformer(cfg.base_model, trust_remote_code=False)
    if cfg.use_cuda and torch.cuda.is_available():
        model = model.to('cuda')
        print(f"    CUDA: {torch.cuda.get_device_name(0)}", file=sys.stderr)
    else:
        print("    CPU (training will be slow; consider --use-cuda on a GPU box)",
              file=sys.stderr)

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=['query', 'key', 'value', 'dense'],
        bias='none',
    )
    inner = model[0].auto_model
    peft_model = get_peft_model(inner, lora_cfg)
    model[0].auto_model = peft_model
    peft_model.print_trainable_parameters()

    loss = losses.CachedMultipleNegativesRankingLoss(
        model=model, mini_batch_size=8,
    )

    cfg.workspace.mkdir(parents=True, exist_ok=True)
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(cfg.workspace / 'training_run'),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        warmup_ratio=0.1,
        fp16=cfg.use_cuda and torch.cuda.is_available(),
        bf16=False,
        save_strategy='no',
        eval_strategy='no',
        logging_steps=10,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        report_to=[],
        dataloader_num_workers=0,
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=targs, train_dataset=ds, loss=loss,
    )
    print(
        f"  training: epochs={cfg.epochs} batch={cfg.batch_size} "
        f"r={cfg.lora_r} alpha={cfg.lora_alpha} dropout={cfg.lora_dropout} "
        f"lr={cfg.learning_rate}",
        file=sys.stderr,
    )
    t0 = time.time()
    trainer.train()
    print(f"  trained in {time.time() - t0:.1f}s", file=sys.stderr)

    # sentence-transformers 5.x restores `model[0].auto_model` to the
    # inner BertModel after training (the peft wrapper is dropped from
    # the slot we wrote at line 314). 3.x kept our wrapper there, so
    # `model[0].auto_model.merge_and_unload()` worked. Use the direct
    # `peft_model` reference instead — the trained adapter weights live
    # on it regardless of which slot the trainer rewrote.
    merged = peft_model.merge_and_unload()
    model[0].auto_model = merged
    merged_dir = cfg.workspace / 'merged'
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(merged_dir))
    print(f"  saved merged model to {merged_dir}", file=sys.stderr)
    return merged_dir


_OUTPUT_SENTINEL_NAME = ".daecore-train-output"


class UnsafeOutputDirError(RuntimeError):
    """Raised when `--output` points at a directory we refuse to clean.

    Two ways to clear the guard:
      1. Use a fresh / empty output directory (recommended).
      2. Manually create `.daecore-train-output` inside the directory; we
         interpret that as "the user has already accepted that this
         dir is owned by `daecore train`."
    """


def _validate_output_dir_is_safe(output_dir: Path) -> None:
    """Refuse to wipe directories that look like accidents or shared roots.

    `_export_onnx` deletes the output directory's contents. A misclick
    on `--output ~`, `--output .`, or `--output ~/Documents/projects`
    would destroy real work. Defense in depth:

    * Reject a curated allow-list of "obviously wrong" paths (home,
      filesystem root, cwd, repo root if discoverable).
    * For any populated directory, require a `.daecore-train-output`
      sentinel file. The sentinel is auto-created on the first
      successful export so legitimate re-runs against the same dir
      keep working without fuss; the first run against a fresh dir
      is also fine (no contents to wipe).
    """
    abs_path = output_dir.resolve()

    forbidden = {
        Path.home().resolve(),
        Path(abs_path.anchor).resolve() if abs_path.anchor else Path('/').resolve(),
        Path.cwd().resolve(),
    }
    if abs_path in forbidden:
        raise UnsafeOutputDirError(
            f"refusing to use {abs_path} as `--output`; cleaning it would "
            f"destroy unrelated content. Pick a dedicated subdirectory "
            f"(e.g. `--output models/my-lora`)."
        )

    if not abs_path.exists():
        return

    contents = [c for c in abs_path.iterdir()]
    if not contents:
        return

    sentinel = abs_path / _OUTPUT_SENTINEL_NAME
    if not sentinel.exists():
        raise UnsafeOutputDirError(
            f"refusing to wipe the existing contents of {abs_path}: it "
            f"isn't marked as a daecore-train output directory. If this "
            f"directory IS owned by `daecore train`, drop a "
            f"`{_OUTPUT_SENTINEL_NAME}` file inside it (`touch "
            f"{abs_path}/{_OUTPUT_SENTINEL_NAME}`) and re-run. "
            f"Otherwise pass a fresh `--output` path."
        )


def _export_onnx(merged_dir: Path, output_dir: Path) -> None:
    """Run `optimum-cli export onnx` to convert the merged HF model.

    Held on the optimum exporter rather than `torch.onnx.export` because
    transformers 5.x's BertModel uses dynamic shape ops in its mask path
    (`masking_utils.sdpa_mask`) that defeat both the legacy `torch.jit.
    trace` and the newer dynamo exporter's strict-mode tracing, while
    `strict=False` silently ignores `dynamic_shapes` and specializes
    everything to the trace shape. The optimum subprocess wraps a
    proven export path, in exchange for the `optimum-onnx<4.58`
    transformers ceiling — see `[training]` notes in pyproject.toml.

    Clears `output_dir`'s contents (not the dir itself) so a prior
    failed run can't confuse the exporter. The sentinel-file guard in
    `_validate_output_dir_is_safe` prevents an accidental `--output ~`
    or `--output .` from destroying user content.
    """
    import subprocess
    _validate_output_dir_is_safe(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for child in output_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
    cmd = [
        sys.executable, '-m', 'optimum.exporters.onnx',
        '--model', str(merged_dir),
        '--task', 'feature-extraction',
        '--opset', '17',
        str(output_dir),
    ]
    print(f"  exporting ONNX → {output_dir}", file=sys.stderr)
    print(f"    {' '.join(cmd)}", file=sys.stderr)
    rc = subprocess.call(cmd)
    if rc != 0:
        raise RuntimeError(f"optimum onnx export failed with code {rc}")
    try:
        (output_dir / _OUTPUT_SENTINEL_NAME).touch()
    except OSError:
        pass


def train_embedder(cfg: TrainConfig) -> Path:
    """Top-level entry point for `daecore train`. Returns ONNX output dir."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    if cfg.index_db is None:
        raise ValueError(
            "index_db is required (defaults to your daecore.toml's index path). "
            "Run `daecore refresh` first so an index exists for negative mining."
        )
    if not cfg.index_db.exists():
        raise FileNotFoundError(
            f"index_db {cfg.index_db} does not exist. Run `daecore refresh` first."
        )

    print(f"daecore train: golden={cfg.golden_path}, output={cfg.output_dir}",
          file=sys.stderr)

    print("[1/4] reading golden set", file=sys.stderr)
    entries = _read_golden(cfg.golden_path)
    print(f"  {len(entries)} entries", file=sys.stderr)

    print("[2/4] resolving positives against the index", file=sys.stderr)
    pairs = _resolve_pairs(entries, cfg.index_db)
    print(f"  {len(pairs)} (query, positive) pairs", file=sys.stderr)

    print(f"[3/4] mining {cfg.hard_negatives} hard negatives per query",
          file=sys.stderr)
    triples = _mine_hard_negatives(
        pairs, cfg.index_db,
        n_per_query=cfg.hard_negatives,
        base_model=cfg.base_model,
        use_cuda=cfg.use_cuda,
    )

    print("[4/4] training LoRA + exporting ONNX", file=sys.stderr)
    merged_dir = _train_lora(triples, cfg=cfg)
    _export_onnx(merged_dir, cfg.output_dir)

    print(
        f"\ndaecore train: done.\n"
        f"  ONNX: {cfg.output_dir}\n"
        f"  to use:\n"
        f"    export DAECORE_EMBED_MODEL=daecore/{cfg.output_dir.name}\n"
        f"    export DAECORE_LORA_ONNX_DIR={cfg.output_dir}\n"
        f"    daecore refresh   # reindexes with your tuned embedder",
        file=sys.stderr,
    )
    return cfg.output_dir
