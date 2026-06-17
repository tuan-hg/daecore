"""Unify the three fine-tuning data sources into (query, positive_text) pairs.

Output: ``eval/private/training_sets/ft_pool_pairs.jsonl``, one row per pair:

    {"query_id", "query", "positive_chunk_id", "positive_text", "intent", "source"}

Three sources feed the pool:

- ``ft_synth_scrubbed.jsonl``  — synthetic question-chunk pairs (source="synth")
- ``ft_para_scrubbed.jsonl``   — paraphrased question variants (source="para")
- ``ft_direct_scrubbed.jsonl`` — real hand-written questions with substring-
                                  resolved expected chunks (source="real")

For synth and para, the positive text is looked up from ``ft_seed_chunks.jsonl``
by chunk_id. For real, each expected entry is resolved against the live index DB
by matching source_path (endswith in either direction, or same basename) AND
content (substring match); the shortest matching chunk wins.

Run with:
    <python> scripts/ft_pool_prepare.py [prepare]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "eval" / "private" / "training_sets"
SYNTH_PATH = TRAINING_DIR / "ft_synth_scrubbed.jsonl"
PARA_PATH = TRAINING_DIR / "ft_para_scrubbed.jsonl"
DIRECT_PATH = TRAINING_DIR / "ft_direct_scrubbed.jsonl"
SEED_CHUNKS_PATH = TRAINING_DIR / "ft_seed_chunks.jsonl"
OUT_PATH = TRAINING_DIR / "ft_pool_pairs.jsonl"
INDEX_DB = Path.home() / ".claude" / "daecore" / "index.db"


def _load_seed_chunks() -> dict[str, str]:
    """Return chunk_id -> content from ft_seed_chunks.jsonl."""
    chunks = {}
    with SEED_CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                chunks[row["chunk_id"]] = row["content"]
    return chunks


def resolve_chunk(chunks: list[dict], source_file: str, substring: str) -> dict | None:
    """Resolve a (source_file, substring) pair against a flat chunk list.

    Matching rules:
    - ``source_path`` of the chunk endswith ``source_file`` OR vice-versa,
      OR both basenames are equal.
    - The chunk ``content`` contains ``substring``.

    Among all matching chunks the SHORTEST content wins (minimises context
    noise around the target passage). Returns None when no chunk matches.

    Factored as a pure function so tests can exercise it without a DB.
    """
    candidates = []
    for c in chunks:
        cp = c.get("source_path") or ""
        path_match = (
            source_file.endswith(cp)
            or cp.endswith(source_file)
            or Path(source_file).name == Path(cp).name
        )
        if path_match and substring in (c.get("content") or ""):
            candidates.append(c)
    if not candidates:
        return None
    candidates.sort(key=lambda x: len(x.get("content") or ""))
    return candidates[0]


def cmd_prepare(args) -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from daecore import storage

    seed_chunks = _load_seed_chunks()
    print(f"loaded {len(seed_chunks)} seed chunks", file=sys.stderr)

    pairs = []
    unresolved_synth = 0
    unresolved_para = 0
    unresolved_real = 0

    # --- synth ---
    with SYNTH_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cid = row["chunk_id"]
            content = seed_chunks.get(cid)
            if content is None:
                unresolved_synth += 1
                continue
            pairs.append({
                "query_id": f"synth:{cid}:{row['question'][:32]}",
                "query": row["question"],
                "positive_chunk_id": cid,
                "positive_text": content,
                "intent": row.get("intent", ""),
                "source": "synth",
            })
    print(f"synth: {sum(1 for p in pairs if p['source']=='synth')} kept, "
          f"{unresolved_synth} unresolved (missing chunk_id in seed file)",
          file=sys.stderr)

    # --- para ---
    para_kept_start = len(pairs)
    with PARA_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cid = row["chunk_id"]
            content = seed_chunks.get(cid)
            if content is None:
                unresolved_para += 1
                continue
            pairs.append({
                "query_id": f"para:{cid}:{row['question'][:32]}",
                "query": row["question"],
                "positive_chunk_id": cid,
                "positive_text": content,
                "intent": row.get("intent", ""),
                "source": "para",
            })
    para_kept = len(pairs) - para_kept_start
    print(f"para:  {para_kept} kept, {unresolved_para} unresolved (missing chunk_id in seed file)",
          file=sys.stderr)

    # --- real_direct: resolve via live index DB ---
    if not INDEX_DB.is_file():
        print(f"WARNING: index DB not found at {INDEX_DB} — skipping real_direct source",
              file=sys.stderr)
        db_chunks: list[dict] = []
    else:
        conn = storage.open_db(str(INDEX_DB))
        db_chunks = [
            dict(r) for r in conn.execute(
                "SELECT id, source_path, content FROM chunks ORDER BY rowid"
            ).fetchall()
        ]
        conn.close()
        print(f"loaded {len(db_chunks)} chunks from index DB for real_direct resolution",
              file=sys.stderr)

    real_kept_start = len(pairs)
    with DIRECT_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for exp in row.get("expected", []):
                chunk = resolve_chunk(db_chunks, exp["source_file"], exp["matches_substring"])
                if chunk is None:
                    unresolved_real += 1
                    continue
                pairs.append({
                    "query_id": row["id"],
                    "query": row["question"],
                    "positive_chunk_id": chunk["id"],
                    "positive_text": chunk["content"],
                    "intent": row.get("type", ""),
                    "source": "real",
                })
    real_kept = len(pairs) - real_kept_start
    print(f"real:  {real_kept} kept, {unresolved_real} unresolved (no matching index chunk)",
          file=sys.stderr)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(pairs)} total pairs to {OUT_PATH}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd")
    sub = sp.add_parser("prepare", help="Build ft_pool_pairs.jsonl from all sources")
    sub.set_defaults(func=cmd_prepare)
    # Default command is prepare when no subcommand given
    ap.set_defaults(func=cmd_prepare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
