"""Chunk-equivalence CI gate for the auto-sole parser.

Runs over the committed, git-tracked `tests/fixtures/parser/corpus/` fixtures (CI-stable:
no external repo, no network). Imported by `tests/indexing/test_parser_equivalence.py`.

"Equivalent" means: for every labelled fixture, `parser="auto"` produces the
same chunk list as calling that shape's extractor directly — the function
`auto` dispatches to once it has detected the shape. Comparison is content +
the meaningful metadata keys + chunk count; `metadata.parser_trace` (auto-only
provenance, including the shape-detection verdict) is excluded — it is never
embedded / FTS-indexed / BM25-scored, so it cannot affect retrieval
(parity-safe by construction). So the gate proves auto's detection routes each
fixture to the right extractor AND enriches metadata only benignly (a superset).

Usage:
    python -m tests._helpers.equivalence_corpus    # exit 0 = green
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from daecore.parsers import ExtractionOutcome, builtin
from daecore.parsers import get as get_parser

PARSER_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "parser"
DEFAULT_CORPUS_DIR = PARSER_DIR / "corpus"
DEFAULT_LABELS = PARSER_DIR / "labels.jsonl"

# Meaningful (persisted / comparable) metadata keys a parser may set. Kept in
# sync with the storage first-class columns; everything else rides in
# `metadata` and is compared via the residual-metadata path below.
META_KEYS = ("type", "date", "title", "section_path")

# Post-cutover `auto` is the sole registered parser; a fixture's "gold" output
# is its shape's extractor called directly — the function `auto` dispatches to
# once it detects the shape. Keyed by the label's `shape` field.
_GOLD_BY_SHAPE = {
    "dated_entries": builtin.parse_dated_entries,
    "dated_incidents": builtin.parse_dated_incidents,
    "titled_sections": builtin.parse_titled_sections,
    "sections": builtin.parse_sections,
    "jsonl_records": builtin.parse_jsonl_records_outcome,
    "plaintext_blocks": builtin.parse_plaintext_blocks,
}


def strip_parser_trace(chunk: dict) -> dict:
    """Return a deep copy of `chunk` with `metadata.parser_trace` removed.

    Drops an emptied `metadata` dict so "only parser_trace" (auto) and "no
    metadata" (pinned) compare equal.
    """
    c = copy.deepcopy(chunk)
    meta = c.get("metadata")
    if isinstance(meta, dict):
        meta = {k: v for k, v in meta.items() if k != "parser_trace"}
        if meta:
            c["metadata"] = meta
        else:
            c.pop("metadata", None)
    return c


def chunk_signature(chunk: dict) -> dict:
    """Normalized comparable view: content + meaningful keys + residual metadata."""
    c = strip_parser_trace(chunk)
    sig: dict = {"content": c.get("content")}
    for k in META_KEYS:
        sig[k] = c.get(k)
    if "metadata" in c:
        sig["metadata"] = c["metadata"]
    return sig


def _chunk_equivalent(gold: dict, auto: dict) -> tuple[bool, str | None]:
    """`auto` is equivalent to the pinned `gold` chunk when content is
    byte-identical AND auto is a metadata SUPERSET — it may FILL a first-class
    key the gold left None (benign enrichment, e.g. a date parsed from the
    filename), but may never change or drop a value the gold set. Content loss is
    never masked: the content strings must match exactly, so the gate stays a
    data-loss gate, not a permissive one.
    """
    g = chunk_signature(gold)
    a = chunk_signature(auto)
    if g.get("content") != a.get("content"):
        return False, (
            f"content differs: A={str(g.get('content'))[:80]!r} vs "
            f"B={str(a.get('content'))[:80]!r}"
        )
    for k in META_KEYS:
        gv = g.get(k)
        if gv is not None and gv != a.get(k):
            # gold set this key; auto must not change or drop it (loss).
            return False, f"metadata {k} differs: A={gv!r} vs B={a.get(k)!r}"
    if g.get("metadata") != a.get("metadata"):
        return False, (
            f"residual metadata differs: A={g.get('metadata')} vs B={a.get('metadata')}"
        )
    return True, None


def compare_chunk_lists(
    chunks_a: list[dict], chunks_b: list[dict]
) -> tuple[bool, str | None]:
    """Compare two chunk lists modulo parser_trace.

    `chunks_a` is the pinned/gold reference; `chunks_b` is the `auto` output.
    Equivalence allows `auto` to ENRICH metadata (fill a None first-class key)
    but never to change/drop a set value or alter content or count — a strict
    superset. So the gate catches data loss (content / count / mutated metadata)
    while accepting benign date/title enrichment that `auto` adds.
    """
    n = min(len(chunks_a), len(chunks_b))
    for i in range(n):
        ok, diff = _chunk_equivalent(chunks_a[i], chunks_b[i])
        if not ok:
            return False, f"chunk[{i}] {diff}"
    if len(chunks_a) != len(chunks_b):
        return False, f"count differs: A={len(chunks_a)} B={len(chunks_b)}"
    return True, None


def compare_auto_vs_gold(
    path: Path,
    gold_shape: str,
    source_name: str,
    options: dict,
    repo_root: Path,
) -> tuple[bool, str | None]:
    """Parse `path` two ways — the shape's gold extractor, then auto — and compare.

    `gold_shape` is the fixture's labelled shape; its extractor is the function
    `auto` dispatches to. Default-deny: any exception parsing either way is a
    NON-equivalent result, as is a failed outcome or malformed record. Successful
    empty parses may agree. An unknown shape label is a gate failure, not a skip.
    """
    gold_fn = _GOLD_BY_SHAPE.get(gold_shape)
    if gold_fn is None:
        return False, f"unknown gold shape {gold_shape!r}"
    try:
        gold = gold_fn(path, source_name, options, repo_root)
        auto = get_parser("auto")(path, source_name, options, repo_root)
    except Exception as exc:  # noqa: BLE001 — a parse error is a gate failure, not green
        return False, f"parse error: {exc}"
    for name, outcome in (("gold", gold), ("auto", auto)):
        if isinstance(outcome, list):  # Text extractors return chunks directly.
            continue
        if outcome.disposition not in {"parsed", "empty"} or outcome.malformed_records:
            return False, f"{name} parse failed: {outcome.disposition} ({outcome.reason})"
    return compare_chunk_lists(
        gold.chunks if isinstance(gold, ExtractionOutcome) else gold, auto.chunks,
    )


def load_labels(labels_path: Path) -> list[dict]:
    """Read the JSONL label manifest (one object per fixture)."""
    out: list[dict] = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(json.loads(line))
    return out


def run_corpus(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    labels_path: Path = DEFAULT_LABELS,
) -> tuple[bool, list[dict]]:
    """Run the equivalence gate over the committed corpus.

    Returns (overall_pass, rows). `overall_pass` is True only when EVERY
    labelled fixture is chunk-equivalent — an empty corpus is NOT green
    (a gate that evaluates nothing must not assert success).
    """
    labels = load_labels(labels_path)
    rows: list[dict] = []
    overall = bool(labels)  # vacuous-truth guard: no fixtures → not green
    for entry in labels:
        rel = entry["file"]
        gold = entry["shape"]
        options = entry.get("options", {})
        source_name = entry.get("source_name", "corpus")
        path = corpus_dir.parent / rel if not Path(rel).is_absolute() else Path(rel)
        if not path.is_file():
            rows.append({"file": rel, "gold": gold, "equiv": False,
                         "diff": "fixture file missing"})
            overall = False
            continue
        equiv, diff = compare_auto_vs_gold(
            path, gold, source_name, options, corpus_dir.parent
        )
        rows.append({"file": rel, "gold": gold, "equiv": equiv, "diff": diff})
        overall = overall and equiv
    return overall, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    args = ap.parse_args(argv)

    overall, rows = run_corpus(args.corpus_dir, args.labels)
    print(f"{'fixture':48} {'gold_shape':18} EQUIV")
    print("-" * 80)
    for r in rows:
        print(f"{r['file']:48} {r['gold']:18} {r['equiv']}")
        if r["diff"]:
            print(f"      diff: {r['diff']}")
    print("=" * 80)
    if overall:
        print("CHUNK-EQUIVALENCE GATE: PASS -- auto matches every pinned fixture.")
        return 0
    print("CHUNK-EQUIVALENCE GATE: FAIL -- at least one fixture diverged (see above).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
