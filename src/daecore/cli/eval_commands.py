"""Evaluation and golden-set CLI commands."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore.cli.common import _load_config


def _classify_question_type(question: str) -> str:
    """Best-effort taxonomy assignment based on question phrasing."""
    q = question.lower().strip()
    if q.startswith(('why', 'rationale', 'reason')) or 'rationale' in q or 'decision' in q:
        return 'decision_rationale'
    if q.startswith(('how do', 'how to', 'how can', 'what steps', 'what is the procedure')):
        return 'how_to'
    if q.startswith(('what is', 'where ', 'when ', 'which ')):
        return 'fact_lookup'
    return 'pattern_recognition'


def _matches_substring_for(content: str) -> str:
    """Pick a stable phrase from the chunk that retrieval matching can grep on."""
    from daecore.retrieval import matches_substring_for

    return matches_substring_for(content)


def cmd_bootstrap_golden_set(args):
    """Walk H2 anchors from the index, ask user for surfacing questions.

    Output: `eval/golden_set.jsonl` (or `--output PATH`). Re-runs append by
    default; `--overwrite` replaces. Stops cleanly on Ctrl+C, saving entries
    collected so far.
    """
    import json as _json
    import random as _random

    from daecore import storage

    config = _load_config(args)
    db_path = Path(config.index_path)
    if not db_path.exists():
        print(
            "ERROR: no index. Run `daecore refresh` first to build the corpus "
            "this command samples from.",
            file=sys.stderr,
        )
        return 1

    output = Path(args.output) if args.output else (
        config.repo_root / 'eval' / 'golden_set.jsonl'
    )

    # Re-run handling.
    existing: list[dict] = []
    mode_msg = 'creating new golden set'
    if output.exists():
        action = args.action  # 'append' / 'overwrite' / None
        if action is None and not args.no_prompt:
            raw = input(
                f"{output} already exists. (a)ppend, (o)verwrite, (q)uit? [a]: "
            ).strip().lower() or 'a'
            if raw.startswith('q'):
                print("aborted.")
                return 0
            action = 'overwrite' if raw.startswith('o') else 'append'
        elif action is None:
            action = 'append'
        if action == 'append':
            with open(output, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            existing.append(_json.loads(line))
                        except _json.JSONDecodeError:
                            pass
            mode_msg = f'appending to existing {len(existing)} entries'
        else:
            mode_msg = 'overwriting existing file'

    # Sample H2-anchored chunks. Querying for `section_path LIKE '%##%'`
    # grabs both `## H2` and `# H1 / ## H2` shapes (markdown_section vs
    # markdown_h1_h2). Bullet parsers don't produce H2 paths so they
    # naturally drop out — bullets are usually too small to be standalone
    # golden-set targets anyway.
    conn = storage.open_db(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT rowid, source, source_path, section_path, content, title, date
            FROM chunks
            WHERE section_path IS NOT NULL
              AND section_path LIKE '%##%'
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        print(
            "ERROR: no H2-anchored chunks in the index. The bootstrap flow "
            "needs section-style chunks (markdown_section / markdown_h1_h2 "
            "parsers). Bullet-only corpora aren't supported yet — add a "
            "section-shaped source to daecore.toml or skip this step.",
            file=sys.stderr,
        )
        return 1

    target = max(1, args.target)
    if target > len(rows):
        print(f"  note: requested --target={target} but only {len(rows)} H2 chunks exist; capping.")
        target = len(rows)

    # Distribute across sources: round-robin through source-buckets so a
    # single dominant source doesn't crowd out smaller ones.
    by_source: dict[str, list] = {}
    for r in rows:
        by_source.setdefault(r['source'], []).append(r)
    rng = _random.Random(args.seed)
    for src in by_source:
        rng.shuffle(by_source[src])
    sources = list(by_source.keys())
    picked: list = []
    while len(picked) < target and any(by_source.values()):
        for src in sources:
            if by_source[src] and len(picked) < target:
                picked.append(by_source[src].pop())

    # Determine starting id index from existing entries.
    def _next_id_index(entries: list[dict]) -> int:
        max_n = 0
        for e in entries:
            eid = e.get('id', '')
            if isinstance(eid, str) and len(eid) > 1:
                try:
                    max_n = max(max_n, int(''.join(c for c in eid if c.isdigit()) or '0'))
                except ValueError:
                    pass
        return max_n + 1

    next_idx = _next_id_index(existing)

    print(f"\nbootstrap-golden-set: {mode_msg}")
    print(
        f"  sampled {len(picked)} H2 chunk(s) across {len(sources)} source(s); "
        f"output -> {output}"
    )
    print("  Empty input skips a chunk. Ctrl+C saves what you've entered so far.\n")

    new_entries: list[dict] = []
    try:
        for i, r in enumerate(picked, start=1):
            section = r['section_path'] or '?'
            preview = (r['content'] or '')[:300].replace('\n', ' ')
            print(f"--- {i}/{len(picked)}  ({r['source']}) {section}")
            print(f"    {r['source_path']}")
            print(f"    {preview}{'...' if len(r['content'] or '') > 300 else ''}")
            try:
                question = input("    question (empty=skip): ").strip()
            except EOFError:
                question = ''
            if not question:
                continue
            entry = {
                'id': f'g{next_idx:03d}',
                'question': question,
                'expected': [{
                    'source_file': r['source_path'],
                    'heading_path': section,
                    'matches_substring': _matches_substring_for(r['content']),
                }],
                'type': _classify_question_type(question),
                'notes': '',
            }
            new_entries.append(entry)
            next_idx += 1
            print(f"    -> {entry['id']} (type: {entry['type']})\n")
    except KeyboardInterrupt:
        print("\n  interrupted — saving entries collected so far")

    output.parent.mkdir(parents=True, exist_ok=True)
    final_entries = existing + new_entries if mode_msg.startswith('appending') else new_entries
    with open(output, 'w', encoding='utf-8') as f:
        for e in final_entries:
            f.write(_json.dumps(e, ensure_ascii=False) + '\n')

    print(
        f"\nwrote {len(final_entries)} entries to {output} "
        f"(+{len(new_entries)} new this run)"
    )
    if len(final_entries) >= 100:
        print("  ready for LoRA fine-tuning — corpus passes the ~100-entry training floor.")
    elif len(final_entries) >= 20:
        print("  enough for `daecore eval` baseline; aim for ~100+ before LoRA training.")
    else:
        print("  add more entries (target ≥20) before relying on `daecore eval` numbers.")
    return 0

def cmd_evaluate(args):
    """Run `daecore eval` against a golden set and emit results.json."""
    config = _load_config(args)
    try:
        from daecore.eval import retrieval as evaluation
    except ImportError as e:
        print(
            f"ERROR: `daecore eval` requires the [eval] extras "
            f"(`pip install daecore[eval]`). Missing: {e}",
            file=sys.stderr,
        )
        return 1
    return evaluation.cli_main(args, config)
