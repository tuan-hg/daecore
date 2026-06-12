"""Engine-parity gate: torch vs ONNX serving of one classifier bundle.

The export is an engine change, not a new instrument — so the gate is
strict: ZERO stamp-set flips at BOTH τ tables and a bounded posterior delta
across a representative corpus. Texts come from a real daecore index
(`--index-db`, the actual serving distribution) and/or JSONL files, plus a
built-in edge corpus (empty/short/boundary-length/multilingual/emoji/code).

Requires both engines installed (torch + transformers AND onnxruntime +
tokenizers) — a development gate, never a user-side check.

Usage:
    python scripts/verify_classifier_onnx_parity.py <model_dir>
        [--index-db PATH] [--texts-jsonl PATH --text-field content]
        [--sample 400] [--seed 7] [--tolerance 1e-4]
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from pathlib import Path

EDGE_CORPUS = [
    '',
    'a',
    'x' * 1100,
    ('Always quote interpreter paths containing spaces; activation scripts '
     'break otherwise and the failure is silent. ') * 40,
    'Chuyển tiền từ Mỹ về Việt Nam cần tuân thủ hạn mức ngoại hối của Ngân '
    'hàng Nhà nước; vượt hạn mức phải có giấy tờ chứng minh mục đích.',
    'Deploy failed 🔥 again — rollback ✅, root cause: emoji in the commit '
    'message broke the changelog parser 🤯.',
    'def softmax(x):\n    e = np.exp(x - x.max(-1, keepdims=True))\n    '
    'return e / e.sum(-1, keepdims=True)\n',
    '\n\n\n   \t\t  \n',
]


def _load_corpus(args) -> list[str]:
    texts: list[str] = list(EDGE_CORPUS)
    if args.index_db:
        conn = sqlite3.connect(str(args.index_db))
        rows = [r[0] for r in conn.execute(
            'SELECT content FROM chunks WHERE content IS NOT NULL',
        )]
        conn.close()
        rng = random.Random(args.seed)
        take = min(args.sample, len(rows))
        texts.extend(rng.sample(rows, take))
        print(f'index corpus: {take} of {len(rows)} chunks', flush=True)
    for path in args.texts_jsonl or []:
        n = 0
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                value = json.loads(line).get(args.text_field)
                if value:
                    texts.append(str(value))
                    n += 1
        print(f'{path}: {n} texts', flush=True)
    return texts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--index-db', type=Path, default=None)
    parser.add_argument('--texts-jsonl', type=Path, action='append')
    parser.add_argument('--text-field', default='content')
    parser.add_argument('--sample', type=int, default=400)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--tolerance', type=float, default=1e-4)
    args = parser.parse_args()

    from daecore.inference.comprehension_classifier import (
        FACETS,
        TAU_CONTRACT,
        TAU_RECALL_LEANING,
        ComprehensionClassifier,
        stamps_from_posteriors,
    )

    texts = _load_corpus(args)
    print(f'total corpus: {len(texts)} texts', flush=True)

    results: dict[str, list[dict[str, float]]] = {}
    for backend in ('torch', 'onnx'):
        clf = ComprehensionClassifier(args.model_dir, backend=backend)
        t0 = time.monotonic()
        stamps = clf.classify_batch(
            texts,
            on_progress=lambda done, total: print(
                f'  {backend}: {done}/{total}', flush=True,
            ) if done % 16 == 0 or done == total else None,
        )
        dt = time.monotonic() - t0
        results[backend] = [s.posteriors for s in stamps]
        provider = (
            clf._session.get_providers()[0] if backend == 'onnx'
            else str(getattr(clf, '_device', 'cpu'))
        )
        print(f'{backend} [{provider}]: {len(texts)} texts in {dt:.1f}s', flush=True)

    max_delta = 0.0
    per_facet: dict[str, float] = dict.fromkeys(FACETS, 0.0)
    flips: list[tuple[int, str, tuple, tuple]] = []
    for i, (ref, got) in enumerate(zip(results['torch'], results['onnx'])):
        for facet in FACETS:
            d = abs(ref[facet] - got[facet])
            per_facet[facet] = max(per_facet[facet], d)
            max_delta = max(max_delta, d)
        for tau_name, tau in (
            ('recall', TAU_RECALL_LEANING), ('contract', TAU_CONTRACT),
        ):
            a = stamps_from_posteriors(
                ref, tau=tau, classifier_version='x', tau_version='x',
            ).content_types
            b = stamps_from_posteriors(
                got, tau=tau, classifier_version='x', tau_version='x',
            ).content_types
            if a != b:
                flips.append((i, tau_name, a, b))

    print(f'max |posterior delta|: {max_delta:.3e}', flush=True)
    for facet in FACETS:
        print(f'  {facet}: {per_facet[facet]:.3e}', flush=True)
    print(f'stamp flips (both tau tables): {len(flips)}', flush=True)
    for i, tau_name, a, b in flips[:10]:
        print(f'  FLIP text[{i}] tau={tau_name}: {a} -> {b}', flush=True)

    ok = not flips and max_delta <= args.tolerance
    print('PARITY: ' + ('PASS' if ok else 'FAIL'), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
