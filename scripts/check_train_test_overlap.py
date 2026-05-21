"""Check overlap between training set candidate (golden_set_combined.jsonl)
and the new eval set (golden_set_v3_expanded.jsonl) for train-test leakage analysis."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "eval"
combined_path = ROOT / "golden_set_combined.jsonl"
v3_path = ROOT / "golden_set_v3_expanded.jsonl"

combined = [json.loads(line) for line in combined_path.open(encoding="utf-8")]
v3 = [json.loads(line) for line in v3_path.open(encoding="utf-8")]

a_ids = {r["id"] for r in combined}
b_ids = {r["id"] for r in v3}

print(f"combined: n={len(combined)}, unique ids={len(a_ids)}")
print(f"v3_expanded: n={len(v3)}, unique ids={len(b_ids)}")
print(f"overlap (id-equal): {len(a_ids & b_ids)}")

# Check question-text overlap (more sensitive than id)
a_qs = {r["question"] for r in combined}
b_qs = {r["question"] for r in v3}
print(f"question-text overlap: {len(a_qs & b_qs)}")

# Per-id-prefix counts (gNNN ranges)
def pref(ids):
    return Counter(i.split("g")[1][:1] if i.startswith("g") else "?" for i in ids if i)
print("\ncombined id-prefix counts:")
for k, v in sorted(pref(a_ids).items()):
    print(f"  g{k}*: {v}")
print("\nv3_expanded id-prefix counts:")
for k, v in sorted(pref(b_ids).items()):
    print(f"  g{k}*: {v}")

print(f"\nfirst 5 combined ids: {[r['id'] for r in combined[:5]]}")
print(f"last 5 combined ids:  {[r['id'] for r in combined[-5:]]}")
print(f"first 5 v3 ids:       {[r['id'] for r in v3[:5]]}")
print(f"last 5 v3 ids:        {[r['id'] for r in v3[-5:]]}")
