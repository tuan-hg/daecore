"""Recounts Daecore's LongMemEval-V2 results from the records in `results/`."""

import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

RUNS = {
    "One search": "one-search",
    "Luna, medium": "luna-medium",
    "Luna, medium, with notes": "luna-medium-notes",
    "Luna, xhigh": "luna-xhigh",
    "Luna, xhigh, with notes": "luna-xhigh-notes",
}
KINDS = {"static": "Facts", "dynamic": "Changes", "procedure": "Procedures", "gotchas": "Pitfalls"}


def read(name):
    path = Path(__file__).parent / "results" / f"daecore-0.3.16-{name}.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def load(name):
    return {row["question"]: row for row in read(name)}


def share(rows):
    right = sum(row["right"] for row in rows)
    return f"{right:3} of {len(rows)} = {right / len(rows):6.1%}"


def lead(one, other, draws=10_000):
    """The first run's lead in points over the same questions, with a 95% interval from resampling."""
    leads = Counter(one[name]["right"] - other[name]["right"] for name in sorted(one))
    values, weights, pick = list(leads), list(leads.values()), random.Random(0)
    drawn = sorted(mean(pick.choices(values, weights, k=len(one))) for _ in range(draws))
    found = sum(value * count for value, count in leads.items()) / len(one)
    return tuple(100 * x for x in (found, drawn[int(draws * 0.025)], drawn[int(draws * 0.975)]))


def explain(rows):
    """Where points were lost: in finding the answer, or in noticing a wrong premise."""
    known = [row for row in rows if "answer_in_evidence" in row]
    held = [row for row in known if row["answer_in_evidence"]]
    print(f"  Evidence held the answer in {len(held)} of {len(known)}, then right: {share(held)}")
    for said in ("called wrong", "something missing", "neither"):
        if found := [row for row in rows if row.get("premise") == said]:
            print(f"  Wrong premise, {said:18} {share(found)}")


def saving(effort):
    """What Luna did with Daecore while it read the recordings, before the first question."""
    rows, calls, refused = read(f"luna-{effort}-saving"), Counter(), Counter()
    for row in rows:
        calls.update(row["calls"])
        refused.update(row["refused"])
    saves = calls["remember"] + refused["remember"]
    print(
        f"\nNotes saved at {effort}, from {len(rows)} parts of the recordings\n"
        f"  {calls['remember']} saved, {calls['correct_memory']} corrected, {calls['annotate_memory']} additions, "
        f"{calls['recall'] + calls['browse']} searches\n"
        f"  {sum(not row['calls'].get('remember') for row in rows)} parts without a new note, "
        f"{refused['remember'] / saves:.0%} of the attempts to save refused"
    )


def main():
    runs = {label: load(name) for label, name in RUNS.items()}
    for label, held in runs.items():
        rows = list(held.values())
        print(
            f"\n{label}\n  {'All questions':20} {share(rows)}, {mean(row['seconds'] for row in rows):.1f} s each"
        )
        for kind, name in KINDS.items():
            print(
                f"  {name:20} {share([r for r in rows if r['kind'] == kind and not r['wrong_premise']])}"
            )
        print(f"  {'Together':20} {share([r for r in rows if not r['wrong_premise']])}")
        print(f"  {'Wrong premise':20} {share([r for r in rows if r['wrong_premise']])}")
        for domain in ("web", "enterprise"):
            print(f"  {domain.capitalize():20} {share([r for r in rows if r['domain'] == domain])}")
        explain(rows)
        if first := [row["first_round"] for row in rows if "first_round" in row]:
            again = sum(row["right"] for row in rows if "first_round" in row)
            before = sum(row["right"] for row in rows) - again + sum(one["right"] for one in first)
            print(
                f"  {len(first)} questions were asked again. Before that: {before} of {len(rows)} = {before / len(rows):.1%}"
            )
    for effort in ("medium", "xhigh"):
        saving(effort)
    print()
    for one, other in (
        ("Luna, medium, with notes", "Luna, medium"),
        ("Luna, xhigh, with notes", "Luna, xhigh"),
        ("Luna, medium, with notes", "One search"),
        ("Luna, xhigh, with notes", "One search"),
        ("Luna, xhigh, with notes", "Luna, medium, with notes"),
    ):
        found, low, high = lead(runs[one], runs[other])
        print(
            f"{one} against {other.lower()}: {found:+.1f} points, 95% interval {low:+.1f} to {high:+.1f}"
        )


if __name__ == "__main__":
    main()
