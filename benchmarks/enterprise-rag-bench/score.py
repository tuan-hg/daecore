"""Compare lists of found documents with the right ones. Needs no Daecore, only Python 3.12 or newer."""

import argparse
from pathlib import Path
from statistics import mean, median, stdev

from data import fetch, rows

RESULTS = Path(__file__).parent / "results"
FIRST = 10
# The first searches after a start are slower, because Daecore still loads its index.
WARM_UP = 50
RUNS = {
    "All documents, main run": "20-passages",
    "All documents, normal reply": "normal-reply",
    "All documents, repeat": "20-passages-repeat",
    "10,240 documents": "20-passages-10240-documents",
}


def recall(found, right):
    """The benchmark's own measure: how many percent of the right documents were found."""
    return 100 * len(right & set(found)) / len(right)


def table(columns, lines):
    print(f"\n{'':34}" + "".join(f"{name:>20}" for name in columns))
    for title, cells in lines:
        print(f"{title:34}" + "".join(f"{cell:>20}" for cell in cells))


def hit(found, right):
    """Whether at least one right document was found, as 100 or 0 percent."""
    return 100 * bool(right & set(found))


def at(measure, count, found, right):
    """A measure over the first documents of each list, averaged over the questions."""
    return f"{mean(measure(found[q][:count], wanted) for q, wanted in right.items()):.1f}%"


def scores(found, right):
    """One search's numbers over all questions that have a right document, for its whole list."""
    lists = [(found[question], wanted) for question, wanted in right.items()]
    return {
        "Recall": at(recall, None, found, right),
        "Hit": at(hit, None, found, right),
        "Documents per question": f"{mean(len(f) for f, _ in lists):.1f}",
        "Of them wrong": f"{mean(len(set(f) - w) for f, w in lists):.1f}",
    }


def gap(ours, theirs, right):
    """How far ahead the first search is on the same questions, with its 95% interval."""
    gaps = [recall(ours[q], wanted) - recall(theirs[q], wanted) for q, wanted in right.items()]
    margin = 1.96 * stdev(gaps) / len(gaps) ** 0.5
    more, less = sum(one > 0 for one in gaps), sum(one < 0 for one in gaps)
    print(
        f"\nDaecore against BM25: {mean(gaps):+.1f} points, 95% interval {mean(gaps) - margin:+.1f} "
        f"to {mean(gaps) + margin:+.1f}.\nMore found on {more} questions, less on {less}, "
        f"the same on {len(gaps) - more - less}."
    )


def times(path):
    """The median, what 95% stay within and the slowest, then the first two again without the warm-up."""
    asked = [row["seconds"] for row in rows(path)]
    whole, later = sorted(asked), sorted(asked[WARM_UP:]) or [0]
    cells = [median(whole), whole[int(0.95 * len(whole))], whole[-1]]
    cells += [median(later), later[int(0.95 * len(later))]]
    return [f"{cell:.2f} s" for cell in cells]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=RESULTS / "daecore-0.3.15-20-passages.jsonl",
        help="a file that search.py wrote, scored by its first ten documents",
    )  # fmt: skip
    given = parser.parse_args()

    questions = rows(fetch("questions.jsonl"))
    right = {
        row["question_id"]: set(row["expected_doc_ids"])
        for row in questions
        if row["expected_doc_ids"]
    }
    ours = {row["question_id"]: row["documents"] for row in rows(given.results)}
    if missing := right.keys() - ours.keys():
        raise SystemExit(f"{given.results} lacks {len(missing)} questions. Run search.py again.")
    searches = {"Daecore, first 10": {q: found[:FIRST] for q, found in ours.items()}}
    for name, system in (("BM25", "bm25"), ("OpenAI embeddings", "vector")):
        answers = rows(fetch(f"answers_{system}.jsonl"))
        searches[name] = {
            row["question_id"]: list(dict.fromkeys(row["document_ids"]))[:FIRST] for row in answers
        }
    if given.results.parent == RESULTS:
        normal = rows(RESULTS / "daecore-0.3.15-normal-reply.jsonl")
        searches["Daecore, normal"] = {row["question_id"]: row["documents"] for row in normal}

    print(f"{len(right)} of the {len(questions)} questions have a right document.")
    found = {name: scores(lists, right) for name, lists in searches.items()}
    titles = next(iter(found.values()))
    table(searches, [(title, [one[title] for one in found.values()]) for title in titles])
    first, bm25 = searches["Daecore, first 10"], searches["BM25"]
    gap(first, bm25, right)

    names = ("Daecore, first 10", "BM25", "OpenAI embeddings")
    lines = [
        (f"{title}@{count}", [at(measure, count, searches[name], right) for name in names])
        for title, measure in (("Recall", recall), ("Hit", hit))
        for count in (1, 3, 5, FIRST)
    ]
    table(["Daecore", "BM25", "OpenAI embeddings"], lines)

    kinds = {}
    for row in questions:
        if row["question_id"] in right:
            kinds.setdefault(row["question_type"], []).append(row["question_id"])
    lines = []
    for kind, asked in sorted(kinds.items(), key=lambda one: (-len(one[1]), one[0])):
        cells = [f"{mean(recall(one[q], right[q]) for q in asked):.1f}%" for one in (first, bm25)]
        lines.append((kind, [len(asked), *cells]))
    table(["Questions", "Daecore, first 10", "BM25"], lines)

    if given.results.parent == RESULTS:
        none = [row["question_id"] for row in questions if row["question_type"] == "info_not_found"]
        lines = []
        for name, lists in (
            ("Always 20 passages", ours),
            ("Normal reply", searches["Daecore, normal"]),
        ):
            found = mean(recall(lists[q], wanted) for q, wanted in right.items())
            sizes = [mean(len(lists[q]) for q in asked) for asked in (right, none)]
            lines.append((name, [f"{found:.1f}%", *(f"{size:.1f}" for size in sizes)]))
        table(["Recall", "Documents", "Without an answer"], lines)

    timed = [("This result", times(given.results))]
    if given.results.parent == RESULTS:
        timed = [(n, times(RESULTS / f"daecore-0.3.15-{file}.jsonl")) for n, file in RUNS.items()]
    late = f"after {WARM_UP}: "
    table(["Median search", "95% within", "Slowest", f"{late}median", f"{late}95%"], timed)


if __name__ == "__main__":
    main()
