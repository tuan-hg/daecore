"""Unpack the benchmark's documents into a folder that Daecore can index, without the questions and answers."""

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

from data import fetch

# The archive also holds the questions with their right answers. Those must never be indexed.
QUESTIONS = {"questions.jsonl", "extra_questions.jsonl"}
DOCUMENT = re.compile(r"[a-z_]+/(?:[^/\\]+/)*dsid_[0-9a-f]{32}__[^/\\]+\.txt")
COUNT = 511_962


def chosen(names, size):
    """The first documents of a fixed random order, so everybody gets the same smaller set."""
    ranked = sorted(names, key=lambda n: hashlib.sha256(f"enterpriserag:{n}".encode()).digest())
    return sorted(ranked[:size])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="a new or empty folder outside this repository")
    parser.add_argument("--documents", type=int, default=COUNT, help="fewer, for a quick try")
    given = parser.parse_args()

    if given.folder.exists() and any(given.folder.iterdir()):
        parser.error(f"{given.folder} is not empty")
    with zipfile.ZipFile(fetch("all_documents.zip")) as archive:
        names = [one.filename for one in archive.infolist() if not one.is_dir()]
        names = [name for name in names if name not in QUESTIONS]
        if len(names) != COUNT or not all(
            DOCUMENT.fullmatch(name) and ".." not in name.split("/") for name in names
        ):
            raise SystemExit("The archive holds other files than the benchmark's documents.")
        names = chosen(names, given.documents)
        for number, name in enumerate(names, 1):
            path = given.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
            if number % 50_000 == 0:
                print(f"{number:,} of {len(names):,}")
    print(f"{len(names):,} documents are in {given.folder.resolve()}")


if __name__ == "__main__":
    main()
