"""The files that these scripts download, each with a fixed version and checksum."""

import hashlib
import json
import urllib.request
from pathlib import Path

BENCHMARK = "https://github.com/onyx-dot-app/EnterpriseRAG-Bench"
BOARD = "https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard"
RAW = BENCHMARK.replace("github.com", "raw.githubusercontent.com")
ANSWERS = f"{BOARD}/resolve/457e6b57a6811f9ba32dbcec83a40b42e6f14c15/data/raw_data"
ENTERPRISE_RAG = "https://raw.githubusercontent.com/deepakdantagani/enterprise-rag"
VOYAGE = f"{ENTERPRISE_RAG}/eeaf2a71a1646c7dbd9ca681a8cef81675022a76/docs/eval/runs"
FILES = {
    "all_documents.zip": (
        f"{BENCHMARK}/releases/download/v1.0.0/all_documents.zip",
        "9d1174928696ad08bc15f3f104739519de633c1605a4ec2034e0e3c0087bc5cd",
    ),
    "questions.jsonl": (
        f"{RAW}/d36685e273713975ee20299bbf1ab64165575b3c/questions.jsonl",
        "f9524b9157cd43aae36b99333a124738804306ea6d07f332d49faa6d3d147905",
    ),
    "answers_bm25.jsonl": (
        f"{ANSWERS}/answers_bm25.jsonl",
        "592ad73de9d0ebac4c70dd96fde303acbcbc4b93d4fe26eebd6ee814e4f68cb0",
    ),
    "answers_vector.jsonl": (
        f"{ANSWERS}/answers_vector.jsonl",
        "36b378056e08af76aa2981fc2997eee11e262acb707e84849eb2119e26c44aa9",
    ),
    "scores_voyage.jsonl": (
        f"{VOYAGE}/2026-09-27-baseline__voyage_4-v0-dense-exact/scored.jsonl",
        "8aef041ec610c31f6601772f6999d454cd13fcc381a40deabd81bca889d77a6a",
    ),
}
DOWNLOADS = Path(__file__).parent / "downloads"


def fetch(name):
    """Download a file once. A file with another checksum is refused, because other data gives other scores."""
    address, wanted = FILES[name]
    path = DOWNLOADS / name
    if not path.exists():
        print(f"Downloading {address}")
        DOWNLOADS.mkdir(exist_ok=True)
        part = path.with_name(f"{name}.part")
        with urllib.request.urlopen(address, timeout=60) as source, part.open("wb") as file:
            while block := source.read(2**20):
                file.write(block)
        part.replace(path)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != wanted:
            raise SystemExit(f"{path} is not the expected file. Delete it and try again.")
    return path


def rows(path):
    return [json.loads(line) for line in Path(path).read_text("utf-8").splitlines()]
