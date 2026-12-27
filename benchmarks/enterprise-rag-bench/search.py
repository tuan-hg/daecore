"""Ask a running Daecore the benchmark's questions, and write down the documents and the seconds of each reply.

It connects as any agent does, and calls `recall` once for each question, word for word.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from data import fetch, rows

DOCUMENT_ID = re.compile(r"dsid_[0-9a-f]{32}")


def connection():
    """The entry that `daecore setup --guide` prints for an agent app without a built-in helper."""
    daecore = shutil.which("daecore")
    if not daecore:
        raise SystemExit("The daecore command was not found. Install Daecore first.")
    done = subprocess.run(
        [daecore, "setup", "--guide"], capture_output=True, text=True, encoding="utf-8", check=True
    )
    for block in re.findall(r"```json\n(.*?)```", done.stdout, re.DOTALL):
        entry = json.loads(block)
        if "command" in entry:
            return entry
    raise SystemExit("`daecore setup --guide` shows no connection. Run `daecore setup` first.")


class Daecore:
    def __init__(self, folder):
        entry = connection()
        # Daecore searches the workspace that the program runs in.
        self.server = subprocess.Popen(
            [entry["command"], *entry.get("args", [])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=folder, env=os.environ | entry.get("env", {}), text=True, encoding="utf-8",
        )  # fmt: skip
        self.count = 0
        who = {"name": "enterprise-rag-bench", "version": "1"}
        self.request("initialize", protocolVersion="2025-06-18", capabilities={}, clientInfo=who)
        self.send(method="notifications/initialized")

    def send(self, **message):
        self.server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self.server.stdin.flush()

    def request(self, method, **params):
        self.count += 1
        self.send(id=self.count, method=method, params=params)
        for line in self.server.stdout:
            answer = json.loads(line)
            if answer.get("id") == self.count and ("result" in answer or "error" in answer):
                return answer
        raise SystemExit("Daecore ended the connection. `daecore status` may say why.")

    def recall(self, question):
        """The documents of the reply in its order, and the seconds until it came."""
        asked = {"query": question, "id_prefix": ["corp_"]}
        began = time.monotonic()
        answer = self.request("tools/call", name="recall", arguments=asked)
        seconds = time.monotonic() - began
        reply = json.loads(answer["result"]["content"][0]["text"]) if "result" in answer else {}
        # A search without the reranker or on half an index would make Daecore look worse than it is.
        notices = {notice["code"] for notice in reply.get("notices") or []}
        if (
            reply.get("outcome") not in ("served", "empty")
            or reply.get("relevance", "").startswith("unconfirmed")
            or notices - {"recall_limit_reached"}
        ):
            raise SystemExit(f"Not a full search: {json.dumps(reply or answer)[:400]}")
        found = (
            DOCUMENT_ID.search(item.get("source_path", "")) for item in reply.get("items") or []
        )
        return list(dict.fromkeys(match[0] for match in found if match)), seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the documents' folder, indexed by Daecore")
    parser.add_argument("results", type=Path, help="the file to write; a started one goes on")
    parser.add_argument("--questions", type=int, default=500, help="fewer, for a quick try")
    given = parser.parse_args()

    questions = rows(fetch("questions.jsonl"))[: given.questions]
    done = {row["question_id"] for row in rows(given.results)} if given.results.exists() else set()
    daecore = Daecore(given.folder)
    with given.results.open("a", encoding="utf-8", newline="\n") as file:
        for number, question in enumerate(questions, 1):
            if question["question_id"] in done:
                continue
            documents, seconds = daecore.recall(question["question"])
            row = {"question_id": question["question_id"], "seconds": round(seconds, 3)}
            file.write(json.dumps(row | {"documents": documents}) + "\n")
            file.flush()
            if number % 50 == 0:
                print(f"{number} of {len(questions)} questions")
    print(f"The results are in {given.results}. Score them with score.py.")


if __name__ == "__main__":
    main()
