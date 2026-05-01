# Building a golden set

A golden set is a small JSONL file mapping queries to expected
retrieval targets. Daecore uses it for two things:

1. **Fine-tuning.** `daecore train` uses the golden set as positive pairs
   for contrastive LoRA training, mining hard negatives from the index.
2. **Evaluation.** A `daecore eval` command that scores recall@5 /
   recall@10 / MRR@10 against the golden set is on the roadmap but not
   shipped in v0.1.0; for now the canonical author runs the
   `eval/run_eval.py` research harness (not packaged) against the same
   JSONL shape this doc describes. The format below is forward-
   compatible with the planned command.

Without a golden set you can still use daecore day-to-day. With one,
you can train a custom embedder on your own corpus and (once `daecore
eval` ships) tell whether a config change is real signal or noise.

## File schema

JSONL — one entry per line. Each entry:

```json
{
  "id": "g001",
  "question": "How is webhook signature verification handled?",
  "expected": [
    {
      "source_file": "docs/security.md",
      "heading_path": "## HMAC verification",
      "matches_substring": "compare the signature header against an HMAC-SHA256 of the raw body"
    }
  ],
  "type": "pattern_recognition",
  "notes": ""
}
```

Fields:

| Field | Type | Required | Purpose |
|---|---|---|---|
| `id` | string | yes | Stable identifier. Convention: `g###`. Used for diffing eval runs. |
| `question` | string | yes | The query text. Phrase as the user / agent would naturally ask. |
| `expected` | array | yes | One or more chunks that should be retrieved. Multiple entries = multiple acceptable hits. |
| `expected[].source_file` | string | yes | Repo-relative path to the source file. |
| `expected[].heading_path` | string | yes | The chunk's `section_path` value (e.g. `## HMAC verification`). For `bullet_lessons`-shaped chunks this is `live`. |
| `expected[].matches_substring` | string | yes | A short verbatim substring that must appear in the retrieved chunk's content. The eval scorer uses substring matching for stability — exact rowid matching breaks across re-indexes. |
| `type` | string | yes | Question-shape taxonomy (see below). |
| `notes` | string | no | Free-form. Useful for "this is a corner case" annotations. |

## Type taxonomy

A small set keeps the taxonomy useful. Daecore uses 4:

| Type | Question shape | Example |
|---|---|---|
| `decision_rationale` | "Why ...?" / "Reason for ..." | "Why was Postgres chosen over Mongo?" |
| `pattern_recognition` | "What's the rule for ...?" / "Policy on ..." | "What's the rule for handling enqueue failures?" |
| `fact_lookup` | "What is ..." / "Where ..." / "When ..." | "Where is the API endpoint for user login?" |
| `how_to` | "How to ...?" / "What steps to ...?" | "How to run the test suite locally?" |

`daecore bootstrap-golden-set` auto-classifies type from question phrasing
(prefix-based heuristic, see `cli._classify_question_type`). You can
edit the resulting JSONL freely; the field is a hint, not a constraint.

## Minimum useful size

**Floor: n = 20.** Below that, a single misranking shifts your reported
recall by 5+ percentage points, which is louder than the change you're
trying to measure.

The Wilson confidence interval at n = 20, p = 0.5 has half-width ~22pp
at 95% confidence. That sounds bad, but binary recall@5 is bounded
between 0 and 1 — so a measured 0.85 has a Wilson 95% CI of roughly
[0.62, 0.96] at n = 20, [0.74, 0.92] at n = 50, [0.81, 0.91] at n = 100.
Past n ≈ 100, adding entries gives diminishing returns for measurement
purposes (training is a separate question — see below).

**Recommended sizes:**

- **n < 20:** for sanity-checking the pipeline ran. Don't compare
  numbers across runs.
- **n = 20–50:** baseline-quality measurement. "Did this change help?"
  is answerable for changes ≥ 5pp.
- **n = 50–100:** good baseline. Sufficient for an eval harness to
  detect most changes worth caring about (the v0.1.0 release ships
  the JSONL shape; the eval CLI is planned).
- **n ≥ 100:** the floor for `daecore train`. Below this, LoRA
  fine-tuning typically overfits the golden set and degrades on
  held-out queries.
- **n ≥ 200:** comfortable training set. The diminishing-returns curve
  flattens here.

## How to build one (3 paths)

### Path A: bootstrap from indexed chunks

```bash
daecore bootstrap-golden-set --target 30
```

Picks 30 H2-anchored chunks distributed round-robin across sources,
prompts you with each chunk's preview, asks "what question would
surface this?". Auto-classifies type, writes
`eval/golden_set.jsonl`.

This is the fastest path. ~15-30 minutes for 30 entries. Re-running
appends by default (`--action overwrite` to replace).

Tradeoff: questions are *retrofitted* to chunks, which biases the set
toward "queries the corpus already answers." That's fine for measuring
retrieval quality on existing content. It's worse for measuring "what
would users actually ask?" — see Path C for that.

### Path B: hand-write from real conversations

After using daecore for a few weeks, scan your conversation logs (or
your `git log` of doc-edit commits) for moments where you wished the
agent had found the right doc. Each one is a golden-set entry.

Format:

```jsonl
{"id": "g001", "question": "verbatim or paraphrase from the conversation", "expected": [{"source_file": "docs/...", "heading_path": "## ...", "matches_substring": "..."}], "type": "...", "notes": ""}
```

Match `heading_path` and `matches_substring` to the chunk by reading
your `docs/`. If the right doc *doesn't exist yet*, write it first,
then add the entry pointing at the new chunk.

This produces the highest-signal entries — they're real questions
attached to real context.

### Path C: derive from agent failures

Best signal: capture queries where the agent got the answer wrong
(or got nothing back) and the right doc *did* exist. Each such
mismatch is a golden-set entry that doubles as a regression test.

The volume is naturally low (a few per week of active use). Combine
with Path A for breadth.

## What makes a question good

The question should:

1. **Be specific enough to have a single best answer.** "How are
   errors handled?" is too broad — every error post-mortem in the
   corpus matches loosely. "How was the duplicate-charge bug from
   Q1 fixed?" is specific enough.
2. **Use the user's vocabulary, not the doc's.** If the doc says
   "idempotency token" and users say "request id", the question
   should say "request id" — that's the actual retrieval test.
3. **Be self-contained.** "What was that lesson about retries?" needs
   external context. "What's the rule for retrying failed enqueues?"
   doesn't.

## What makes `expected` good

- **`matches_substring` should be the most stable phrase in the chunk.** Pick a sentence the doc author wouldn't reword in a refactor. The chunk's title or a definitional sentence usually qualifies.
- **Avoid substrings shorter than ~30 chars.** They're prone to false matches across the corpus.
- **One `expected` entry per question is the norm.** Multiple entries are useful when the right answer is genuinely "any of these chunks would do" — common for cross-cutting concerns where the same rule lives in `lessons.md` and `rules.md`.

## What NOT to put in a golden set

- Questions whose answer isn't in your corpus. They'll hurt
  recall@k on every run.
- Questions with the answer split across many chunks. Daecore retrieves
  per-chunk, not per-document; a question requiring synthesis is a
  bad fit.
- Identifiers your team has stopped using. "Where is the legacy v1 API
  documented?" stays in the set but rots fast.

## Re-running over time

Golden sets decay. Once an eval harness logs per-entry hit/miss, you
can spot entries that consistently score 0 — those are candidates for
review:

- The doc moved → update `source_file`.
- The doc was rewritten → update `matches_substring` and
  `heading_path`.
- The question is now obsolete → remove the entry.

Re-bootstrap quarterly if your corpus has shifted significantly.
The example golden sets shipped under `templates/golden_sets/` are a
useful starting reference for what mature entries look like — they
demonstrate the schema, not real chunks in your repo.
