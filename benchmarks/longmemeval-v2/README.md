# LongMemEval-V2

These are the records of Daecore's five runs on
[LongMemEval-V2](https://github.com/xiaowu0162/LongMemEval-V2), a public benchmark that asks 451
questions about recorded work on websites. The
[result page](../../docs/benchmarks/longmemeval-v2.md) explains the numbers and their limits.

## Recount the scores

This takes a few seconds. It needs Python 3.12 or newer, and no Daecore:

```bash
python score.py
```

It prints the scores by kind of question, where points were lost, what was done while the notes were
saved, and the differences between the runs with their 95% intervals.

| File in `results/` | What it holds |
|---|---|
| `daecore-0.3.16-luna-xhigh-notes.jsonl` | The main run. GPT-5.6 Luna at xhigh effort searches with Daecore, after it had read all recordings and saved notes in Daecore: 320 right |
| `daecore-0.3.16-luna-medium-notes.jsonl` | The same at medium effort: 282 right |
| `daecore-0.3.16-luna-xhigh.jsonl` | Luna at xhigh effort without notes: 318 right |
| `daecore-0.3.16-luna-medium.jsonl` | Luna at medium effort without notes: 290 right |
| `daecore-0.3.16-one-search.jsonl` | One Daecore search with the question itself, without an agent or notes: 239 right |
| `daecore-0.3.16-luna-xhigh-saving.jsonl`, `daecore-0.3.16-luna-medium-saving.jsonl` | What Luna did while it read the recordings and saved its notes |

In the files with questions, each line holds one of them:

| Field | Meaning |
|---|---|
| `question` | Its ID in the benchmark |
| `domain`, `kind`, `wrong_premise` | The benchmark's own groups |
| `right` | Whether the small model's answer was graded as right |
| `seconds` | How long the search took, as the benchmark's program wrote it down |
| `answer_in_evidence` | Only for the 226 questions whose right answer can be looked for as exact words: whether the evidence held it, Luna's explanation included |
| `premise` | Only with Luna and a wrong premise: whether its explanation called the premise wrong, only said that something is missing, or neither. This goes by the wording, so single ones may be sorted wrongly |
| `handed_over` | Only with Luna: the recording and its first and last step, for each piece of evidence |
| `found` | Only without an agent: the recording and the step of each passage. The step is empty when the passage's heading doesn't name one |
| `calls`, `requests`, `tokens` | Only with Luna: its calls to each tool, its requests to the model and the tokens used |
| `first_round` | Only for the four questions that were asked again: what came out the first time |

In the two files about saving, each line holds one part of a recording, in the order in which Luna
read them:

| Field | Meaning |
|---|---|
| `domain`, `recording`, `part` | Which recording it is, and which part of it |
| `characters` | How long the part is |
| `calls`, `refused` | The calls to each of Daecore's tools that went through, and those that Daecore refused |

Corrections also merge and replace notes, so fewer notes remained than were saved: 455 at xhigh and
486 at medium.

In the two runs without notes, the times with Luna are too long, by 4% at medium and by 7% at xhigh,
because the PC's clock ran too fast. The result page shows the corrected averages, 22 and 61 seconds.
The times of the runs with notes are right.

The search without an agent was scored while its index still lay on a hard disk, and `seconds` shows
those times, 1.7 seconds on average. From an SSD, the same 451 searches took 1.4 seconds.

The questions, the answers and the recordings belong to LongMemEval-V2, which is published under the
Apache License 2.0. They are not repeated here, and neither are Luna's conversations and notes,
because they quote them.
