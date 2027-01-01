# LongMemEval-V2: finding evidence in recorded work

An agent that searched with Daecore answered about as many questions right as Codex did, in well
under half the time. AgentRunbook-C v2, the newest agent by the benchmark's authors, did better than
both.

| Agent, all with GPT-5.6 Luna at xhigh effort | Right, of 451 | Time per question |
|---|---:|---:|
| AgentRunbook-C v2, by the benchmark's authors | **75.2%** | **49 s** |
| AgentRunbook-C, by the benchmark's authors | 73.6% | 102 s |
| Codex, run by the benchmark's authors | 73.4% | 156 s |
| **Daecore** | **71.0%** | **59 s** |

By the rule set before the runs, only a gap above about 6 points counts, because smaller ones can be
chance. None of these gaps reaches it. Still, all three of the other agents scored higher, so Daecore
is probably a little behind on accuracy. Its strength here is speed.

The times were not measured under equal conditions. Daecore ran on one desktop PC and reached the
model through a ChatGPT subscription, which is slower than OpenAI's paid API.
[What that means for the times](#where-the-time-goes) is explained below.

These runs used Daecore 0.3.16, which was not tuned on LongMemEval-V2. They are self-tested and are
not part of the official leaderboard.

**On this page:** [The test](#what-the-benchmark-asks) · [Results](#results) · [Why notes didn't help](#why-saving-notes-first-didnt-raise-the-score) · [Lost points](#where-points-were-lost) · [Time](#where-the-time-goes) · [Beyond the test](#what-these-runs-leave-out) · [Method](#how-it-was-measured) · [Limits](#limits) · [Records](#check-it-yourself)

## What the benchmark asks

[LongMemEval-V2](https://github.com/xiaowu0162/LongMemEval-V2) tests whether a memory helps an
agent to know its workplace. It holds recordings of agents that worked on websites, such as an
online shop, a forum and ServiceNow, a system for company IT. Each recording lists the steps of one
task, with the page as text, a screenshot and what the agent did next. A question can draw on 100
recordings, about 25 million tokens of text.

The memory doesn't answer. It hands over evidence, and a small model that is the same for everyone,
Qwen3.5-9B, answers from that evidence alone. The score therefore depends on three steps:

1. **Finding** the right steps in the recordings.
2. **Handing over** what matters, with a short explanation.
3. **Reading** it correctly, which is up to the small model.

The questions ask for facts, for changes on a page, for procedures and for known pitfalls. A
special kind, 128 of the 451, rests on something that isn't true. An invented example is *"Which
color do you pick in the Priority menu?"* about a form without such a menu. Only an answer that
names the mistake counts.

Daecore ran in two ways. In the first, GPT-5.6 Luna read every recording before the questions came
and saved what it had learned in Daecore. This page calls these saved memories *notes*, as the
benchmark's authors call theirs. Luna then answered with the notes and the recordings. In the second
way, it had only the recordings. The runs with notes were added after the others had been scored. They
are Daecore's main results, because saving is part of how Daecore is used, and that was decided before
they had a score of their own.

## Results

### With an agent, at medium effort

The table at the top shows xhigh effort. This is the same comparison with the same model at medium.

| Agent, all with GPT-5.6 Luna at medium effort | Right, of 451 | Time per question |
|---|---:|---:|
| AgentRunbook-C | **68.3%** | 63 s |
| AgentRunbook-C v2 | 66.5% | 25 s |
| Codex | 65.0% | 99 s |
| **Daecore** | **62.5%** | **21 s** |

The gaps are again too small to count, and again all three of the other agents scored higher. Daecore
took about a fifth of Codex's time here, and a little over a third of it at xhigh. The authors'
numbers come from [their article](https://xiaowu0162.github.io/longmemeval-v2/agentrunbook-c-v2/).

More thinking helps. From medium to xhigh, Daecore gained 8.4 points, with a 95% interval from 4.7 to
12.2.

### Accuracy and speed together

The leaderboard ranks systems by accuracy and speed in one number, which says how much a system adds
to four of the authors' own. This table applies the benchmark's published calculation to the medium
and the xhigh run of each agent.

| Agent, medium and xhigh with GPT-5.6 Luna | Gain |
|---|---:|
| AgentRunbook-C v2 | **3.66** |
| **Daecore** | **2.50** |
| AgentRunbook-C | 1.06 |
| Codex | 0.11 |

Daecore comes second because it is fast for its accuracy. The number depends on
[times that were measured on different devices](#limits), so it shows the order better than the exact
distance.

### One search, without an agent

Here each system searched once with the question itself, and no agent looked further. Daecore's first
20 passages went to the small model. It had no notes in this run.

| One search | Prepared by a language model beforehand | Right, of 451 | Time per question |
|---|---|---:|---:|
| Perpetual Recall V3 | Notes, and a model picks the evidence | 53.2% | 2.0 s |
| **Daecore** | **Nothing** | **53.0%** | **1.4 s** |
| Vector search with notes, by the authors | Notes | 51.0% | 0.2 s |
| Vector search, by the authors | Nothing | 42.8% | 0.1 s |
| Mem0, [run by Hatchery](https://huggingface.co/datasets/clavia-labs/agent-memory-benchmarks) | Memories | 41.5% | 6.4 s |

Daecore is level with the best entry and with the search that had notes, although no language model
had prepared anything for it. It is 10.2 points ahead of the other search without preparation. Each
system was run by different people with a setup of their own, so the table compares whole systems and
not only their search.

### By kind of question

| Kind | Questions | One search | Luna at medium, with notes | Luna at xhigh, with notes |
|---|---:|---:|---:|---:|
| Facts | 134 | 66.4% | 80.6% | 88.8% |
| Changes | 86 | 72.1% | 83.7% | 84.9% |
| Procedures | 74 | 56.8% | 78.4% | 82.4% |
| Pitfalls | 29 | 20.7% | 55.2% | 51.7% |
| **These together** | **323** | **61.6%** | **78.6%** | **83.0%** |
| **Wrong premise** | **128** | **31.2%** | **21.9%** | **40.6%** |

## Why saving notes first didn't raise the score

The notes made no measurable difference. Both comparisons go question by question, with the same
model and the same recordings.

| Daecore with GPT-5.6 Luna | Without notes | With notes | Difference | 95% interval |
|---|---:|---:|---:|---:|
| Medium effort | 64.3% in 22 s | 62.5% in 21 s | −1.8 points | −5.5 to +1.8 |
| Xhigh effort | 70.5% in 61 s | 71.0% in 59 s | +0.4 points | −2.7 to +3.5 |

### The agent had already found the answers

For 226 questions, the right answer can be looked for as exact words in the evidence that was handed
over, which includes Luna's explanation. This shows how often it was there.

| Who searched | Answer in the evidence, without notes | Answer in the evidence, with notes |
|---|---:|---:|
| Luna at medium | 216 of 226 | 208 of 226 |
| Luna at xhigh | 214 of 226 | 216 of 226 |

Without a single note, Luna found the answer about 95% of the time. A note could hardly add to that,
because it retells something that is also in the recordings, and Luna could search all of them for as
long as it wanted.

Two more things kept the notes from helping:

- **They hold what helps at work, and the questions ask for details.** Luna was asked to save what
  would help in later sessions, and was not told about the questions. It wrote down, for example,
  which controls a list has and how to check that something was saved. Most questions ask for one
  fact or one change on one page, and only 29 of the 451 ask about a pitfall.
- **They rarely say what doesn't exist.** More than half of the lost points are questions with
  [a wrong premise](#wrong-premises-went-unnoticed), such as one about a menu that isn't there. By
  their wording, only about 15 of the 455 notes at xhigh say that something is missing.

### The authors' notes helped a search that can't look twice

The authors also let a model write notes about each recording, and report a gain of 8.2 points from
them. That gain belongs to their vector search, which searches once. Their systems that can look
further gained next to nothing, just like Daecore's agent. These are their results from [Table 2 of
the paper](https://arxiv.org/abs/2605.12493), on the same 451 questions.

| The authors' system | How it searches | Prepared material | Without it | With it | Difference |
|---|---|---|---:|---:|---:|
| Vector search | Once | Notes | 42.8% | 51.0% | **+8.2 points** |
| AgentRunbook-R | A model plans several searches | Notes | 57.9% | 58.6% | +0.7 points |
| AgentRunbook-C | An agent searches until it is done | Summaries of the recordings | 74.7% | 74.9% | +0.2 points |

The likely reason is how much a single search leaves out. Daecore's own single search brought the
answer for only 141 of the 226 questions above, against 214 with an agent. A search that stops there
has a lot to gain from a note that sums up a whole recording. An agent that can ask again finds most
of it by itself.

The authors' notes also fit the questions better. Their instruction asks by name for pitfalls, for the
options in a menu and for functions that don't exist. Luna got no such hint, because it was meant to
save as an agent does in ordinary work.

With more to search, notes may matter more. In the benchmark's larger tier, with about 500 recordings
for each question, the authors' notes raised AgentRunbook-R from 49.9% to 57.0%. Daecore was not
tested there.

### Why saving still matters in daily use

In this test, every recording stayed searchable, so each note had a full original behind it. Daily
work is different. Daecore [doesn't read conversation logs](../architecture/memory.md), so what an
agent found out in a session and didn't save or write down can't be found later. There, a note is
often the only copy. This benchmark doesn't test that case.

### More thinking changed how Luna kept its notes

Luna worked through the same recordings at both efforts, with the same instruction. At xhigh, it
checked and maintained its notes much more.

| While Luna read the recordings | Medium effort | Xhigh effort |
|---|---:|---:|
| New notes saved | 617 | 653 |
| Notes corrected | 149 | 247 |
| Additions to existing notes | 6 | 102 |
| Searches for what was already known | 50 | 659 |
| Parts of the recordings that led to no new note, of 413 | 6 | 67 |
| **Notes at the end** | **486** | **455** |

At medium, Luna saved something from almost every part and seldom looked at what it already had. At
xhigh, it looked first, corrected more and ended with fewer notes, although it had saved more.

This kind of upkeep is meant for memory that grows with the work. In daily use, notes build up over
weeks, and each session can start from what earlier ones left. Things change along the way, so a note
that was right last month can mislead an agent today. Correcting it when the change is noticed keeps
the next session from acting on the old version, and adding to an existing note keeps one subject in
one place.

The benchmark has no step at which that could show. Luna read all the recordings first, and every
question came after the last one. Nothing was asked along the way, while the notes were still changing,
and no later work depended on them. So these runs can't say how much such upkeep is worth over time.
What they show is how one model behaved in one pass at each effort, without a measurable gain in this
score.

## Where points were lost

Of the 131 questions that the main run got wrong, 76 have a wrong premise. That is where most of the
loss is. The authors don't publish how their agents did on each kind of question with Luna, so where
exactly they are ahead isn't known. If AgentRunbook-C v2 did no better than Daecore on the other
questions, it must have got about 55% of the wrong premises right, against 40.6% here.

### Finding the evidence was not the problem

The benchmark's authors also tested how far the small model gets when people pick the evidence for
it. This is the result for the 323 questions without a wrong premise ([Figure 4 of the
paper](https://arxiv.org/abs/2605.12493)).

| Who chose the evidence | Right, of 323 |
|---|---:|
| Luna at xhigh with Daecore | 83.0% |
| The authors, by hand, together with notes | 82.5% |

On these questions, the small model did as well with Daecore's evidence as with hand-picked evidence.
The two tests are not identical, because Luna may name the likely answer in its explanation, as the
benchmark asks.

### Wrong premises went unnoticed

Luna was asked to say so when the evidence contradicts a question. When it did, the small model
almost always got the point. Mostly, it didn't.

| What Luna's explanation said, for the 128 wrong premises | Questions | Right |
|---|---:|---:|
| The premise is wrong | 39 | 95% |
| Something is missing, without calling the premise wrong | 25 | 32% |
| Neither | 64 | 11% |

A likely reason lies in how search works. A search returns what fits best, so there is always
something similar to find, and nothing in the reply says that the exact thing doesn't exist. To be
sure that a menu is missing, an agent has to look at the whole page or at every place where it could
be. Procedures show it most. Luna got 82.4% of the ordinary ones right, but only 5 of the 32 with a
wrong premise. This is an explanation that fits the numbers, and these runs don't prove it.

### The authors' agents are built for this benchmark

AgentRunbook-C was written by the authors of LongMemEval-V2 for recordings like these. Daecore is a
general memory, and its agent worked with the tools and instructions that every connected app gets.

| What the agent starts with | AgentRunbook-C and its v2 | Daecore in these runs |
|---|---|---|
| Overview | Two ready-made summaries of every recording | The results of one search with the question |
| Way of working | Steps written for the benchmark's kinds of questions, such as lookups, comparisons and procedures | Daecore's everyday instructions, the benchmark's rules for evidence and two hints about the files |
| Wrong premises | The written steps tell the agent to look for them | One sentence asks the agent to name them |
| Helper | A script that shows a recording or one of its steps | Daecore's own tools for reading |

The authors measured what the written way of working is worth. Without it, AgentRunbook-C fell from
74.9% to 70.1% with GPT-5.4 mini. The paper also says that the instruction for Codex was tuned by
hand, so that Codex would not look weaker than it is, and it names no separate questions for
development. How much that helped can't be told from outside. Preparing an agent well is a fair part
of this benchmark, and nothing suggests that the published scores are wrong.

## Where the time goes

Nearly all of the time is the model's. Daecore itself needed one to two seconds for all the calls of
a question together.

| One question, on average | Medium effort | Xhigh effort |
|---|---:|---:|
| Waiting for Luna | 18.9 s | 55.2 s |
| Daecore's own work | 0.9 s | 2.0 s |
| Everything else | 1.5 s | 1.7 s |
| **Together** | **21.3 s** | **58.9 s** |

### The subscription made Daecore's times longer

Luna ran through a ChatGPT subscription here, because that saved the cost of the paid API. It is also
slower. In 50,000 earlier requests to the same model, the subscription wrote 56 tokens a second and
the API 108, and an agent spends most of its time on thinking and writing.

| One question, on average | Medium effort | Xhigh effort |
|---|---:|---:|
| Measured through the subscription | 21 s | 59 s |
| Calculated for the paid API | about 15 s | about 39 s |

The second row only replaces the writing speed. **It is a calculation and not a measurement,** so no
comparison on this page uses it. The [published
code](https://github.com/xiaowu0162/LongMemEval-V2/blob/main/memory_modules/agentrunbook_c_v2.py) of
AgentRunbook-C v2 calls OpenAI's API, but the authors don't say which service their runs with Luna
used. Every reply in Daecore's runs was checked to come from the same model at the same effort, so the
subscription doesn't affect the score.

### The hardware matters only for the single search

Daecore's own models ran on a desktop graphics card, an NVIDIA RTX 3060 Ti with 8 GB. With an agent,
that hardly counts, because a faster card could save at most the one or two seconds of Daecore's own
work.

[The single search](#one-search-without-an-agent) is different. Its 1.4 seconds are nearly all
Daecore's own work, so they depend on the device. The authors ran the models of their own searches on
a server with NVIDIA A100 cards, which are made for data centers, so their 0.1 and 0.2 seconds can't
be compared directly with Daecore's time.

### What it would cost

At the API's list prices, Luna's work on all 451 questions would have cost $4 at medium and $10 at
xhigh. Writing the notes beforehand would have cost another $15 and $22. As in the benchmark's other
results, that preparation is not part of the time per question.

## What these runs leave out

The runs with notes use more of Daecore than a search alone does, because an agent saved, corrected
and then used what it had learned. Much of daily use is still missing.

| In daily use | In these runs |
|---|---|
| An agent saves what it learns while it works | Luna read finished recordings of other agents' work |
| A lesson from one task helps with the next | Luna couldn't save anything while it answered, and each question was a new conversation |
| What is found to be wrong gets corrected | Possible while reading the recordings, and not while answering |
| Memory builds up over weeks, and is used and changed at every step | All notes were written first, and the questions came once at the end |
| The agent that searches also does the work | Another, smaller model answered from what Luna handed over |
| What nobody saved or wrote down can't be found later | Every recording stayed there to be searched |

In the xhigh run, Luna called Daecore 11.5 times for a question.

| Tool | What the agent gets from it | Calls at medium | Calls at xhigh |
|---|---|---:|---:|
| [`browse`](../reference/mcp-tools.md#browse) | Every passage that holds given words, or all steps of one recording | 1,321 | 3,201 |
| [`inspect`](../reference/mcp-tools.md#inspect) | One result in full | 410 | 1,413 |
| [`recall`](../reference/mcp-tools.md#recall) | The most relevant passages for a question | 255 | 513 |
| `fetch_stats` and `health` | Counts, and whether Daecore works | 1 | 39 |
| A screenshot, through the test program | What a page looks like | 37 | 193 |

The search with the question itself, which every conversation starts with, is not in the table.

## How it was measured

- **Daecore:** version 0.3.16 in a Linux container on Windows 11, from December 30, 2026 to January 1,
  2027. The 200 recordings became 60,042 passages.
- **Questions:** the benchmark's small tier, 240 about the shop and the forum and 211 about
  ServiceNow, each group with its own 100 recordings.
- **Notes:** before the questions, Luna read all recordings in 413 parts and saved what it chose with
  Daecore's tools. Each run used the notes that were saved at its own effort. The instruction was
  written before the first score, and nobody read the notes before both runs were finished.
- **Agent:** GPT-5.6 Luna with Daecore's tools for reading, up to 30 requests for a question and
  four questions at a time.
- **Small model:** Qwen3.5-9B through OpenRouter, always at the same provider and with the benchmark's
  settings.
- **Grading:** the benchmark's own program, unchanged, with GPT-5.2 for the answers that need
  judgment.
- **Hardware:** one desktop PC with an NVIDIA RTX 3060 Ti (8 GB) for Daecore's models, an Intel Core
  i7-12700F, 16 GB of memory and the index on an SSD.
- **Connection:** Luna through a ChatGPT subscription. Waits at its usage limit are not part of any time.
- **Rules fixed before the scores:** the comparisons, the 6 points, which runs count as the main ones,
  and that each run happens once and counts whatever comes out.

In the medium run without notes, four questions were asked again, because the test program had refused
evidence that the benchmark accepts. That was decided before any score was read. Without the second
try, the run stands at 63.9%.

## Limits

- **Only totals exist for the authors' agents.** A comparison question by question would show gaps
  of about 4 points instead of 6.
- **Times come from [different devices and connections](#where-the-time-goes).** A factor of two or
  more, as against Codex, is unlikely to come from that alone, but small differences in time mean
  nothing here.
- **One run each.** How far a second run would move these scores was not measured.
- **The small model ran in different places.** The authors used their own server, Hatchery and Daecore's
  runs used hosted ones, and the settings were not the same everywhere.
- **Newer models score higher.** Hatchery published 74% to 80% for agents with GPT-6 and GPT-6.1 models
  that searched the recordings directly. This page compares agents only when they use the same model.

## Check it yourself

The [benchmark folder](https://github.com/tuan-hg/daecore/tree/main/benchmarks/longmemeval-v2)
shows for each question of all five runs whether the answer was right, how long the search took,
which steps were handed over and which tools the agent called. It also lists what Luna did with each
part of the recordings while it saved its notes. One script recounts the scores and intervals of
Daecore's runs from it in a few seconds. For the two runs without notes it shows longer times than
this page, and the folder's README explains why.

## Related pages

- [EnterpriseRAG-Bench](enterprise-rag-bench.md): one search among half a million documents.
- [DolphinBench](dolphinbench.md): an agent's work with years of messages.
- [How search works](../architecture/search.md): scope, ranking and fallbacks.
- [Evaluation](../evaluation.md): what the measurements show and how to read them.
