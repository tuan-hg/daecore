# Benchmarks

These pages show how Daecore does on public benchmarks, how each result was measured
and what it means.

No single test can say what a memory is worth. A search can be measured precisely,
because it is known which documents are right, but a good search result helps nobody
until an agent uses it. An agent's finished work does show that use, but when a test is
lost, the reason can be the memory, the model or chance. That is why the benchmarks are
grouped here by what they put to the test. Each kind answers a question that the other
leaves open.

| Benchmark | What is tested | The question it answers | Compared with |
|---|---|---|---|
| [EnterpriseRAG-Bench](enterprise-rag-bench.md) | [Search on its own](#search-on-its-own) | Does one search find the right documents among half a million? | The benchmark's keyword and embedding searches |
| [LongMemEval-V2](longmemeval-v2.md) | [An agent that searches](#an-agent-that-searches) | Can an agent find what another model needs in recordings of earlier work? | The benchmark's own agents and searches |
| [DolphinBench](dolphinbench.md) | [An agent at work](#an-agent-at-work) | Can an agent get a task right when what it needs to know was said months or years ago? | Five other memory setups with the same agent and model |

## Search on its own

These benchmarks leave the agent out. Daecore gets a question, and the score counts how
many of the right documents are among its first results. No agent can make up for a weak
search by asking again, so the score shows how far the first search alone gets.

### EnterpriseRAG-Bench

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), made by Onyx,
asks 500 questions about the chats, emails, tickets and wiki pages of an invented company.
Daecore searches once for each of them, word for word.

It is here for its size. Finding the right document among a few hundred says little about
finding it among 511,962. A search over that many also shows what the work costs in time,
memory and disk space, so the page covers those as well.

**[See the full EnterpriseRAG-Bench breakdown](enterprise-rag-bench.md)**

## An agent that searches

Here an agent looks for evidence with Daecore, and another model has to answer from that evidence
alone. This lies between the other two kinds. The agent can ask again in other words, but it does no
work of its own with what it finds.

### LongMemEval-V2

[LongMemEval-V2](https://github.com/xiaowu0162/LongMemEval-V2) asks 451 questions about recordings of
agents that worked on websites, such as an online shop and a system for company IT.

It is here because earlier work is what an agent most often needs to look up, and because it shows
where Daecore can still improve. With Daecore, an agent was about as accurate as Codex in well under
half the time, while the authors' newest agent did better than both. The page explains where points
were lost, and why it made no difference here that the agent had saved notes beforehand.

**[See the full LongMemEval-V2 breakdown](longmemeval-v2.md)**

## An agent at work

Here an agent has a task to finish, and Daecore is its memory. The score counts finished
work, so it takes in everything between the request and the result, such as whether the
agent thought of looking, what it asked and what it made of the answer. Much of that is up
to the agent and its model, so a fair comparison with another memory needs the same agent
and the same model on both sides.

### DolphinBench

[DolphinBench](https://github.com/mem0ai/dolphinbench), made by Mem0, gives an agent 600
requests from three invented people, together with 13,539 of their old messages. A test
passes only if the agent takes the right action with every detail right.

It is here because it tests the situation that a memory exists for, when a short request
depends on something that was said long ago. The benchmark also publishes results for five
other memory setups with the same agent and model. Daecore's page shows two ways of working,
one in which the agent decides when to search and one in which every request is searched for it.

**[See the full DolphinBench breakdown](dolphinbench.md)**

## How to read the results

Every benchmark here is public and was made by others, who wrote the tests and set what
counts as a right answer. Daecore's runs are self-tested, and its search and its models were
not tuned on any of these benchmarks. The results of other systems are the published ones
and were not measured again.

A score only has a meaning within its own benchmark. One counts documents found and another
counts tasks finished, so a higher percentage in one of them doesn't make it the better
result. The messages and documents are invented too, and your own files can give other
results.

Finding what is already there is also only part of what Daecore does. Agents save a decision
with its reason, correct it later and see when a source has changed. The DolphinBench page
explains [why tests like these don't reach that part](dolphinbench.md#what-the-benchmark-leaves-out).

Each page describes its method and its limits. The
[records behind the results](https://github.com/tuan-hg/daecore/tree/main/benchmarks) are in
the repository, so you can count them again.

## Related pages

- [Evaluation](../evaluation.md): what the measurements of Daecore's two models show.
- [How search works](../architecture/search.md): scope, ranking and fallbacks.
- [Design principles](../design-principles.md): why the agent decides when to search.
