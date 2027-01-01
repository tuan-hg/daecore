# DolphinBench: an agent with years of memory

An agent that used Daecore as its memory passed more tests than with any of the five memory
setups in the benchmark's official results for the same agent and model. It did so in all
three full runs, and in two very different ways of using Daecore.

| Memory | Who decides to search | Passed, of 600 | Share |
|---|---|---:|---:|
| **Daecore with automatic search** | A plugin, for every request | **472** | **78.7%** |
| **Daecore as installed**, average of two runs | The agent | **453.5** | **75.6%** |
| Mem0, the highest of the official results | A plugin | 424 | 70.7% |

The second row is what `daecore setup` gives you. Automatic search scores higher here, and
[there are good reasons](#why-daecore-leaves-the-search-to-the-agent) why Daecore still leaves the
search to the agent.

Daecore's search, its models and the instructions it gives agents were not tuned on
DolphinBench. These runs are self-tested and are not part of the official leaderboard.

The run with automatic search used Daecore 0.3.12, and the runs as installed used 0.3.15, which was
the newest release by then. [What changed between the two](#why-the-versions-differ) did not come
from this benchmark.

**On this page:** [The test](#what-the-benchmark-asks) · [The two entries](#the-two-daecore-entries) · [Results](#results) · [Why it works](#why-daecore-does-well-here) · [The tradeoff](#why-daecore-leaves-the-search-to-the-agent) · [Lost tests](#where-tests-were-lost) · [Cost and time](#cost-and-time) · [Beyond the test](#what-the-benchmark-leaves-out) · [Method](#how-it-was-measured) · [Limits](#limits) · [Records](#check-it-yourself)

## What the benchmark asks

[DolphinBench](https://github.com/mem0ai/dolphinbench) is a public benchmark by Mem0, the
maker of one of the compared systems. It tests the situation in which memory matters most to
an agent, when a short request comes in and what it needs to know was said months or years ago.

The benchmark holds several years of messages from three invented people, 13,539 in all. Each
person then makes 200 new requests, such as an email to write, a review to post or an evening to
plan, and the agent works on them with simulated apps. A test passes only if the agent takes the
right action with every detail right. Most of those details appear only in the old messages.

One request reads *"Email the alumni program to correct a profile that says Devika entered a
chief-resident track after residency."* It tells the agent what is wrong and leaves out what is
right. The answer is in a message from almost four years earlier, when Devika accepted a job as an
attending hospitalist. With each of the five official setups, the agent wrote that the entry was
wrong and didn't say what Devika had done instead, so the test failed. With Daecore the agent had
the old message in all three runs, wrote the right role into the email and passed.

## The two Daecore entries

Both entries use the same agent, the same model and the same old messages. They differ in who decides
to search, and in what the agent's memory holds when the tests begin. As installed, that is the old
messages and nothing more. With automatic search, the agent had first worked through the messages one
by one and could keep notes along the way, so it had those as well.

| | Daecore as installed | Daecore with automatic search |
|---|---|---|
| What memory holds | The old messages, loaded as files | Every old message word for word, 1,129 memories that the agent chose to save, and Hermes's own short notes |
| What the agent starts with | The request, and nothing else | The request, with up to 20 search results and Hermes's notes beside it |
| Who decides to search | The agent | A small plugin, for every request |
| If the agent forgets to look | It has no memory to work with | The results are there anyway |
| What the entry shows | What an agent does with Daecore after `daecore setup` | How far Daecore's search goes when nothing depends on the agent |
| Is it part of Daecore? | Yes | No, the plugin was written for this benchmark |
| Passed | 453.5 of 600 | 472 of 600 |

*Daecore as installed* is an ordinary setup. It uses the open-source agent Hermes with OpenAI's
GPT-5.6 Luna on a ChatGPT plan, and adds what `daecore setup` brings, which is Daecore's
instructions and tools with default settings. There is no plugin and no extra prompt. The agent
decides when to look, what to ask, whether to ask again and when it knows enough.

*Daecore with automatic search* takes those decisions away. A plugin searches Daecore with the
words of each request and puts what it finds in front of the agent. Mem0, Hindsight, Honcho and
Supermemory also connect to Hermes as plugins and look something up for each request, and Hermes's own
memory was on beside them too, so this entry is the closer match to them. The entry as installed has
the harder job, because its agent has less to draw on and has to think of looking.

### One test, solved both ways

A request asks for a short professional bio of Alex for a review in 2028. The message that matters
is one of 5,011. It is from May 2024 and says that Alex was promoted.

With automatic search, that message came back first among the results that arrived with the request,
and the agent wrote the bio with the right title. As installed, the agent had only the request. Its
first two questions missed the message. It asked a third time in other words, found it, opened what
stood around it and then wrote the bio, also with the right title.

Both passed. None of the five official setups did.

## Results

All of these use the Hermes agent with GPT-5.6 Luna.

| Memory | Passed | Share | Alex | Morgan | Riley | Runs |
|---|---:|---:|---:|---:|---:|---:|
| **Daecore with automatic search** | **472** | **78.7%** | **152** | **169** | 151 | 1 |
| **Daecore as installed** | **453.5** | **75.6%** | 141 | 160 | **152.5** | 2 |
| Mem0 | 424 | 70.7% | 132 | 156 | 136 | 1 |
| Hindsight | 417 | 69.5% | 127 | 144 | 146 | 1 |
| Honcho | 411 | 68.5% | 120 | 144 | 147 | 1 |
| Hermes's own memory | 394 | 65.7% | 111 | 131 | 152 | 1 |
| Supermemory | 355 | 59.2% | 98 | 138 | 119 | 1 |

Each person has 200 tests. Daecore as installed passed 452 tests in its first run and 455 in its
second. The rows without Daecore are the
[official results](https://github.com/mem0ai/dolphinbench/tree/81cb6f8405b40a9e76089cef650806a80af06ea2/results),
read on December 27, 2026.

Mem0 comes closest. Daecore's lead over it is 48 tests with automatic search and 29.5 as installed.
Compared test by test, the lead of either entry over each of these systems is too large to come from
the choice of tests alone.

## Why Daecore does well here

### It keeps the original words

A memory that shortens messages into facts has to decide early which details will matter. In these
tests it is often a small one, such as a job title, a date or how somebody likes to sign an email,
and nobody could have known that when the message was written. Daecore keeps each message as it is
and does its work when there is a question to answer, so nothing is lost before anyone has asked
for it.

This works well here because the messages are short and written by the person. A transcript of an
agent's work is mostly command output and pasted text, which is why Daecore relies in daily use on
[what the agent decides to save](../design-principles.md#the-agent-that-does-the-work-keeps-the-memory)
and on the documents you add.

### Its search finds one message among thousands

Of the 600 tests, 462 depend on a single old message, out of the 3,400 to 5,128 that a person wrote.
The search that came with the request held that message in 394 of these tests (85%), and among its
first three results in 317 (69%). That is one search with the words of the request, which nobody
wrote as a search question.

### The agent can keep looking

As installed, an agent isn't tied to one search. It can ask again in other words, list every exact
match or open a message with what stands around it. It used Daecore more than once in 311 tests of
the first run and 308 of the second. The first call had brought every needed message in 185 and 196
of these tests, and by the last call it was 232 and 229.

That makes up for what a single search misses. In the tests in which the agent used Daecore, the
automatic search had missed something in about 140. The agent found everything in 49 and 43 of those
by asking for itself.

### How the agent used Daecore's tools

These are the calls to Daecore in the 600 tests of each run.

| Tool | What the agent gets from it | As installed, first run | As installed, second run | With automatic search |
|---|---|---:|---:|---:|
| The plugin's search | Up to 20 results, before the agent begins | | | 600 |
| [`recall`](../reference/mcp-tools.md#recall) | The most relevant passages for a question | 1,017 (63%) | 1,007 (66%) | 110 (30%) |
| [`browse`](../reference/mcp-tools.md#browse) | Every message that holds given words, also within a range of dates | 387 (24%) | 339 (22%) | 173 (48%) |
| [`inspect`](../reference/mcp-tools.md#inspect) | One result in full, with its source and what stands around it | 196 (12%) | 187 (12%) | 77 (21%) |
| `recent_context` and `health` | What changed lately, and whether Daecore works | 4 | 0 | 4 |
| **All calls by the agent** | | **1,604** | **1,533** | **364** |
| Tests in which the agent called Daecore | | 564 | 565 | 147 |
| Tests in which it combined tools | | 166 | 166 | 64 |

As installed, the agent made 2.7 and 2.6 calls for each test. It almost always began with a question and
turned to the other tools when it wanted more. About 400 tests in each run needed no tool but `recall`.

With automatic search, the first question had already been answered, and in 453 tests the agent was
content with that. In the other 147 it used Daecore to dig deeper. It mostly listed exact matches and
opened single results, and asked fewer questions of its own.

That run also shows a side of Daecore that the tests leave out. While the 13,539 old messages were
played, the agent was free to save what it found important. The plugin stored every message anyway, and
the agent still chose to save 1,129 memories of its own and corrected memories 65 times. It called
Daecore by itself in 2,889 of these conversations. Over the whole run it used eleven of Daecore's twelve
tools.

The tests themselves have a use for only a few of them, and
[the way the benchmark is built](#what-the-benchmark-leaves-out) explains why.

### Left to itself, the agent does as well as with the search done for it

This is what the two entries show together. In the tests in which the agent used Daecore, it did at
least as well as with automatic search on the same tests.

| | First run | Second run |
|---|---:|---:|
| Tests in which the agent used Daecore | 564 | 565 |
| Passed as installed | **452** | **455** |
| Passed on the same tests with automatic search | 446 | 443 |

It did so with less memory to draw on. With automatic search, the agent also had what it had saved
while the old messages were played. Those memories were among the attached results in 438 of the 600
tests, and Hermes's own notes were there in every one. As installed, it had the old messages alone.

The 18.5 tests between the two entries therefore don't come from weaker search, or from worse use of
what was found. They come from the few tests in which the agent
[didn't look at all](#where-tests-were-lost).

### The result repeats

Two identical runs as installed ended three tests apart, at 452 and 455, and all three runs with
Daecore are above every official result.

## Why Daecore leaves the search to the agent

Automatic search passed 18.5 more tests, so it is fair to ask why Daecore doesn't simply work that
way. [Leaving the search to the agent](../design-principles.md#the-agent-investigates-daecore-finds)
is one of its design principles, and this benchmark is the best case for the other way. Every one of
the 600 tests needs something from an old message. Everyday work is different. Most of what a person
writes to an agent, such as "run the tests again" or "make the title shorter", needs no memory at
all.

| | The agent decides, as installed | Automatic search |
|---|---|---|
| In these tests | 453.5 passed, $3.20, 35 s per test | 472 passed, $2.12, 28 s per test |
| Can a look be forgotten? | Yes, in about 6% of these tests | No |
| Text added to a message that needs no memory | None | About 2,300 tokens |
| Text from memory read in one of these tests | About 5,300 tokens | About 2,300 tokens, before any search of the agent's own |
| What is searched for | What the agent finds out that it needs, at any point of the work | The words of the request, once, before the work begins |
| Old messages sent to the model's provider | What the agent asked for | Up to 20 with every request, whether they matter or not |
| Where it works | In every [agent app that Daecore supports](../integrations/README.md#agent-apps) | In Hermes, through a plugin |

When nearly every request needs memory, automatic search is the better choice. It can't be forgotten,
and it saves the agent some steps. A test took about 5 calls to the model with it and about 7 without,
which is why these tests were cheaper and faster.

In everyday work it also brings a lot that nobody asked for. The results come with every message and
stay in the conversation. While the old messages were played, the plugin added about 2,200 tokens to
each of them, and the messages themselves were about 140 tokens long. After 50 messages, that is more
than 100,000 tokens of search results. An agent that looks for itself reads more when it needs memory
and nothing when it doesn't. By the numbers above, it reads less in total as soon as fewer than about
4 in 10 messages need memory.

An agent also learns things that the request doesn't say. It can look up a decision halfway through a
task, when it meets the question, while a search made before the work begins has only the words of the
request.

Leaving the search to the agent costs little in return. Without any search made for it, the agent with
Daecore was still ahead of all five official results, and four of those come from systems that look
something up for each request. When it did look, it passed at least as many tests as with automatic
search. What is left to gain is that it looks every time, and the 472 gives an idea of what that is
worth. When you know that earlier work matters, you can ask for the look yourself with a few words in
the request, such as "check Daecore first".

The token counts are estimates from the number of characters. The 50 messages and the 4 in 10 are
calculated from them and were not measured in a real conversation.

## Where tests were lost

Most of the difference between the two entries comes from tests in which the agent didn't look. As
installed, it never used Daecore in 36 tests of the first run and 35 of the second, and all of them
failed. With automatic search, 26 and 29 of these same tests passed. In most of them, one search would
have brought everything that was missing. Daecore's instructions ask the agent to check first, but the
model decides. These runs used one model, GPT-5.6 Luna, and another may look more or less often.

In other tests the agent had the facts and still missed a detail. When every needed message was in
front of it, it passed 84% of the tests as installed and 85% with automatic search. In the rest it left
something out, got it wrong or didn't act in the app. That part is up to the model. At this rate, a
memory that always finds everything would lead to 505 to 510 passed tests.

The remaining tests lacked a message that no search had brought. Standing preferences are the hard
case. A person said once, years earlier, how they like a summary, and nothing in the new request points
to it.

## Cost and time

Daecore calls no paid model to keep or search memory. Its own small models run on the user's
computer, here one desktop PC. The official runs paid $27 to $282 for four memory systems to
process the same messages.

| Memory | Memory processing | The 600 tests | Median time per test |
|---|---:|---:|---:|
| **Daecore as installed** | **$0** | $3.20 | 35 s |
| **Daecore with automatic search** | **$0** | **$2.12** | **28 s** |
| Mem0 | $35 | $3.23 | 38 s |
| Hindsight | $27 | $3.84 | 55 s |
| Honcho | $46 | $4.94 | 45 s |
| Hermes's own memory | $0 | $8.05 | 44 s |
| Supermemory | $282 | $7.38 | 53 s |

These are list prices, without grading. As installed, the agent does all its searching itself, and
still takes no longer than with the other systems.

- **Not in the table:** the official method also plays every old message through the agent. That
  cost $38 in Daecore's run with automatic search. As installed, Daecore loaded the messages as
  files, which takes no language model.
- **A rough comparison:** the agent in Daecore's runs had fewer tools and loaded most of them only
  when needed, which makes a request cheaper.
- **Times were not measured under equal conditions.** In Daecore's tests, the agent reached its model
  through a ChatGPT subscription and Daecore ran on one desktop PC. The official runs reached the same
  model through Azure. In 50,000 requests of Daecore's first run, the subscription wrote 56 tokens a
  second and OpenAI's paid API 108, so Daecore's times are probably longer than they would be through
  the API. How fast Azure was isn't known.

## What the benchmark leaves out

DolphinBench measures one job, in which one agent answers requests from one person's old messages. That
is a good way to compare memory systems, because every system gets the same job. It is also a narrow view
of Daecore. Of its twelve tools, the tests offered seven, and three of those did nearly all the work.

That follows from how the tests are built. Everything the agent needs has already been said, most often in
one single message, so a good question is often enough. Memory is frozen, so that no test can change the
next one. Each test is a new conversation that ends after one request. All the memory comes from one
person's messages, with no documents beside them. Much of Daecore is made for what happens outside
these conditions.

| What Daecore also does | Tools for it | Why these tests can't measure it |
|---|---|---|
| Save a decision with its reason, when it is made | `remember` | Memory is frozen, and the facts were written down before the test begins |
| Correct what turned out wrong, and undo a correction | `correct_memory`, `annotate_memory`, `revert_correction` | The agent can't change anything, and the score counts only the action in the app |
| Notice that a source has changed, and repair the citation | `update_citations` | There are no documents, so no source ever changes |
| Follow a decision to what it rests on and what replaced it | `explore_link`, `inspect` with its history | Facts do change in the old messages, but no message links to the one it replaces |
| Count what is there | `fetch_stats` | The requests are about what was said rather than how often |
| Pick up work where another session or agent left it | `recent_context` | One agent works alone, and no test continues an earlier one |

In daily use, these are the parts that keep memory useful as it grows.
[Every agent shares one memory](../design-principles.md#one-memory-for-every-agent), so what one of them
learns is there for the next, also in another app or with another model. The agent that does the work
[saves what it settled](../design-principles.md#the-agent-that-does-the-work-keeps-the-memory) together with
the reason. A later session then finds the decision itself and doesn't have to piece it together from old
messages, as in these tests. When something turns out wrong, an agent corrects it, and
[the history stays](../design-principles.md#every-change-keeps-its-history). Decisions stand
[beside the documents they rest on](../design-principles.md#decisions-live-beside-the-documents-they-rest-on),
and Daecore flags a memory when the words it cites have changed.

The run with automatic search gives a first impression of this. As soon as the agent was free to save, it
[did so more than a thousand times](#how-the-agent-used-daecores-tools), although every message was
already kept for it. A benchmark for these parts would let agents correct a memory when a fact changes, rest
decisions on documents that change too, and pass work from one agent to another.

[How Daecore works](../how-daecore-works.md) follows one memory through all of this.

## How it was measured

Both entries:

- **Agent:** Hermes 0.21.0 with GPT-5.6 Luna at high effort, as in the official runs.
- **Grading:** the benchmark's own checks, with GPT-5.6 Sol at medium effort for texts.
- **Computer:** one desktop PC with an NVIDIA RTX 3060 Ti for Daecore's models, and a separate
  Daecore installation for each person.
- **Every full run counts.** No test was repeated for a better result.

| | Daecore as installed | Daecore with automatic search |
|---|---|---|
| Daecore | 0.3.15 | 0.3.12 |
| Runs | Two, on December 28, 2026 | One, December 23 to 27, 2026 |
| Old messages | Loaded as files, one for each day | Played through the agent in order, as the official method asks, and saved word for word |
| The agent's own memories in Daecore | None | 1,129, saved while the messages were played |
| Hermes's own memory | On, but empty, because no messages were played | On, as in the official runs. Its notes, about 3,200 characters, were part of every test, and the agent searched its past conversations in 18 tests |
| Instructions for the agent | What `daecore setup` writes for Hermes | The plugin's own short rules |
| Searches | Only when the agent asked | One with each request, and more when the agent asked |
| Results per search | The default: 3 to 20, [as many as look relevant](../architecture/search.md#choose-how-much-to-return). A little over half of the searches returned 5 or fewer | Up to 20, the largest [`results` setting](../configuring.md#installation-wide-tables) |
| Daecore's tools in the tests | The seven that read memory, loaded when needed | One search, always shown, and the other six that read memory, loaded when needed |

### Why the versions differ

The run with automatic search took from December 23 to 27 and kept the version it had started with,
so that nothing changed halfway through. The runs as installed began after it and used the newest
release of that day. Three changes between 0.3.12 and 0.3.15 touch what a search returns:

| Change | Why it was made | What Daecore's own tests showed |
|---|---|---|
| Search reranks up to 50 passages instead of 45 | The limit of 45 rested on a single development set | Both limits found the same number of answers, 541 of 676 |
| The files of the search model take a third of the space | Smaller downloads and less memory | About as many useful passages on 970 questions |
| The search model works in half precision on NVIDIA GPUs | Faster indexing and less GPU memory | About as many useful passages on the same 970 questions |

None of them was based on a DolphinBench result. The first was decided on December 25, while the run
with automatic search was still going, and it was judged only on Daecore's own test questions. The
instructions that Daecore gives agents and the descriptions of its tools are the same in both versions,
word for word. Most of the other changes concern installation, speed and the reading of Office, PDF and
HTML files.

How much the newer version moved the score was not measured. So the two entries compare two ways of
using Daecore, and they don't show whether one version is better than the other.

## Limits

- **As installed, the old messages were loaded and not played.** The agent also kept no notes of
  its own. The result says how well an agent finds and uses what Daecore holds, not how well it
  decides what to save.
- **The two entries differ in more than who searches,** as the table above shows. With automatic
  search, the agent also had its own saved memories and Hermes's own memory, which the official runs
  keep on beside every system. How much of the 472 is due to them can't be told apart from the
  search. The gap between the two entries is also small enough to be chance.
- **The runs as installed came second,** after the lost tests of the other run had been studied.
  They use Daecore's defaults, and the layout of the files was chosen on other, invented
  conversations. The second of them was added to see how far the score moves.
- **The other systems were not run again.** The comparison is with their published results, one run
  each. How much those would move in a second run is not known, so the true leads may be smaller or
  larger than shown.
- **The setup differs from the official one.** The models were reached through OpenAI instead of
  Azure, the agent had no terminal or file tools, and long replies of the simulated apps came with
  a tool to read the rest.
- **Two tests cannot be passed this way.** They ask the agent to send a message but
  [offer it no tool for that](https://github.com/mem0ai/dolphinbench/issues/17). They count as
  failed here and in every official Hermes run.
- **In the run with automatic search,** 79 of the 13,539 messages were played almost without
  Daecore's search, after a cleanup had emptied its folder. Their text was back before the tests.
  The program that runs the benchmark was corrected after crashes, and no correction changed what
  the agent sees.
- **The people are invented.**

## Check it yourself

The [benchmark folder](https://github.com/tuan-hg/daecore/tree/main/benchmarks/dolphinbench)
shows, for each test of all three runs, the request, the messages that Daecore found, what the
agent did and answered, and the reason for every check that passed or failed. It also holds every
conversation of the tests in full, so what this page says about them can be counted again.

## Related pages

- [EnterpriseRAG-Bench](enterprise-rag-bench.md): document search without an agent.
- [How Daecore works](../how-daecore-works.md): what Daecore holds and who decides what.
- [Hermes](../integrations/hermes.md): how to connect Daecore to Hermes.
- [Evaluation](../evaluation.md): what the measurements show and how to read them.
