# Design principles

Daecore rests on a simple division of work. The agent does the thinking, and Daecore
remembers, finds and checks. That makes the agent you already use better informed and
leaves the reasoning to it.

The ten principles on this page follow from that. The first three are about who does
what, the next five about keeping memory true, and the last two about what you can
rely on. Each of them has a price, and the page names it.

**On this page:** [One memory](#one-memory-for-every-agent) · [Agents keep it](#the-agent-that-does-the-work-keeps-the-memory) · [Agents investigate](#the-agent-investigates-daecore-finds) · [Similar memories](#similar-memories-are-shown-not-merged) · [Links](#every-link-was-written-by-someone) · [Checked evidence](#evidence-is-checked-not-rewritten) · [History](#every-change-keeps-its-history) · [Decisions and documents](#decisions-live-beside-the-documents-they-rest-on) · [Replies](#every-reply-says-what-is-missing) · [Your device](#storage-and-search-run-on-your-device)

## One memory for every agent

Agent apps and models change all the time. The reasons behind a project's decisions
should outlive them, so Daecore keeps one memory on your device, and every
[agent app you connect](integrations/README.md) reads and writes it. What one agent
saves is there for the next, whichever app or model it runs on.

It is a memory for one person and all their agents. People with separate accounts can't
share it, and moving it to another device takes an [export and an import](moving.md).

## The agent that does the work keeps the memory

A decision is easiest to write down while it is being made, and the agent making it
knows what it checked, what it ruled out and why. So the agent chooses what to remember.
It saves a finding while the reasoning is fresh, looks up earlier evidence halfway
through a task and [corrects a claim](architecture/memory.md#correct-the-claim-that-is-already-saved)
it has just disproved. You only describe the work.

Saving every conversation would seem simpler, but a transcript is mostly noise. It holds
command output, whole files and the same prompt pasted for the tenth time, and a search
would have to find one decision in the middle of all that. Daecore doesn't save
conversations by itself, and it doesn't have a model summarize them. A saved memory holds
the decision and its reason.

This puts a lot of trust in the agent's judgment. Daecore's
[shared instructions](integrations/README.md#shared-instructions) guide it, and Daecore
never rewrites, merges or retires a memory on its own. What nobody saved, and no document
holds, can't be found later.

## The agent investigates, Daecore finds

When an agent asks a question, Daecore returns the sources it found and leaves the
conclusion to the agent. One search is often enough. When it isn't, the agent can ask again
in other words, list every
[exact match](architecture/search.md#use-exact-reads-for-exact-questions) or open what
stands around a result. No language model inside Daecore rewrites the question or plans the
next step, because the agent knows the task and Daecore doesn't. Sometimes the agent only
finds out halfway through what it needs to know, and it can ask then.

The price is that an agent can forget to look. The instructions ask it to check first, and a
model can still skip that. The DolphinBench page shows
[how often it happened](benchmarks/dolphinbench.md#where-tests-were-lost) in one test, and
[what it would cost](benchmarks/dolphinbench.md#why-daecore-leaves-the-search-to-the-agent) to
search with every message instead.

## Similar memories are shown, not merged

Two memories that sound alike may describe the same rule, an exception to it or two
unrelated decisions. How similar they are doesn't settle which, so Daecore leaves that to a
reader. When an agent saves something, Daecore
[looks for similar memories](architecture/memory.md#what-a-save-checks) and can return up to
three of them, with their dates and any warnings about what they cite. If the new decision
replaces an old one, the agent links the two with a correction, and later searches return
the new one.

Nothing gets tidied up in the background. Two versions of the same fact stay side by side
until somebody corrects one of them.

## Every link was written by someone

Two things are linked in Daecore because somebody wrote the link down. An agent cited a
source, named another memory or replaced one, or a document points to another document. Each
link can be traced to the place where it was written, and
[`explore_link`](reference/mcp-tools.md#explore_link) follows it in both directions. A link
guessed by software would look just as certain, and nobody could say where it came from.

If nobody wrote a connection down, there is no link to follow. A search can still bring the
two sides together, because it compares what they say and needs no links to do it.

## Evidence is checked, not rewritten

A memory can cite a document or a line of code by
[quoting the words](architecture/documents.md#citations-preserve-what-was-cited) it depends
on. If those words change later, or the text right beside them in a document does, every
agent that reads the memory sees a flag with the repair to make. Daecore stops there. A
document can keep the quoted sentence and gain an exception right after it, and only a
reader who understands the claim can tell whether the memory still holds.

The check follows citations and nothing else. A memory that cites nothing gets no flag, and
an edit elsewhere in a cited document raises none.

## Every change keeps its history

A decision that was reversed is still part of what a project knows. Daecore never changes a
saved text in place. A correction retires the old memory, links it to its replacement when
there is one, and records the reason, the date, the agent app and the model it named. The
old text leaves ordinary search, so nobody finds it as if it were current, and anyone who
wants to know what changed can still read it.

It stays stored until a person removes it. [Erasing memory](erasure.md) is a separate step
that shows what it would erase and asks you to confirm.

## Decisions live beside the documents they rest on

Project files say how things are. They rarely say why, what was tried before or how two
things belong together, and that is what a memory is for. Daecore
[searches both](architecture/search.md#start-with-an-evidence-question) at once, so a
decision can come back along with the document behind it. A memory cites a file instead of
copying from it, because a copied value goes out of date without anyone noticing.

Daecore can only ask agents to work this way. It tells them to save what only the work in
hand knows and to cite a document for the rest, and nothing forces them to.

## Every reply says what is missing

An agent can judge evidence only when it knows what it was given. If Daecore shortens a
result, it gives the full length. If a check could not run, the reply says so and doesn't
come back clean. A refusal says whether a retry can help, what to do next and whether that is
up to the agent or to you.

All of this is advice. The agent weighs it against its task and can take another route.
[Tool replies](reference/mcp-results.md) shows how agents read each part.

## Storage and search run on your device

The reasons behind a project can be as private as the project itself. Daecore keeps them
[encrypted on your device](privacy-and-security.md) and searches them there, with two small
models that need no API key. Neither storing a memory nor finding it depends on another
company's service.

What an agent reads is a different matter. A connected agent handles what Daecore returns
under its own settings and its provider's policies. Running on your device also ties the speed
to its hardware, and search is much slower without a
[supported graphics card](limitations.md#search-and-models).

## Related pages

- [How Daecore works](how-daecore-works.md): the basic ideas on one page.
- [How memory works](architecture/memory.md): saving, corrections and flags in detail.
- [Limitations](limitations.md): tested systems and what Daecore does not do.
