# Design principles

Seven principles shape how Daecore works. For each one, this page says why it
matters and where its limit is.

**On this page:** [One memory](#one-memory-for-every-agent) · [Agents keep it](#the-agent-that-does-the-work-keeps-the-memory) · [Similar memories](#similar-memories-are-shown-not-merged) · [Checked evidence](#evidence-is-checked-not-rewritten) · [History](#every-change-keeps-its-history) · [Decisions and documents](#decisions-live-beside-the-documents-they-rest-on) · [Replies](#every-reply-says-what-is-missing)

## One memory for every agent

Every [agent app you connect](integrations/README.md) reads and writes the same
memory on your device. What one agent saves is there for the next, whichever app
or model it runs on.

**Why it matters.** Agent apps and models keep changing. The reasons behind a
project's decisions should not be locked inside any one of them.

**Its limit.** Daecore is not a service that people with separate accounts share.
Memory moves to another device only when you [export and import](moving.md) it.

## The agent that does the work keeps the memory

The agent chooses what to remember. It can look up earlier evidence halfway
through a task, record a finding while the reasoning is fresh, or
[correct a claim](architecture/memory.md#correct-the-claim-that-is-already-saved)
that it has just disproved.

**Why it matters.** That agent knows what it just checked and why a decision
matters. You describe the work, without separate instructions to manage memory.

**Its limit.** [Shared instructions](integrations/README.md#shared-instructions)
guide the agent's judgment, but do not replace it. Daecore never rewrites, merges
or retires a saved memory on its own.

## Similar memories are shown, not merged

When an agent saves something, Daecore
[checks for similar memories](architecture/memory.md#what-a-save-checks) and can
return up to three of them, with their dates and any warnings about what they cite.

**Why it matters.** A new decision can contradict an older one. An agent that sees
both can link them with a correction, so future searches return the new decision.

**Its limit.** Similarity alone decides nothing. The agent judges whether two
memories describe the same rule, an exception, or two unrelated decisions.

## Evidence is checked, not rewritten

A memory can cite a document or a line of code by
[quoting the words](architecture/documents.md#citations-preserve-what-was-cited)
that its claim depends on. When those words change, or the text right beside them
in a document, every agent that reads the memory sees a flag with the repair to
make.

**Why it matters.** A document can keep the quoted sentence and gain an exception
right after it that makes the memory wrong. Only a reader who understands the claim
can tell, so the flag puts the question to the agent.

**Its limit.** The check follows citations. A memory that cites nothing gets no
flag, and an edit elsewhere in a cited document raises none.

## Every change keeps its history

A saved text never changes in place. A correction retires the old memory, links it
to its replacement when there is one, and records the reason, the date, the agent
app and the model it named.

**Why it matters.** A reversed decision is part of what a project knows. The old
memory leaves ordinary search, so it is no longer found as if it were current, and
it stays readable.

**Its limit.** Retired text stays stored until a person removes it.
[Erasing memory](erasure.md) is a separate step that shows what it would erase and
asks you to confirm.

## Decisions live beside the documents they rest on

Project files say how things are. A memory holds what they leave out: the decision
behind them, its reason, what was tried and how things connect. Daecore
[searches both together](architecture/search.md#start-with-an-evidence-question).

**Why it matters.** Each fact has one home. A memory cites a file rather than
copying it, because a copied value goes stale without anyone noticing.

**Its limit.** This rests on guidance, not on force. Daecore asks agents for what
only the work in hand knows, and for a citation wherever a document already says the
rest.

## Every reply says what is missing

A reply never passes off a partial result as whole. A shortened result gives its
full length, and a check that could not run is reported as unavailable instead of
coming back clean.

**Why it matters.** An agent can only judge evidence when it knows what it was
given. A refusal also says whether a retry can help, what to do next, and whether
the agent or you should do it.

**Its limit.** Every suggestion in a reply is optional. The agent weighs it against
its task and can take another route. [Tool replies](reference/mcp-results.md) shows
how agents read each part.

## Related pages

- [How Daecore works](how-daecore-works.md): the basic ideas on one page.
- [How memory works](architecture/memory.md): saving, corrections and flags in detail.
- [Limitations](limitations.md): tested systems and what Daecore does not do.
