# Why Daecore works this way

What should an agent do when its notes disagree with the project docs?

I build Daecore with Daecore. Every day, my coding agents check past decisions against the design documents
behind them and correct the record when something changes.

The agent doing the work chooses what to save. When a passage it cited changes, Daecore flags the edit.
The agent can then check whether someone changed the requirement or just reworded it. That's why
Daecore's search models find and rank the evidence but leave the original wording intact.

If I reverse a decision, I want my agents to remember what convinced me both times. That's why Daecore
[preserves the reasoning behind a decision](#every-change-keeps-its-history) even after I correct it.

The personal superintelligence I envision would build on a memory that grows for as long as I work with AI.
Daecore is my first step toward that future.

**On this page:** [One memory](#one-memory-for-every-agent) · [Agents keep it](#the-agents-doing-the-work-keep-the-memory) · [Save check](#every-save-checks-what-is-already-known) · [Checked evidence](#evidence-is-checked-not-rewritten) · [History](#every-change-keeps-its-history) · [Decisions and documents](#decisions-live-beside-the-documents-they-rest-on) · [Replies](#every-reply-says-what-is-missing-and-what-to-do-next)

## One memory for every agent

Claude Code, Codex and the other [agent apps you connect](integrations/README.md) all read and write the same
memory on your device. A decision one agent saves is there for the next, whichever app or model it runs on, so
changing tools or models does not reset what your project has learned. The notes an agent app keeps in its own
memory files, such as Claude Code's and Codex's, are
[mirrored in as agent memory](architecture/memory.md#keep-agent-memory-connected-to-its-source), so the other
agents can read them too. Each saved memory records [the agent app that wrote it](integrations/README.md#how-agents-are-named)
and the model it named, and the same for every change since, so you can tell where a piece of knowledge came from.

A project outlives the tools that work on it. Agent apps and models keep changing, and the reasons behind a
project's decisions should not be locked inside any one of them.

**By design:** the memory stays with your installation and the agents you connect to it. It is not a service that
people with separate accounts share, and it moves to another device only through a deliberate
[export and import](moving.md).

## The agents doing the work keep the memory

Agents save what is worth keeping while they work, such as facts, preferences, plans, decisions and lessons, each
with its reason. When an agent finds that something saved is wrong, it
[corrects it](architecture/memory.md#correct-the-claim-that-is-already-saved) then and there. Daecore never
rewrites, merges or retires a saved memory on its own. When it notices a problem, such as a cited document that
changed, it [tells the next agent](architecture/memory.md#review-flagged-memories) that reads the memory.

The agent doing the work knows what it just checked, what was asked for and why, which is what a good memory
needs. So every change is an explicit act that you and the next agent can read.

**By design:** Daecore points out possible duplicates when an agent saves a memory and changes to cited
sources when an agent reads one. The agent decides what to keep and what to correct.

## Every save checks what is already known

An agent can forget to look for an earlier decision before saving a new one. Each save through
[`remember`](reference/mcp-tools.md#remember) runs a small search and lists up to three similar memories
with their dates and any citation warnings. If the new decision contradicts an older one, the agent can
link them with a correction so future searches return the new decision.

This search ranks by closeness alone. [`recall`](reference/mcp-tools.md#recall) ranks evidence by how well it
answers a question, but a new memory is not a question, and the memory a save most needs to find, one that
contradicts it, answers nothing. Daecore never turns a save away as a duplicate either, because memories that read
alike can mean opposite things, such as a rule and its exception.

**By design:** the list shows what is close, and the agent judges what is related; it can include memories that
only share a topic. The memory is stored before the search runs, so a slow or failed search leaves the reply
without its list and never undoes the save. [What a save checks](architecture/memory.md#what-a-save-checks) gives
the limits.

## Evidence is checked, not rewritten

A memory cites the documents it rests on by
[quoting the words its claim depends on](architecture/documents.md#citations-preserve-what-was-cited). When a
cited document changes, moves or disappears, every agent that reads the memory sees a flag with the repair to
make. Code gets the same care: if a memory mentions a function and later checks stop finding it in your projects,
readers see a [notice](reference/mcp-results.md#code-references). Daecore never edits the memory or the citation
to match.

A document can keep the quoted sentence and add an exception that makes the memory wrong. Only a reader who
understands the claim can tell, so the flag puts the question to the agent that has the context to answer it.

**By design:** the document check follows citations, which is why agents are asked to cite what each claim rests
on. A memory that cites nothing gets no flag when the document it describes changes. A flag reaches the next agent
that reads the memory or [asks Daecore which memories need a check](architecture/memory.md#review-flagged-memories).

## Every change keeps its history

A memory's text never changes in place. A correction retires the old memory, links it to its replacement when
there is one, and records the reason, the date, and the agent app and model that made it. The old memory leaves
ordinary search, so it is no longer found as if it were current. It stays readable, and an agent can
[trace a decision](reference/mcp-results.md#follow-corrections-without-treating-old-wording-as-current) through
every earlier wording and see what changed, when and why.

A reversed decision is part of what a project knows. A note saying "this was reversed" would leave the old claim
in search beside it, and the next agent might read only one of the two.

**By design:** retired text stays stored until a person removes it. Removing text for good is a separate,
deliberate step: [erasing memory](erasure.md) shows what it would erase and asks you to confirm.
[Undo is for mistakes only](reference/mcp-results.md#distinguish-a-new-decision-from-undo); a real change of mind
is a new correction with its own reason.

## Decisions live beside the documents they rest on

Project files say how things are, such as how to deploy or what the API returns. A memory holds what they leave
out: the decision behind them, its reason, what was tried and how things connect. Daecore
[searches both together](architecture/search.md#start-with-an-evidence-question), so an answer can bring back a
decision with the document it rests on, joined by a citation that warns when the document changes.

Each fact has one home. A memory cites a file rather than copying it, and points to where a changing value such as
a version number lives, because a copied value goes stale without anyone noticing.

**By design:** Daecore's guidance asks agents for what only the work in hand knows, such as a decision and its
reason, and for a citation wherever a document already says the rest.

## Every reply says what is missing and what to do next

An agent can only judge evidence when it knows what it was given, so a Daecore reply never passes off a partial
result as whole. If the reranker cannot score the results, search
[keeps the order retrieval gave them and says so](architecture/search.md#follow-a-failure-through-the-same-flow).
A shortened result gives its full length, and one call reads it whole. A check that could not run is reported
as unavailable instead of coming back clean, and nothing is quietly swapped for something easier to fit.

Replies also point to the next step. A search with no confident match suggests an exact search on the question's
key words, and a corrected memory points to its history; each suggestion gives its reason. A flagged citation
names the tool that repairs it and the values to pass. A refusal says whether a retry can help, what to do next,
and whether the agent or you should do it. [Each tool's description](reference/mcp-tools.md) explains when to use
it and how to read its reply. Search results and record reads are marked as evidence, not instructions to follow.
[MCP reply contracts](reference/mcp-results.md) shows how agents read each part.

**By design:** replies carry more than results, and every suggestion is optional. The agent weighs it against its
task and can take another route.
