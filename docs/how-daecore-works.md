# How Daecore works

Daecore is one memory that all your AI agents share. It runs on your device.
This page explains its basic ideas and the words the other pages use.

**On this page:** [The idea](#the-idea) · [What it holds](#what-daecore-holds) · [One memory's life](#one-memory-from-start-to-finish) · [Words](#words-you-will-meet) · [Who decides](#who-decides-what)

## The idea

An agent forgets a conversation when it ends. With Daecore, it can save what the
next agent will need, such as a decision and its reason. Weeks later, another
agent, in another app and with another model, asks a question and finds it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/overview-dark.svg">
  <img src="../assets/diagrams/overview-light.svg" alt="Your agent apps, such as Claude Code and Codex, use one Daecore service on your device. It searches three kinds of record: saved memory, which agents chose to keep; agent memory, a synced copy of the notes Claude Code and Codex keep in their own files; and passages, which come from your documents. Your files and theirs stay where they are." width="714">
</picture>

- **Agents use Daecore through tools.** They call `remember` to save, `recall` to
  ask a question and `correct_memory` to replace what is wrong. The
  [MCP reference](reference/mcp-tools.md) lists them all.
- **One service answers all of them.** It starts when an agent app needs it and,
  unless you set it to keep running, stops after the last one disconnects.
- **Search runs on your device.** It looks for the meaning of a question and for
  its words, then a second model puts the results in order. It needs no API key.

## What Daecore holds

| Record | What it is | Where it comes from |
|---|---|---|
| **Saved memory** | A decision, a finding or a fact, in a few sentences | An agent saves it, or you do with `daecore remember` |
| **Agent memory** | A synced copy of the notes that Claude Code and Codex keep for themselves | Their own memory files, once connected |
| **Passages** | Pieces of your project documents that a search can find | The folders you add with `daecore add` |

One question can find all three. An answer can bring back a decision together
with the document it rests on.

All your projects share saved memory and agent memory. Passages belong to a
**workspace**, which is a project folder you added. A question searches the
passages of the workspace the agent works in, unless it asks for more.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/scope-dark.svg">
  <img src="../assets/diagrams/scope-light.svg" alt="What a question can find. A question in project A finds the documents of project A, and a question in project B finds those of project B. Both find the same shared memory: everything agents saved, and agent memory. A question can also ask for the documents of other projects." width="810">
</picture>

Your documents and the memory files of Claude Code and Codex stay where they
are. Daecore reads them and never changes them.

## One memory, from start to finish

This example comes from a made-up project, a booking app. The replies were
recorded with Daecore, and the texts are shortened.

1. **August 11: an agent saves a rule.** Claude Code reads the deploy guide and
   saves:

   > A release can be rolled back within 30 minutes without restoring the
   > database.

   It cites `docs/deploy.md` and quotes the words the rule rests on.

2. **September 28: another agent learns more.** A release is rolled back after 20
   minutes, and bookings break. Codex saves why, and adds a note to the older
   memory: check first whether the release has already changed the database.

3. **September 30: the document changes.** The deploy guide now says 15 minutes.
   Daecore sees that the quoted words changed, and flags the memory. It does not
   edit it.

4. **November 2: an agent asks before it acts.** Claude Code wants to roll back a
   release that is 21 minutes old. It asks whether that is safe, and gets three
   results:
   - the lesson from Codex;
   - the old rule, with the note and the flag: it *was* "within 30 minutes" and is
     *now* "within 15 minutes";
   - the passage from the deploy guide.

   It does not roll back.

5. **The same day: the memory is corrected.** Claude Code replaces the rule and
   says why. From now on, a search finds the new text. The old one stays in the
   history, with the reason, the date and the agent that changed it.

## Words you will meet

**What Daecore reads**

- **Workspace:** a project folder you added with `daecore add`. Some messages call
  such a folder *registered*.
- **Project documents:** the files in a workspace that Daecore indexes.
- **Source:** where a text comes from. The sources of a memory are what it cites.
  Daecore's own sources are your workspaces and the agent memory you connected, and
  `daecore sources` lists them.
- **Ignore rules:** patterns, as in a `.gitignore` file, that keep files out of
  search. Some messages call them the *ignore policy*.
- **Index:** what a search reads. Daecore builds it from saved memory, agent memory
  and your project documents, and can build it again.
- **Sync:** reads the files that changed, so that agent memory and the index follow
  them.

**What agents do**

- **Search:** finds the best matches for a question. Agents call it `recall`, and
  on the command line it is `daecore search`.
- **Reply** and **result:** what one call returns, and one match in it.
- **Citation:** a link from a memory to what it rests on, with the exact words it
  quotes. See
  [what a citation preserves](architecture/documents.md#citations-preserve-what-was-cited).
- **Flag:** a warning that a cited source changed, moved or disappeared. It asks
  an agent to check. It does not mean that the memory is wrong.
- **Correction:** replaces a memory, retires it or merges several into one. The
  old text stays readable, and a correction can be undone. See
  [how corrections work](architecture/memory.md#correct-the-claim-that-is-already-saved).
- **Note:** adds context to a memory that is still right.

**What you do**

- **Backup** and **export:** a copy for this device, and a file for another one.
  See [backing up and restoring memory](backup.md).
- **Erase:** removes a memory for good, with its history. The command is
  `daecore forget`.

**In the tools.** The start of an ID says what it names: `mem_` a saved memory,
`imp_` agent memory, `corp_` a passage and `doc_` a document. The texts that agents
read there call saved memory *owned* and agent memory *imported*.

## Who decides what

- **Agents decide what to remember and what is still true.** Daecore gives them
  [instructions](integrations/README.md#shared-instructions) for this. It
  does not record your conversations.
- **Daecore finds and checks.** It ranks results and flags changed sources. It
  never rewrites, merges or retires a saved memory on its own.
- **You decide what Daecore reads and what is erased.** You connect the agent
  apps and add the folders. Adding a folder also
  [connects Claude Code's memory of that project](agent-memory.md#agent-memory-sync); for
  other agent memory, setup asks. [Erasing](erasure.md) is a command that asks
  you first. An agent can undo a correction, which removes only the text that the
  correction made.

What Daecore returns goes to the agent that asked. That agent's own settings and
provider decide what happens to it then. See
[privacy and security](privacy-and-security.md).

## Related pages

- [Quickstart](quickstart.md): install Daecore and check a first memory.
- [Questions](questions.md): short answers to common questions.
- [Everyday use](usage.md): what agents do during a task, and how you check it.
- [Design principles](design-principles.md): why Daecore works this way, and where the limits are.
- [Architecture](architecture/README.md): the running parts, search, memory and
  storage in detail.
- [What to expect](../README.md#what-to-expect): systems, memory and disk space.
