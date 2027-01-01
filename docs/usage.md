# Everyday use

This guide shows how connected agents use Daecore during a task, and how you
can check their work.

Start with the [quickstart](quickstart.md) to install Daecore. The
[CLI reference](reference/cli.md) lists every option.

**On this page:** [Recall, remember and correct](#recall-remember-and-correct) · [Tools](#choose-the-tool-that-fits) · [What search covers](#choose-what-search-covers) · [Sync](#synchronization) · [Status](#check-on-daecore)

<a name="search-and-save"></a>

## Recall, remember and correct

Give your agent the task in your own words. Daecore's
[shared instructions](integrations/README.md#shared-instructions) and
[tool descriptions](reference/mcp-tools.md) guide the agent as it decides
whether past work matters and what another session will need.

Suppose a failed deployment takes your help site offline.

- **Remember.** You decide to keep the last successful build on the server
  so you can restore the site quickly. Claude Code can use
  [`remember`](reference/mcp-tools.md#remember) to record that decision
  and its reason without searching first.
- **Recall.** Weeks later, you ask Codex to free up disk space. It can use
  [`recall`](reference/mcp-tools.md#recall) to find out why you kept that
  build and leave it out of the cleanup.
- **Correct.** Once your deployment service can restore any release, you
  retire the local backup rule. Codex can verify the new rollback process
  and [correct the earlier guidance](#correct-a-memory) so the next agent
  knows which rule applies.

A simple edit may need no memory call. You can still ask an agent to
remember a specific fact, preference, event, plan or finding.

A good memory makes one point, and says who it concerns, when it applies and
what it rests on. It tells a checked finding from something reported. Progress
belongs in version control or the project plan.

To try a related example from the command line, use the
[quickstart's fictional site, Cedar](quickstart.md#3-check-the-connection-and-first-memory).

```bash
daecore remember "Cedar builds previews in a temporary directory to protect the live site."
daecore search "Why do Cedar previews use a temporary directory?"
```

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/search-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/search-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/search-dark.svg">
  <img src="../assets/terminal/search-light.svg" alt="daecore search answers with two results. The saved memory comes first, then a passage from docs/previews.md. Each shows its text, a short ID, its estimated usefulness and its date." width="640">
</picture>

*Example data. The second result comes from an indexed document.*

`daecore remember` also reads text from standard input. Check its result
before relying on the new memory.

### Correct a memory

An agent can discover an outdated memory in the middle of a task. For
example, after fixing a bug it can find and correct earlier guidance that
still recommends a workaround. A warning about a changed source is a reason
to check whether the guidance still holds.

- If the claim is wrong, the agent can replace or retire it with
  `correct_memory` and record why. It can also merge duplicates or link to
  an existing replacement.
- If the claim still holds, the agent can add a dated note with `annotate_memory`
  or repair a citation with `update_citations`.
- If the correction was a mistake, the agent can use `revert_correction`
  to undo it.

You can [inspect the history](architecture/memory.md#correct-the-claim-that-is-already-saved)
to see what changed and why. Correcting a saved memory never changes
[agent memory](agent-memory.md) or its files.

To correct one yourself, run
`daecore memory correct ID --replace TEXT --reason WHY`, or use `--retire`, or
`--merge TEXT` with two or more IDs. It shows the current text and asks before
applying. `daecore memory revert CORRECTION_ID` undoes a correction.

<a name="choose-the-read-that-fits-the-question"></a>

## Choose the tool that fits

Your agents pick the tool, so you can describe the work in your own words. Each tool
answers a different kind of question, so an agent doesn't have to repeat the same search in
new words.

### Look something up

| What the agent needs | For example | Tool |
|---|---|---|
| The best matches for a question, by meaning and by words | Whether a rollback is still safe, before it starts one | [`recall`](reference/mcp-tools.md#recall) |
| Every match for certain words, a phrase or an identifier, also by agent, model, date or changed source, in order of date | Everything Codex saved about the job queue in September | [`browse`](reference/mcp-tools.md#browse) |
| Exact numbers for the same conditions, in groups | How much each agent saved this month | [`fetch_stats`](reference/mcp-tools.md#fetch_stats) |
| One record in full, with its history, notes and sources | Who raised the upload limit last, when and why | [`inspect`](reference/mcp-tools.md#inspect) |
| What cites a record or links to it, and what it rests on itself | What depends on the decision to keep the job queue in Postgres | [`explore_link`](reference/mcp-tools.md#explore_link) |
| Every change since a date, from all agents and your documents | What happened during two weeks away | [`recent_context`](reference/mcp-tools.md#recent_context) |
| Why a search came back empty, slow or refused, and which memories need a review | Which memories cite a source that has changed, or name a file that is gone | [`health`](reference/mcp-tools.md#health) |

`recall` ranks, and `browse` lists. A ranked search is right for a question, and it can leave
out a weak match. `browse` is a [full-text search](architecture/search.md#list-with-browse)
that goes through every match, so it is right when one missing entry would matter.

### Change what is saved

| What the agent wants to do | For example | Tool |
|---|---|---|
| Save something that is settled, with its reason and its sources. The reply shows similar memories | How the worker's new health check works | [`remember`](reference/mcp-tools.md#remember) |
| Replace, merge or retire a memory that is wrong. The old text stays in the history | The rollback window is 15 minutes now, not 30 | [`correct_memory`](reference/mcp-tools.md#correct_memory) |
| Add a dated note to a memory that is right but incomplete | What happened to existing bookings while a feature was off | [`annotate_memory`](reference/mcp-tools.md#annotate_memory) |
| Repair, add or remove the sources of a memory | The cited file has moved | [`update_citations`](reference/mcp-tools.md#update_citations) |
| Take back a correction that was a mistake | The old review rule was right after all | [`revert_correction`](reference/mcp-tools.md#revert_correction) |

Agents can't erase a memory. [Erasing](erasure.md) is a command that you run yourself, and
taking back a correction removes only the text that the correction added.

### One look leads to the next

In this example from an invented project, you ask Claude Code to roll back a release that
went out 21 minutes ago.

1. **`recall`** finds a warning first. Codex saved it when a rollback after 20 minutes
   broke bookings. The second result is an older rule that allows 30 minutes, with a flag
   that its source has changed.
2. **`inspect`** opens the old rule in full. The changed source shows that the deploy guide
   has cut the time to 15 minutes, and a note from Codex warns of the same failure.
3. **`browse`** lists every memory whose source has changed, in case this one isn't alone.
   It finds one more, which quotes a line of code that is gone.
4. **`correct_memory`** replaces the old rule and records why.

Claude Code advises against the rollback, and the next agent finds the right rule at once.

[Tool replies](reference/mcp-results.md#select-records-and-follow-their-evidence) explains
how agents select records, page through replies and repair citations. The
[MCP reference](reference/mcp-tools.md) shows a real call and reply for each tool.

## Choose what search covers

Search covers saved memory and agent memory, and the project documents of the
workspace your current folder belongs to. If Daecore can't tell the workspace,
search covers memory alone. To choose which documents to search, replace
`your-project` with a workspace name shown by `daecore sources`.

```bash
daecore search "preview build" -w your-project
daecore search "preview build" --all
daecore search --inspect REF
```

- If workspace names collide, use the `NAME@SUFFIX` form that `daecore sources`
  prints. Repeat `-w` to search several workspaces.
- `--all` includes the documents of every enabled workspace.
- `--inspect REF` opens one result by its `mem_`, `imp_`, `corp_` or `doc_`
  reference instead of running another search. It prints whole document text;
  `--include-bodies` adds related memory bodies, and `--cursor` continues its
  history.

**Working in a Git worktree.** If you added the main checkout, Daecore can verify
the link and use that checkout's index. A notice names the project. Edits made
only in the worktree won't appear in those results. Add the worktree as a
workspace of its own to search its files.

What an agent saves from a verified worktree counts as saved in the main
checkout's project, for filters by project and for `daecore forget --workspace`.
Every project can still find it. Earlier saves keep the project they had.

In `daecore search --json`, read `ranking.pipeline` to see how search ordered
the reply. `hybrid_rerank` means the reranker scored at least some candidates.
`hybrid_fusion` means search used the combined order from word and meaning
search directly. `lexical_fallback` means search used words alone. Each
workspace passage repeats the reply's pipeline in `evidence.retrieval_pipeline`.
For a ranked memory, that field identifies the memory search as `memory_hybrid`.

All your projects share saved memory and connected agent memory, so read
[privacy and security](privacy-and-security.md) before you connect sensitive sources.
Daecore also keeps a [query log](privacy-and-security.md#query-logs) until you delete it.

<a name="synchronization"></a>

## Automatic sync

Automatic sync keeps the index up to date with your project documents and connected
agent memory. It is on by default, follows file changes and also runs once a day.
These commands control it for the whole installation:

| Command | Effect |
|---|---|
| `daecore sync` | Sync your workspaces and connected agent memory now, and look for new agent memory |
| `daecore sync --off` | Stop automatic sync; the service and search stay available |
| `daecore sync --auto` | Sync now, then turn automatic sync back on |

The choice stays after a restart. New agent memory still needs your consent, apart
from Claude Code's memory of a workspace. Use `daecore status --watch` to follow
ongoing work; Ctrl-C stops the view. If a sync can't finish, follow the action it
names, or see
[indexing troubleshooting](troubleshooting.md#when-to-use-daecore-sync-refresh-and---cold)
when it calls for a repair.

## Check on Daecore

`daecore status` shows recent agent activity, saved memory and agent memory,
the documents in each workspace, and the RAM, GPU memory and disk space Daecore
uses, with a warning when retained files need attention. `daecore status -v`
adds each model, a breakdown of memory and disk use, tool use, retained files
and the number of current saved memories returned by recall in the last 30 days.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/status-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/status-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/status-dark.svg">
  <img src="../assets/terminal/status-light.svg" alt="daecore status shows that Daecore is online, its last update and backups, and the RAM, GPU memory and disk space it uses. Then it shows two connected agent sessions, 982 saved memories, 266 agent memories and two workspaces with their searchable files and passages." width="640">
</picture>

*Example data; these are the main sections of the output.*

`daecore memory health` shows what your saved memory is made of. It starts with
the memories that need attention, when there are any.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/memory-health-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/memory-health-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/memory-health-dark.svg">
  <img src="../assets/terminal/memory-health-light.svg" alt="daecore memory health shows what 982 saved memories are made of: how many cite a source and return in recall, and bars for their age, the app that saved them and the model that wrote them." width="640">
</picture>

*Example data; these are selected sections of the output.*

To watch RAM use, run `daecore status -v --watch` in a terminal. The total
counts the service, its workers and the connections that agent apps start.
Each process counts once. If the system withholds a reading, Daecore shows
the amount it could measure as a lower bound, or `unknown` if none was available.
Peaks are separate because different processes can reach them at different times.

[Why Task Manager shows several Daecore entries](questions.md#why-does-task-manager-show-several-daecore-entries)
explains what each process does.

| To | Run |
|---|---|
| Diagnose a problem | `daecore doctor` |
| See which memories need attention | `daecore memory health` |
| Check Daecore's sections in your agent apps' files | `daecore setup --check` |

<a name="workspace-documents"></a><a name="agent-memory-sync"></a><a name="updating-and-edited-host-files"></a><a name="uninstalling"></a><a name="writing-retrievable-documents"></a>

## Related pages

- [Adding project documents](project-documents.md): add a folder, and choose what
  is indexed.
- [Working with agent memory](agent-memory.md): sync the notes that Claude Code and
  Codex keep for themselves.
- [Installing, updating and removing](install.md): updates, installers and removal.
- [Settings](configuring.md): what each workspace includes.
- [Troubleshooting](troubleshooting.md): when a command reports a problem.
- [Moving to another device](moving.md): export memories and add them elsewhere.
- [How search works](architecture/search.md): scope, ranking, fallbacks and exact
  reads.
- [How memory works](architecture/memory.md): saving, corrections, recall returns and
  agent memory.
