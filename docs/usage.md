# Everyday use

This guide shows how connected agents use shared memory during a task and
how you can check their work.

Start with the [quickstart](quickstart.md) to install Daecore. The
[CLI reference](reference/cli.md) lists every option.

**On this page:** [Recall, remember and correct](#recall-remember-and-correct) · [What agents look up](#choose-the-read-that-fits-the-question) · [Sync](#synchronization) · [Status](#check-on-daecore)

<a name="search-and-save"></a>

## Recall, remember and correct

Give your agent the task in your own words. Daecore's
[shared instructions](integrations/README.md#shared-host-instructions) and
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

Keep each entry focused on one point, who it concerns, when it applies and
its source. Distinguish verified findings from reports. Keep progress updates
in version control or the project plan.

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
to see what changed and why. Correcting a saved memory never rewrites an
agent app's own memory files.

To correct one yourself, run
`daecore memory correct ID --replace TEXT --reason WHY`, or use `--retire`, or
`--merge TEXT` with two or more IDs. It shows the current text and asks before
applying. `daecore memory revert CORRECTION_ID` undoes a correction.

### Choose what search covers

Search covers saved memories and agent memory, plus indexed files from the
workspace your current directory belongs to. If Daecore can't identify a
workspace, search covers memory alone. To choose which files to search,
replace `your-project` with a workspace name shown by `daecore sources`.

```bash
daecore search "preview build" -w your-project
daecore search "preview build" --all
daecore search --inspect REF
```

- If workspace names collide, use the `NAME@SUFFIX` form that `daecore sources`
  prints. Repeat `-w` to search several workspaces.
- `--all` includes files from every enabled workspace.
- `--inspect REF` opens one result by its `mem_`, `imp_`, `corp_` or `doc_`
  reference instead of running another search. It prints whole document text;
  `--include-bodies` adds related memory bodies, and `--cursor` continues its
  history.

**Working in a Git worktree.** If you registered the main checkout, Daecore
can verify the link and use that checkout's index. A notice names the project.
Edits made only in the worktree won't appear in those results. Register the
worktree separately to search its own files.

New memories saved from a verified worktree belong to the registered
project for origin filters and `daecore forget --workspace`. They remain
searchable from other projects. Earlier saves keep their original attribution.

In `daecore search --json`, read `ranking.pipeline` to see how search ordered
the reply. `hybrid_rerank` means the reranker scored at least some candidates.
`hybrid_fusion` means search used the combined order from word and meaning
search directly. `lexical_fallback` means search used words alone. Each
workspace passage repeats the reply's pipeline in `evidence.retrieval_pipeline`.
For a ranked memory, that field identifies the memory search as `memory_hybrid`.

Saved memories and connected agent memory are shared across your installation; workspaces scope documents, not memory.
Query logs are encrypted per entry and kept until deleted, and `forget` does not
remove them. See [privacy and security](privacy-and-security.md) before
connecting sensitive sources, and [the settings page](configuring.md#installation-wide-tables)
to stop future query-log writes.

## Choose the read that fits the question

Agents pick a read tool by what the question needs:

| Need | Tool |
|---|---|
| Every record matching words, dates or other exact criteria; a topic's chronology | `browse` |
| Exact counts or groups for those criteria | `fetch_stats` |
| Evidence ranked by relevance to a question | `recall` |
| The full text or history behind a returned id | `inspect` |
| Evidence connected to one item by citations or written links | `explore_link` |
| Recent document and memory changes when resuming work | `recent_context` |
| Why a search came back empty, slow or refused; memories whose citations need rechecking or whose code references disappeared | `health` |

You can ask in your own words. How agents select records, page through replies
and repair citations is in the [tool replies](reference/mcp-results.md#select-records-and-follow-their-evidence),
and the [tool reference](reference/mcp-tools.md) lists every argument.

## Synchronization

Automatic sync is on by default for workspace documents and connected agent
memory. It runs daily and follows file changes. These commands control it for
the whole installation:

| Command | Effect |
|---|---|
| `daecore sync` | Catch up approved sources now and look for new agent memory sources |
| `daecore sync --off` | Stop automatic sync; the service and existing search stay available |
| `daecore sync --auto` | Catch up, then turn automatic sync back on |

The choice persists across restarts. New sources still need your consent, apart
from Claude Code memory for a registered workspace. Use `daecore status --watch`
to follow ongoing work; Ctrl-C stops the view. If catch-up cannot finish, follow
the reported action, or see
[indexing troubleshooting](troubleshooting.md#when-to-use-daecore-sync-refresh-and---cold)
when it calls for a repair.

## Check on Daecore

`daecore status` shows recent agent activity, saved memories and agent memory,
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

On Windows 11, open **Task Manager → Processes** and search for **Daecore**.
Expand a group such as **Daecore (4)** to see the service and its active
workers. The number changes as workers start and stop. If the workers
appear on separate rows after an update, close and reopen Task Manager.
You can leave Daecore running.

**Daecore File Check** tests whether a folder is reachable. The monitor
shares up to two workers across all registered workspaces. A refresh or
a check of an unreadable agent memory folder can briefly start more
workers. Other rows can include **Daecore CPU Worker**, **Daecore GPU Worker**,
**Daecore Document Reader** and **Daecore Runtime Check**.

The file watcher and routine scans run inside the service. In a Git
workspace, you may briefly see `git` while Daecore checks whether a
document still matches its last commit before using that commit's date.

Agent apps start their own **Daecore Agent Connection** processes, which stay
outside the **Daecore** group. Recent versions of Windows 11 can list them
under the app that started them, such as **Claude**. Other versions give them
rows of their own, and can do the same for **Daecore File Check**.

The total beside a group covers only the rows inside it. Use `daecore status`
for the combined RAM reading.

On Linux, `ps -eo pid,comm` can show `daecore-host` and `daecore-relay`.
Names take effect after setup or an update and, for existing connections,
when the agent reconnects. Some systems still show Python or list workers
separately.

| To | Run |
|---|---|
| Diagnose a problem | `daecore doctor` |
| See which memories need attention | `daecore memory health` |
| Check Daecore's sections in your agent apps' files | `daecore setup --check` |

<a name="workspace-documents"></a><a name="agent-memory-sync"></a><a name="updating-and-edited-host-files"></a><a name="uninstalling"></a><a name="writing-retrievable-documents"></a>

## Related pages

- [Adding project documents](project-documents.md): add a folder, and choose what
  is indexed.
- [Working with your agent's own memory](agent-memory.md): sync the notes that
  Claude Code and Codex keep.
- [Installing, updating and removing](install.md): updates, installers and removal.
- [Settings](configuring.md): what each workspace includes.
- [Troubleshooting](troubleshooting.md): when a command reports a problem.
- [Moving to another device](moving.md): export memories and add them elsewhere.
- [How search works](architecture/search.md): scope, ranking, fallbacks and exact
  reads.
- [How memory works](architecture/memory.md): saving, corrections, recall returns and
  agent memory.
