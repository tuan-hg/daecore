# Everyday use

This guide shows how connected agents use shared memory during a task and
how you can check their work. It also covers project documents and agent
memory sync.

Start with the [quickstart](quickstart.md) to install Daecore. The
[CLI reference](reference/cli.md) lists every option.

**On this page:** [Recall, remember and correct](#recall-remember-and-correct) · [What agents look up](#choose-the-read-that-fits-the-question) · [Documents](#workspace-documents) · [Agent memory](#agent-memory-sync) · [Sync](#synchronization) · [Status](#check-on-daecore) · [Updates](#updating-and-edited-host-files) · [Uninstall](#uninstalling) · [Writing documents](#writing-retrievable-documents)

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
and repair citations is in the [MCP reply contracts](reference/mcp-results.md#select-records-and-follow-their-evidence),
and the [tool reference](reference/mcp-tools.md) lists every argument.

## Workspace documents

Memory works without workspace documents. To include a project directory,
replace `/path/to/your-project` with its path. Preview what Daecore would
index, then add the folder.

```bash
daecore add /path/to/your-project --dry-run
```

```bash
daecore add /path/to/your-project
```

Inside the directory, `daecore add` needs no path. In the commands below,
replace `your-project` with the workspace name shown by `daecore sources`.

When you add a new workspace, Daecore tries a small overview such as the
project README first. Once you see **Search available**, your agent can
search completed files. Each new search includes the files that finished
indexing since the previous search. A large file appears all at once.

Search results warn you while coverage is partial. A missing file may still
be waiting for its turn. Leave `add` running until it reports **Workspace
ready**. If it stops early, completed files remain searchable. Run
`daecore add` again for the same folder to approve and finish indexing.

If you move or rename a workspace's folder, run `daecore add` with its new path.
Daecore recognizes the folder and keeps the same workspace. When only the files
look the same, `add` asks whether the workspace moved there. A copy looks the
same too, so `--yes` cannot answer that, and `add` then changes nothing.

> [!NOTE]
> Adding a workspace also connects that project's Claude Code memory at the next
> sync, unless you disconnected it or left it unticked in setup; see
> [agent memory](#agent-memory-sync).

Source selection and ignore rules belong in [the settings file](configuring.md).
Repository-local `daecore.toml` and `.daecoreignore` files have no effect.

`daecore sources` shows what Daecore reads: your workspaces, their files that
need attention, and connected agent memory.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/sources-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/sources-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/sources-dark.svg">
  <img src="../assets/terminal/sources-light.svg" alt="daecore sources lists the workspaces cedar and handbook with their searchable files and passages. In cedar, notes/scan.pdf was left out because it has no text layer, and the row beneath it gives the fix. The connected Claude Code and Codex memory follows." width="640">
</picture>

*Example data. The scanned PDF holds only images, so it has no text to index.*

To see why a file was or wasn't indexed and whether a source includes it now,
run `daecore sources --path docs/previews.md` inside the workspace. The file
path is relative to your current folder. From elsewhere, name the workspace and
give the path from its root:
`daecore sources -w your-project --path docs/previews.md`.

`daecore sources -w your-project --all` lists every stored file decision.
If discovery left out a file made almost entirely of unreadable
tokens, both reports show the `!` pattern to add to the workspace's ignore
lines in `daecore.toml`. Run `daecore sync` to read it again.

Each workspace shows its searchable files and passages. Its files follow under
`Files in` and the workspace name: up to ten file or folder rows, problems
first. A count below them tells you how many more there are. An out-of-date
file still has searchable passages from its last good read. A file marked “not indexed yet” has none. A left-out file shows
its reason and any available fix. Empty files share one counted line. Partial
and recovered reads are informational. For an ignored path, `--path` shows
the matching rule and where it came from.

A fixable refusal, such as a scanned PDF with no text layer, or a file or folder
still awaiting attention after 24 hours can make `sources` and Doctor exit with
code 3. Suggestions, unreadable-token exclusions and empty files are
informational.

Below the rows, a `Suggestions` row counts the flagged files for each kind of
suggestion. A file can have several suggestions.
`daecore sources -w your-project --review` lists suggested exclusions and shows why
each file was flagged. Suggested patterns cover only flagged files in the
current listing and leave cited files searchable. An ignore pattern applies
to discovered files. For a declared file the report names its declaration. Add `--json` to
read each group's file counts, evidence and memory citations. To see which
files a set of patterns would exclude or keep, pass each pattern separately,
for example `daecore sources -w your-project --test-ignore "/drafts/" --test-ignore "/old.md"`.
In Git Bash prefix the command with `MSYS_NO_PATHCONV=1` to keep the leading
slashes. As in Git, a later pattern overrides an earlier one, but a `!`
pattern cannot bring back a file whose folder is excluded: exclude the
folder's contents (`/drafts/*`) instead of the folder. After saving the
approved lines, run `daecore sync` to update search.

To stop indexing a workspace, preview the removal, then approve it:

```bash
daecore remove your-project --dry-run
```

```bash
daecore remove your-project
```

Original files and saved memories remain, and the workspace's agent memory stays
connected.

## Agent memory sync

Daecore can sync the memory files Claude Code and Codex keep. This is separate
from connecting an agent: a connection does not grant permission to sync that
agent's memory.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/sync-dark.svg">
  <img src="../assets/diagrams/sync-light.svg" alt="Claude Code and Codex keep their own memory files. Once connected, by your consent or by adding a workspace, Daecore keeps a copy in sync that agents search as agent memory in every workspace. Disconnecting removes the copy; the original files stay untouched." width="714">
</picture>

Setup finds these sources and asks which to connect. Newly found sources are
preselected in the picker, so review their paths and sharing scope before
continuing; sources you disconnected before stay out. In unattended setup,
`--yes` alone does not select new sources; see
[setup approvals](reference/approvals.md#setup-and-unattended-runs).

### Connect or disconnect a source

1. List the sources and copy the exact reference shown:

   ```bash
   daecore sources -v
   ```

2. Preview, then connect:

   ```bash
   daecore sync connect SOURCE --dry-run
   ```

   ```bash
   daecore sync connect SOURCE
   ```

3. To disconnect later, preview, then disconnect:

   ```bash
   daecore sync disconnect SOURCE --dry-run
   ```

   ```bash
   daecore sync disconnect SOURCE
   ```

Connecting syncs the source's supported memory files. Disconnecting removes
Daecore's copy; the original files are unchanged. To change a memory's wording
while keeping the connection, edit the original file and sync. The
[approval reference](reference/approvals.md#source-connections) covers scripts and
JSON output.

One source connects by itself: Claude Code memory for a registered workspace
connects at the next sync, whether Claude ran there before or after
`daecore add`, because adding the folder already said yes to that project. A
source you disconnected, or left unticked in setup, stays out.

### What Daecore reads

- **Claude Code:** `projects/<encoded-project>/memory/` under its configuration
  folder, `~/.claude` unless `CLAUDE_CONFIG_DIR` moves it, and every Markdown file
  there except the `MEMORY.md` index. Claude keeps one folder per Git repository,
  so a workspace registered below a repository's root does not match it, and that
  folder waits for you to connect it. The folder `autoMemoryDirectory` names in
  Claude's user settings holds every project's memory, so it belongs to no
  workspace and you connect it once.
- **Codex:** `memories/`, `memories_v2/` or both under `<CODEX_HOME>`, `~/.codex` by
  default, and one connection covers whichever exist. Daecore syncs
  `memory_summary.md` from either folder, the `MEMORY.md` handbook from
  `memories/` and the session recaps in `rollout_summaries/` from `memories_v2/`.
  A recap Codex prunes leaves Daecore too. `raw_memories.md`, skills and
  extensions are left out.

`daecore sources -v` shows the actual paths and any unavailable source. It also
names anything in a memory folder Daecore has no rule for, such as a new Codex
folder, which can mean the app changed where it keeps memory.

### When files change or go missing

- Daecore checks the file contents on each sync. If the file, its saved
  passages and the rules for splitting it still match, Daecore can reuse
  those passages even after a restart.
- A changed file updates Daecore's copy. Agent memory is searchable as memory,
  not as a workspace document.
- An unavailable source is reported and kept, not treated as deleted.
- A record removed from its source leaves Daecore once the removal is confirmed,
  with its notes; the same text returning later syncs as a new memory.
- A connected folder that is missing from storage that is still there keeps its
  memory for seven days. `daecore sources` shows the folder as missing and `-v`
  shows when it leaves. If it comes back in time, nothing changes. If it was the
  source's last folder, the source is then disconnected, and a folder that
  returns later needs `daecore sync connect SOURCE`. A drive that is offline
  never counts as missing.
- Daecore skips a file it cannot sync as it stands until the file changes, such
  as one that is too large, one saved in a text encoding Daecore does not read,
  or a link that leads outside the memory folder, which Daecore does not
  follow. `daecore sources` and `daecore doctor` name each file and why, and
  the rest of the source stays in sync.
- If the service cannot sync a file or source, `daecore doctor` explains why
  under **Agent memory sync**. The service runs a failed daily sync again after
  5 minutes, then after 10, 20 and so on, at most a day apart. When the service
  can read a file again, it clears that file's read error without waiting for a
  full sync.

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

## Updating and edited host files

```bash
daecore update
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/updating-dark.svg">
  <img src="../assets/diagrams/updating-light.svg" alt="Daecore prepares and verifies the new runtime. It tests a real search when the installation can serve one and records the reason for a skip. A successful check allows the switch. A failed check keeps the previous version." width="886">
</picture>

When a newer release is available, update prepares and verifies its runtime.
If the installation can serve a search, the new runtime must answer one real
search before your agents switch. If Daecore is turned off, nothing is indexed,
a security alert blocks reads or a forget request is due, the update can finish
without that search. The result names the reason. Follow the reported recovery
action if the update fails or is interrupted.

A finished update lists its steps and the old and new version:

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/update-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/update-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/update-dark.svg">
  <img src="../assets/terminal/update-light.svg" alt="daecore update has finished. Its rows run from Installed to Daecore restarted. Then come the logo with the change from v0.3.13 to v0.3.14, Updated, and a link to the release notes." width="640">
</picture>

*Example of an update to a newer release. Times are left out.*

> [!IMPORTANT]
> Upgrading the uv or pipx package alone does not update the runtime your agents
> use. Run `daecore update`.

Update also refreshes Daecore's sections in your agent apps' files, including
ones you edited, without asking per file. Keep personal instructions outside
Daecore's marked sections, and persistent Daecore settings in
[the settings file](configuring.md). Other MCP entries and your own content are
preserved.

To review those changes yourself, check for drift, then refresh:

```bash
daecore setup --check
```

```bash
daecore setup --refresh-templates
```

`--check` reports drift without changing anything. An interactive refresh shows
each diff and lets you accept, decline, accept the rest or quit. With `--yes` it
replaces every item in the plan, including unmarked content that collides with
Daecore's entries. Edits inside Daecore's markers need no approval, because
every setup run and update restores them; they are not saved as separate files.
See [approval rules](reference/approvals.md#edited-host-files) and
[host integrations](integrations/README.md#managed-files).

## Uninstalling

Preview the removal:

```bash
daecore uninstall --dry-run
```

Then approve it:

```bash
daecore uninstall
```

Uninstall stops Daecore and removes its connections from your agent apps. It
removes the managed runtime, indexes, model caches, settings and backups in
Daecore's folder, and keeps an encrypted memory bundle with its key material for
a later `daecore setup`, along with the keychain entries that read it. Your agent
apps and their memory files stay. After that setup, connecting an agent's memory
folder again brings back the memory Daecore kept for it, with its notes and
citations.

Once everything else is removed, uninstall removes the `daecore` command too,
through the installer that installed it: uv or pipx, found on your `PATH`. On
Windows this happens just after the command exits; elsewhere it happens before
the command ends. The last row of the receipt says which. If that row says the
command remains, or `daecore` still runs afterwards, run the command it names:
`uv tool uninstall daecore` or `pipx uninstall daecore`, matching your
installer. If the receipt says runtime files remain, follow the step it names
first; the command stays so you can run that step.
To change installers while keeping memory and settings, follow
[switching installers](quickstart.md#switching-installers) instead.

Uninstall affects the whole installation. To disconnect one agent, follow the
manual removal on [that agent's page](integrations/README.md#hosts).

> [!WARNING]
> `daecore uninstall --purge` also removes the retained bundle, its key material
> and its lock files, and cannot be undone.

A small record of the purge stays in
Daecore's per-user control folder (`%LOCALAPPDATA%\DaecoreControl` on Windows,
`~/.local/state/daecore-control` elsewhere), so an agent session still running
an older Daecore connection cannot start it again. That folder also keeps the
files Daecore processes use to take turns running models, and any lock file
another process still holds, which the purge names.

Close your agent apps before a purge. On Windows, an open chat can hold the
program that connects it to Daecore, and the purge then names the files that
remain so you can delete them once the chat is closed.

Review [purge approvals](reference/approvals.md#uninstall-and-purge) first. To
remove selected memories while keeping Daecore, use [erasure](erasure.md). If
removal is interrupted, keep the reported recovery state and follow
[maintenance troubleshooting](troubleshooting.md#commands-refuse-because-maintenance-is-active).

## Writing retrievable documents

Search finds passages, so write each one to make sense on its own:

- Use focused headings, and keep a decision and its reason together.
- For an incident, record what failed, why, what changed and how the fix was
  checked.
- Add a date when timing matters, and a link when another document supplies
  needed context.

For example, a page about a static-site preview can say:

```markdown
## Isolate preview output

Preview builds write to a temporary directory. A missing image can stop a
build midway, so publishing directly into the served directory could leave
an incomplete site. Copy the finished output only after link checks pass.

The preview check builds a page with a deliberately missing image and
confirms that the previously published site stays unchanged.
```

There is no required folder layout or document size. To keep older material
out of search, ignore it. These are writing practices, not a guarantee of
retrieval quality.

## Related pages

- [Settings](configuring.md): what each workspace includes.
- [Troubleshooting](troubleshooting.md): when a command reports a problem.
- [Moving to another device](moving.md): export memories and add them elsewhere.
- [How search works](architecture/search.md): scope, ranking, fallbacks and exact
  reads.
- [How memory works](architecture/memory.md): saving, corrections, recall returns and
  agent memory.
- [Documents and indexing](architecture/documents.md): how workspace documents are
  read, indexed and kept in step with their files.
