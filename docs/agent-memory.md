# Working with your agent's own memory

This guide covers the notes that Claude Code and Codex keep for themselves: how
they fit beside Daecore, and how Daecore keeps a copy in sync.

**On this page:** [What belongs where](#what-belongs-where) · [Sync](#agent-memory-sync) · [Connect a source](#connect-or-disconnect-a-source) · [What Daecore reads](#what-daecore-reads) · [When files change](#when-files-change-or-go-missing)

## What belongs where

| Place | Use it for |
|---|---|
| Instruction files, such as `CLAUDE.md` or `AGENTS.md` | Rules an agent must follow in every session |
| The agent's own memory | What Claude Code or Codex notes for itself while it works |
| Project documents | How things are, such as how to deploy or what the API returns |
| Daecore | What the others leave out: a decision and its reason, what was tried, and what changed |

You don't have to choose for each fact. The agent that does the work decides what
to save in Daecore, and you can ask it to remember something. When a document
already says the rest, a memory cites it instead of copying it.

Correcting a saved memory never rewrites an agent app's own memory files.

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

## Connect or disconnect a source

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

A connection belongs to its folders, not to a workspace. It keeps syncing when
you remove, move or add workspaces. If you connected two projects and later add
the folder that holds both, `daecore sources` still shows two connections.

## What Daecore reads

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

## When files change or go missing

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

## Related pages

- [Everyday use](usage.md#recall-remember-and-correct): how agents recall, remember
  and correct.
- [Source connections](reference/approvals.md#source-connections): connecting from a
  script.
- [How memory works](architecture/memory.md#keep-agent-memory-connected-to-its-source):
  how the synced copy follows its files.
