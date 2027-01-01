# Working with agent memory

*Agent memory* is Daecore's synced copy of the notes that Claude Code and Codex keep for
themselves. All your agents can search it. This guide covers what belongs in those notes
and what in saved memory, how to connect them, and what happens when a file changes.

**On this page:** [What belongs where](#what-belongs-where) · [Sync](#agent-memory-sync) · [Connect a source](#connect-or-disconnect-a-source) · [What Daecore reads](#what-daecore-reads) · [When files change](#when-files-change-or-go-missing)

## What belongs where

| Place | Use it for |
|---|---|
| Instruction files, such as `CLAUDE.md` or `AGENTS.md` | Rules an agent must follow in every session |
| The notes of Claude Code or Codex, which Daecore syncs as agent memory | What the agent writes down for itself while it works |
| Project documents | How things are, such as how to deploy or what the API returns |
| Saved memory | What the others leave out: a decision and its reason, what was tried, and what changed |

You don't have to choose for each fact. The agent that does the work decides what
to save in Daecore, and you can ask it to remember something. When a document
already says the rest, a memory cites it instead of copying it.

Correcting a saved memory never changes the memory files of Claude Code or Codex.

## Agent memory sync

Daecore syncs these notes only with your consent. Connecting Claude Code or Codex to
Daecore does not give it, so setup asks for the two separately.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/sync-dark.svg">
  <img src="../assets/diagrams/sync-light.svg" alt="Claude Code and Codex keep their own memory files. Once connected, by your consent or by adding a workspace, Daecore keeps a copy in sync, called agent memory, that agents can search in every project. Disconnecting removes the copy; the original files stay untouched." width="714">
</picture>

What you connect is called a *source*: Claude Code's notes about one project, or all of
Codex's notes. Setup lists the sources it finds and asks which to connect. New ones are
already selected, so check their paths before you continue. Once connected, a source can
be searched from every project. Sources you disconnected before stay out. In unattended
setup, `--yes` alone does not connect new sources; see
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

Connecting syncs the memory files that Daecore can read. Disconnecting removes their
agent memory from Daecore; the original files stay as they are. To change what agent
memory says, edit the original file and sync.
[Approvals and unattended commands](reference/approvals.md#source-connections) covers
scripts and JSON output.

One source connects by itself. When you add a workspace, you also agree to sync Claude
Code's memory of that project, so Daecore connects it at the next sync, even if Claude
Code first runs there later. A source you disconnected, or left unticked in setup, stays
out.

A connection belongs to its folders, not to a workspace. It keeps syncing when
you remove, move or add workspaces. If you connected two projects and later add
the folder that holds both, `daecore sources` still shows two connections.

## What Daecore reads

- **Claude Code:** `projects/<encoded-project>/memory/` under its configuration
  folder, `~/.claude` unless `CLAUDE_CONFIG_DIR` moves it, and every Markdown file
  there except the `MEMORY.md` index. Claude Code keeps one folder per Git
  repository, so a workspace below a repository's root does not match it, and that
  folder waits for you to connect it. If `autoMemoryDirectory` is set in Claude
  Code's user settings, the folder it names holds the memory of every project. It
  then belongs to no workspace, and you connect it once.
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

- Each sync checks the contents of every file. A file that hasn't changed needs no
  more work, unless a new version of Daecore cuts it into passages in another way.
- When a file changes, agent memory follows. A search finds it as memory, in every
  project, and not as a project document.
- A source that can't be reached is reported and kept. Daecore doesn't take it for
  deleted.
- Text removed from a source leaves Daecore once the removal is confirmed, and the
  notes on it go too. If the same text returns later, it syncs as new.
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
  how agent memory follows its files.
