# Changelog

Notable changes to Daecore are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com); versioning follows
[Semantic Versioning](https://semver.org).

## [Unreleased]

- **Changed: model evidence now lives with the models (2026-11-06).** The README and
  guides link to the model cards on Hugging Face, and the `eval` install extra is gone.
- **Fixed: open sessions refresh their tools after an update (2026-11-05).** A host on
  MCP 2026-07-28 never heard that the tool list had changed, because the notice only
  reached hosts using the older handshake, so an open session kept its old tools until
  a manual reconnect. The relay now serves `subscriptions/listen` itself and delivers
  the notice on that stream.
- **Fixed: cancelling a tool call now stops it (2026-11-05).** When a host cancels a
  call, the relay answers nothing and closes that call's connection, so its slot comes
  back at once. A call still waiting for readiness never runs. One already running
  finishes, because a running tool cannot be stopped from outside, but its reply is
  discarded and a cancelled recall earns no credit.
- **Fixed: hosts see Daecore's real version (2026-11-05).** The MCP server reported an
  empty version, so a host's server list showed none. It now reports the installed
  version. A handshake that names no protocol version is answered with 2025-11-25,
  the newest version that has a handshake.
- **Changed: memory tools say how to name work (2026-11-05).** The text arguments of
  `remember`, `correct_memory` and `annotate_memory` now ask agents to name work by its
  date and what changed, not by a commit hash, so every connected agent sees the rule
  as it writes.
- **Changed: a connected memory folder that is gone counts down, then leaves
  (2026-11-05).** A folder confirmed missing from storage that is still there used to
  fail every sync and keep the daemon retrying every five minutes. It now keeps its
  memory for seven days and fails nothing; `daecore sync` names it, `daecore sources`
  shows it as missing and `-v` shows when it leaves. A folder that comes back clears
  the countdown. After the wait its memory leaves and the folder drops from the
  connection, and `daecore sync` says so. A source that loses its last folder is
  disconnected, so a folder that returns later needs `daecore sync connect`. A drive
  that is offline never counts, and leaving needs a fresh proof of absence. A folder
  that vanished before Daecore first recorded it counts down too, judged by what is
  left above it; a broken link or an empty parent stays an outage.
- **Fixed: the hourly name check no longer locks writers out of memory (2026-11-05).**
  The job that checks the names memories mention wrote each round in one long
  transaction while holding the store, which refused memory writes with
  `memory_store_busy` for up to a minute or more. It now writes in short batches and
  lets writers through between them, sizing each batch by the rows it writes and the
  memories it rereads, so neither thousands of short memories nor one memory listing
  thousands of names fills a batch. It no longer extracts names a second time or
  searches for unused data while holding the store, and a failed round clears its
  evidence in the same short batches. A round cut short leaves what it wrote, which
  reads as not yet checked, and the next round finishes it. `memory_store_busy` now
  says to wait a few seconds before retrying and when to run `daecore doctor`; it
  names the job holding the store, and `health` reports the longest hold per job
  under `store_lease_holds`.
- **Fixed: Codex memory import reads what Codex keeps (2026-11-05).** Import now
  reads `memories_v2/` as well as `memories/` under one connection, so a Codex home
  with only the newer folder is no longer missed. From `memories/` it takes the
  consolidated `MEMORY.md` handbook and no longer takes `raw_memories.md`, a
  temporary input Codex prunes; records from that file are withdrawn at the next
  syncs while the file itself is untouched. From `memories_v2/` it takes the session
  recaps, which are that folder's only detail.
- **Changed: a registered workspace's Claude Code memory connects by itself
  (2026-11-05).** It connects at the next sync, whether Claude ran there before or
  after `daecore add`, and `daecore add` says so. A source you disconnected, or left
  unticked in setup, stays out, and folders outside a workspace still wait for
  `daecore sync connect`.
- **Fixed: Claude Code memory import finds all of it (2026-11-05).** Every Markdown
  file in a memory folder is now imported; a file outside four filename prefixes
  used to be skipped with no notice. Import follows `CLAUDE_CONFIG_DIR`, and reads
  the folder `autoMemoryDirectory` names in Claude's user settings as a source you
  connect once. A workspace whose path holds a character such as `_` or `.` now
  keeps its name on the imported memory.
- **Added: `daecore sources -v` names what it cannot place (2026-11-05).** Each
  agent app's memory folder now has declared rules for what is memory and what
  is left out on purpose. Anything else is listed, including a new Codex store
  folder, so a change in where an app keeps memory no longer goes unnoticed. The
  integrations guide also lists which hosts' memory can be imported, and why the
  others cannot.
- **Changed: a backup checks each copy once (2026-11-05).** A checkpoint's copy
  was read back twice before it was published. One read now covers both checks:
  its pages, database integrity and every fingerprint, including the comparison of
  query tables only the first read made. A copy that fails any of them is still
  never published. Verifying a saved checkpoint now also checks the pages of its
  memory store copy.

- **Changed: an update's backup reuses the store read taken when Daecore paused
  (2026-11-05).** The pause already reads and checks the whole memory store, and
  nothing can change it during the update, so the backup no longer reads it again.
  The backup's copy must still match that read exactly, or the update stops before
  changing anything. A resumed update reads the store afresh.

- **Changed: backups read each memory store once while preparing a copy
  (2026-11-05).** Preparing a checkpoint hashed the store's rows three separate
  times for three fingerprints. One read now gives all three, identical to before,
  and the copy is compared with that read instead of hashing the source again.
  A store that changes after that read still refuses the copy.

- **Changed: proving the assurance ledger takes about a quarter less time
  (2026-11-05).** Heartbeats repeat the same health facts thousands of times, so one
  pass over the ledger now validates each set of facts once and checks only the
  timestamp on its repeats. The proof's result is unchanged. Updates, backups and
  `daecore doctor` all use this pass.

- **Added: connect Devin CLI (2026-11-05).** `daecore setup --host devin` installs
  an always-on continuity rule and a local MCP connection for Devin CLI v3000.3 or
  later, and `setup --check`, template refresh and uninstall manage them like any
  other host. Devin Desktop's local agent reads the same files but has not been
  qualified. See [Devin CLI](docs/integrations/devin.md).

- **Added: setup can name a host whose client sends only its library's name
  (2026-11-05).** Devin CLI's client calls itself `rmcp`, so its connection now
  records as `devin`. A connection Devin imports from another host still records
  as `rmcp`; `daecore status` and `daecore memory health` say the two are the same
  app when both appear.

- **Fixed: removing Daecore restores a commented host file exactly (2026-11-05).**
  Setup no longer leaves a blank line when it edits an OpenCode, Antigravity or
  Devin configuration, and uninstall no longer leaves blank lines or a trailing
  comma. A multi-line file returns byte for byte. A one-line file stays valid but
  keeps the line breaks setup added.

- **Changed: starting a stopped Daecore on Windows takes about 5 seconds less
  (2026-11-05).** `daecore restart` no longer asks a closed port who it is, and
  when no live daemon is published for the endpoint it waits a quarter of a second
  for a listener instead of two seconds. Windows can take the whole wait to report
  a closed port, so these checks were most of the delay. A daemon that is published
  and running keeps the full wait, so a busy one never reads as stopped.

- **Changed: an update no longer pauses to build a health report (2026-11-05).**
  An update's read window now builds its `health` report when `health` is first
  called, and serves that report until the window closes. Opening the window no
  longer waits for a report nobody may ask for. The report's telemetry figures
  describe that first call, not the moment the window opened.

- **Fixed: a linked worktree inside a workspace is no longer indexed
  (2026-11-05).** Discovery, the name scan and the file watcher now skip it
  whatever the ignore rules say, so a worktree under `.claude/worktrees/` no
  longer adds a copy of its branch to the workspace's documents. Submodules and
  ordinary nested repositories are unchanged.

- **Changed: a linked worktree is told which workspace to name (2026-11-05).**
  A recall or `explore_link` from an unregistered worktree of a registered
  checkout used to suggest `daecore add`, which would index a second copy of a
  folder that may soon be gone. The notice now names the workspace the worktree
  came from. The request stays unresolved until the caller names it.

- **Changed: `inspect` shows a memory's whole history in one call (2026-11-05).**
  `include: ["lineage", "bodies"]` now returns the wording of every other memory
  in a correction history, earlier or later, not only the immediate neighbours.
  Every corrected item's `history` cue names that call, and `more` offers
  `bodies` only when other wording exists. A corrected item's summary no longer
  has `complete`, which read as true for a partial history; it carries
  `older_history: true` when a chain continues past the steps shown. The
  `related_bodies_total` field is gone. Reading a history now takes time in
  proportion to that memory's own history, however many corrections the store
  holds.

- **Fixed: recall says when an end date leaves records out (2026-11-05).** Date
  filters read when text was saved, so a past `recorded_to` also leaves out
  replacements and write-ups saved later. Such a recall now carries a
  `later_records_excluded` notice, and the tool description says what the dates
  mean.

- **Fixed: two refusals agents could not act on (2026-11-05).** A `workspaces`
  choice sent with its quotes now reads as the word inside them. A refused
  citation now says what to do next: cite the replacement `inspect` shows, find
  a changed passage again, or cite other current evidence.

- **Fixed: a busy Daecore no longer reads as stopped (2026-11-04).** When Daecore
  was too busy to answer its identity check within a second, commands treated it
  as not running: `status` said so, `refresh` and `sync` skipped the restart that
  applies their change, and installing the classifier ended with a false warning.
  A listener that takes the connection and then runs out of time now counts as
  running and busy. A closed port or a failed identity proof still reads as
  stopped.

- **Changed: a new installation runs without the classifier (2026-11-04).**
  Daecore now installs two models by default. No test showed that labels help
  agents, and the classifier added a download of about 460 MB. Installations
  that already have it keep it. To add it, run
  `daecore update --models --classifier install`. The
  `daecore setup --without-classifier` option is gone, and agents are no longer
  told to browse by label before risky work.

- **Fixed: a slow read no longer takes Daecore down for every session
  (2026-11-04).** A read that ran past its 30-second deadline had five seconds
  to finish before the daemon exited, which dropped every connected session and
  its loaded models for over a minute. A late read now has a minute to finish;
  its caller still gets the timeout on time, and a read that never finishes
  still ends the daemon. A late write keeps five seconds. When set,
  `DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC` applies to both. A timeout record now
  names the step the call was stuck on.

- **Fixed: an update that fails during recovery says so once, naming the step
  that stopped (2026-11-04).** When an update failed while finishing an
  interrupted one, the failure was blamed on the recovery as a whole, and one
  already shown was told a second time with a crash log. It now names the step
  that stopped and is told once.

- **Changed: every part of Daecore agrees whether a process is running
  (2026-11-04).** Status, the relay, index builds and the connection list each
  had their own check, and they could disagree. A process now counts as gone
  only when the system confirms it exited. So `daecore status` stops showing a
  daemon that exited while another program held on to it, and an update whose
  owner exited stops looking in progress. A process Daecore may not inspect
  counts as running, so a restricted client waits instead of acting as if it
  had stopped.

- **Fixed: Linux keeps recognizing a running process when the clock changes
  (2026-11-04).** A Linux start time depended on the wall clock, so correcting
  the clock could make a live service or model process look like a different
  one, and `daecore status` could stop counting the service. Daecore now
  identifies a Linux process by the kernel's boot id and start ticks, and
  status checks the service against the start it published. Windows and macOS
  start times never moved, so their records are unchanged.

- **Fixed: uninstall finishes in one run on Windows (2026-11-04).** The
  managed runtime ran the uninstall and could not delete itself, so a purge
  stopped with files left behind and asked for a second run. The runtime now
  stays whole until the command ends, and the launcher, which runs from
  outside it, removes it and, after a purge, the empty home. If a file stays
  busy, the command names the folder that remains and what to do.

- **Changed: a false integrity alarm no longer needs a restore
  (2026-11-03).** A page breach now needs SQLite's own read of a store to
  fail, because the raw page check also fails on healthy pages: one a
  checkpoint is writing, one the write log replaces, and a free page. A fault
  of the machine, such as a full disk, is no longer a breach. Daecore closes
  an open page breach itself once the ledger proves whole and every store
  reads without damage, and records the closing beside the opening. `health`
  reports a breach that is refusing reads, and while one is open Daecore keeps
  every checkpoint and takes no scheduled ones. Ledger and signature breaches
  still need a trusted restore.

- **Changed: indexed documents are never archived (2026-10-30).** Every
  indexed document is searchable: folders named `archive` or `archived`, an
  opening status such as superseded, a workspace `[archive]` table and a
  source's `sealed = true` no longer hide anything. To keep a document out of
  search, ignore it in `daecore.toml` or `.gitignore`; a leftover `[archive]`
  table or `sealed` key is reported as an unknown key and ignored. `browse`
  and `fetch_stats` lose the `archived` filter, `health` loses its `archive`
  block, `status` and `sources` count every passage, and the `history` option
  of `inspect` and `explore_link` now reaches retired memories only.

- **Changed: a quoted citation is flagged only when its own text changes
  (2026-10-30).** A citation with a `target_quote` into a document now reads
  `modified` only when the quoted words or their spacing, the 32 characters
  beside them or the headings above them change, not after any edit
  elsewhere in its section. A quote is stored as the document spaces it, so
  one typed with other spacing is judged the same way, and a re-indented
  quoted code example is still flagged. A citation already stored with other
  spacing keeps its section rule until it is cited again. The index rejudges
  every citation's status after the update.

- **Changed: a note is there or gone, and cites nothing (2026-10-30).** An
  `annotate_memory` edit overwrites a note and a withdrawal deletes it; no
  earlier version is kept, so neither can be undone. Each note has its own
  `note_id`, which `annotate_memory` takes with `note_revision` in place of
  `annotation_event_id` and `annotation_revision`. A note no longer takes
  citations: it links to other items only by mentioning their ids, so
  evidence belongs in the memory's own citations, and a `support` repair no
  longer names an owner. Notes stay on a retired memory and return with it on
  revert; on an imported memory they are deleted when their section's text
  changes or the section goes. `recent_context` lists a memory whose note was
  added or edited as `annotated`, showing that note instead of the memory's
  words; a withdrawn note leaves no entry. The store schema is 27 and the
  index schema 33, so a store at 26 needs a one-time conversion before it
  opens.

- **Changed: JSON results carry one version each (2026-10-29).**
  `search --json`, `status --json` and the MCP `inspect` links view no
  longer repeat a version inside each result's evidence, the request a
  search reply repeats, an inspection or the execution profile; check the
  top-level `schema_version`, or `tool_contract_version` for MCP replies.
  `search --json` is now version 12, `status --json` version 18 and the
  MCP tool contract version 10, so connected agents should reconnect after
  updating.

- **Changed: `remove --json` names its command `remove` (2026-10-29).** The
  result now reports `"command": "remove"` instead of the retired
  `unregister` name, at schema version 3. Restore's recovery policy also
  carries the current `memory restore` name, so a restore interrupted under
  an earlier version must be recovered with that version before updating.

- **Changed: agents keep task progress out of memory (2026-10-29).** The
  `remember` description and the continuity instructions now say memory is
  not a task log: the progress, status and next steps of work in hand stay in
  its own record, such as version control or a plan document, and a value
  another readable source keeps current, such as a version number in code, is
  named rather than copied. For work that continues later, agents save the
  decisions, constraints and open questions it will need. The next update
  installs the new instructions in each connected host's instruction file.

- **Changed: declared sources select files with one `files` list
  (2026-10-29).** A workspace source now names one file or folder in `path`,
  and a folder lists the files it takes in `files`, read as `.gitignore` lines
  placed in that folder: `files = ["*.md", "!drafts/**"]`. `glob`,
  `path_glob`, `recursive` and `exclude_globs` are removed. A folder source
  without `files` is refused, so a table still written the old way stops with
  an error instead of taking different files.

- **Changed: archive settings use one `patterns` list (2026-10-29).** The
  workspace `archive` table replaces `sealed_globs` and `live_globs` with
  `patterns`, read as `.gitignore` lines from the workspace root: a line
  archives what it matches, and a `!` line keeps a file current over every
  other archive rule, such as an `archive` folder name. A source's
  `sealed_globs` is removed; `sealed = true` remains. Archive patterns follow
  the repository's case setting instead of always matching case.

- **Added: editing a `.gitignore` rescans its workspace (2026-10-29).** When
  automatic sync is on, a change to a `.gitignore` file or `.git/info/exclude`
  inside a workspace now queues a background rescan of that workspace, as a
  `daecore.toml` edit does, unless the file sits in a folder discovery skips.
  Each workspace's admission receipt records the ignore files its scan read,
  so an edit made while Daecore was stopped, or to your global excludes file,
  is rescanned at the next start; a new `.gitignore` in a folder that had none
  waits for the next `daecore sync` or rebuild.

- **Improved: workspace scans run about three times faster
  (2026-10-29).** A scan now resolves only folders that are links or
  junctions, since only those can lead outside the workspace, and builds each
  path from its folder's path instead of recomputing it. Discovery over a
  554,000-file tree in 72,000 folders fell from 42 to 12 seconds with the
  folders in the disk cache; when they are not, listing the folders still
  takes minutes.

- **Changed: discovery follows each repository's ignore files
  (2026-10-29).** Automatic discovery now skips what the workspace's git
  repository ignores, through its `.gitignore` files, `.git/info/exclude` and
  your global git excludes file, before applying the `daecore.toml` patterns,
  which can bring a path back with `!`, such as `"!.agents/"`. Matching follows
  the repository's `core.ignoreCase` setting, a nested repository applies its
  own rules, and Daecore reads these files itself without running git. The
  built-in list of evaluation folder names that discovery skipped, such as
  `private`, `corpus` and `datasets`, is removed: an evaluation folder is
  discovered like any other unless an ignore rule excludes it. At the next
  sync, documents in folders a repository ignores leave the index unless a
  pattern brings them back.

- **Changed: ignore patterns match exactly like `.gitignore` lines
  (2026-10-29).** The `[ignore]` and workspace `ignore` patterns in
  `daecore.toml` now follow git's rules. A pattern with a `/` at its start or
  in its middle matches only from the workspace root, so `scripts/build/` no
  longer matches `tools/scripts/build/`. A `!` pattern can no longer bring
  back a path inside an excluded folder: bring the folder back first, as the
  configuring guide shows. Escapes, trailing spaces, character classes and
  `**` also behave as in git 2.52 and later, where a `**` that follows other
  characters, as in `a**/b`, stays within one name. At the next sync,
  documents the new rules exclude leave the index and documents they no
  longer exclude join it.

- **Improved: workspace scans keep only document files in memory
  (2026-10-29).** A scan still visits every file and counts it against the
  1,000,000-file limit, but it now holds only the files discovery can index
  instead of every file it visits; holding every file took about 1.9 GB on
  an 849,000-file tree.

- **Changed: Doctor and status no longer report an old host relay
  (2026-10-29).** The finding that a host relay predates transport
  authentication, and the status note asking for a reconnect, are gone with
  the request counter behind them. Requests without a credential are still
  refused, and health still reports how many were refused.

- **Changed: one index version, checked before the served index is read
  (2026-10-29).** Status, sources, file watching, correction and citation
  checks, removal and refresh planning now refuse an index another layout
  version wrote and name `daecore refresh --all`, instead of reading
  structures they could misinterpret. The index carries one version for
  everything it saves; its source manifests, discovery inventories,
  ingestion reports and record texts no longer have versions of their own.
  The index version rises to 32, so the next update rebuilds the index once,
  and a pending transfer receive request from an earlier version is refused.

- **Fixed: an update stops before switching when the new runtime cannot
  read a saved file (2026-10-29).** Before switching, `daecore update` now
  has the new runtime read every saved file it accepts at only one version:
  settings, the workspace registry, agent memory permissions, the
  automatic-sync choice, the memory store, integrity state, the erasure
  ledger, and the classifier installation, execution profile, corpus pause
  and setup records. A file it cannot read stops the update with that
  file's path, and the active runtime stays as it was. Before, only the
  integrity state and erasure ledger were checked, so an update could switch
  to a runtime that could not open the memory store.

- **Fixed: Daecore can stop its daemon on every platform (2026-10-29).**
  `daecore disable`, `restart` and `update`, and maintenance that needs the
  daemon stopped, now ask the drained daemon to exit through an
  authenticated request, and send a stop signal only if it is still running
  35 seconds later. Before, a drained daemon never exited on its own, and
  Daecore sends no stop signal on macOS, so these commands could not stop
  it there.

- **Fixed: Windows runtime switching where symbolic links are allowed
  (2026-10-29).** Daecore now always records the selected runtime on Windows
  in a small text file, never a symbolic link. Where symbolic links are
  allowed, such as with Developer Mode on, the next switch could fail, and
  the link read back with a `\\?\` prefix: a rollback refused its own
  runtime as foreign, and runtime cleanup could remove the selected runtime.
  Restore, cleanup and home relocation now compare such paths by location.

- **Changed: an unusable search index makes Daecore unavailable
  (2026-10-29).** When the published index cannot serve both semantic and
  keyword search under the installed models, because its vectors come from
  another model or embedding identity, a search lane is missing or damaged,
  or its layout is not current, every memory and search tool now refuses
  with `index-fault` and names `daecore refresh --all`. Before, a model or
  lane mismatch answered from keyword matching alone, and a non-current
  layout refused only the requests that read the index. `health` reports
  Daecore unavailable, Doctor names the same repair, and live reindexing
  and automatic rebuilds after a policy edit stop until that repair; service
  resumes once a valid index is published. A query embedder that fails at
  run time still falls back to keyword matching.

- **Changed: keyword-only recall returns at most 3 results (2026-10-28).**
  When the query embedder cannot run, so keyword matching alone finds the
  candidates, recall now returns up to 3 unconfirmed results instead of 10,
  even if the reranker orders them. A recall that only skips the reranker
  still returns up to 10.

- **Fixed: a busy model queue no longer drops semantic search from recall
  (2026-10-28).** When another Daecore process kept the shared model queue
  busy for more than two seconds, a recall could fall back to keyword
  matching alone. The query embedding now waits for its turn until 10
  seconds before the request deadline, and the memory reading that sizes a
  model batch no longer waits at all, so contention skips only the reranker.
  A queue that stays busy past that point still leaves a recall to keyword
  matching, rather than letting it time out.

- **Changed: a workspace scan can visit up to 1,000,000 files
  (2026-10-28).** The scan behind discovery and recursive declared sources
  now stops at 1,000,000 files or 500,000 directories outside excluded
  folders, up from 200,000 and 100,000, so larger workspaces publish. A scan
  near the limits takes minutes and about 2 GB of memory; one that still
  reaches a limit keeps the last complete index.

- **Changed: plain `.txt` files and logs need a declared source
  (2026-10-28).** Automatic discovery covers Markdown, text markup
  (reStructuredText, AsciiDoc and Org), PDF, Word and PowerPoint files, the
  same in every folder; evaluation folders no longer take narrative `.log`
  files automatically. Plain `.txt` and `.log` files join HTML, CSV, JSON,
  JSONL and NDJSON as formats indexed only from a declared source, because
  copied corpora, generated text and run logs usually arrive in them.
  Discovered `.txt` and `.log` files leave the index at the next sync; the
  files themselves stay in place.

- **Changed: the memory database no longer keeps query text (2026-10-28).** A
  delivered-query record says when, with which focus and for which agent a
  recall was answered, and which results it delivered, but not what was asked;
  `inspect`'s `delivered_queries` rows lose their `query` field. The query log
  remains the one record of queries, on by default and kept until you delete
  its files. The store schema is 26, so a store at 25 needs a one-time
  conversion before it opens.

- **Fixed: a correction no longer leaves its replacement citing what it
  retires (2026-10-28).** When `correct_memory` reuses an existing memory whose
  body or note already cites a target, it is refused as
  `citation_target_unavailable` with that edge and the tool that removes it,
  instead of committing a citation that reads `gone` at once. The citation
  argument now says to cite only what the text rests on and to mention, not
  cite, a memory it replaces or overturns.

- **Changed: one tool corrects memory, and replies use memory terms
  (2026-10-28).** `supersede_memory` and `merge_memories` are replaced by
  `correct_memory`, whose `operation` is `replace`, `retire` or `merge`. Each
  target carries the `memory_revision` the agent read, and a request whose
  shape does not fit its operation is refused before any write. Reply fields
  are renamed: `neighbors` and `closeness` to `related_memories` and
  `similarity`, `outgoing` to `outgoing_links`, `roles` to `labels`,
  `invalid_at` to `retired_at`, `by` to `action_by`, `selection` to
  `relevance`, and inspect's `continuation` and `of` to `cursor` and `root`;
  the `similar_memory` notice is now `near_duplicate`. Only arguments without
  a default are required. Each tool description states its arguments,
  replies and refusals in at most 4,000 characters, and the instruction block
  adds common routes. The tool contract is version 9. The continuity
  constitution's digest changes, so installed host renderings need a refresh.

- **Changed: store format 25 names retry receipts by operation
  (2026-10-28).** A saved retry receipt names a stable operation, such as
  `memory.correct`, instead of the public tool, so renaming a tool no longer
  changes the store format. A format-24 store opens only after a one-time
  external conversion. The conversion clears saved retry receipts, which last
  an hour, so a retry afterwards runs fresh, and it folds the retired tools'
  usage counts into `correct_memory`. Records, events and edit tokens stay
  unchanged.

- **Added: `daecore memory correct` (2026-10-28).** Operators can replace,
  retire or merge owned memory from the terminal, with the same checks and
  single transaction as the `correct_memory` tool. It shows the current text
  and any reused replacement, then asks before applying; the checks that can
  refuse a request run before the prompt. `--yes` skips the prompt, and
  `--json` requires `--yes`. A rerun within the hour reports the first result,
  and the output names the `daecore memory revert` command that undoes it.

- **Changed: recall keeps its top ten results whole (2026-10-28).** The
  first ten results arrive whole and each later one as an excerpt of about
  500 bytes, marked `shortened` with its full length, which `inspect` reads.
  The 40 KB reply cap and its rank-ordered shortening still apply to the top
  ten, and the CLI still prints every passage whole. A recall that returns a
  full 20 results suggests an exact `browse` search in `next`.

- **Fixed: document extraction runs on macOS (2026-10-28).** macOS refuses a
  memory limit below what a process has already mapped, so the decoder could
  not start and every PDF, Word, PowerPoint and HTML file failed. The 512 MiB
  limit now counts what the decoder maps after it starts. Daecore on macOS
  also needs a Python whose SQLite module can load extensions, which the
  python.org installer's builds cannot; see the platform limits.

- **Changed: internal handoffs are confined to their receivers (2026-10-17).**
  Child processes inherit ordinary configuration without stale launch markers.
  Daemon startup, update convergence and seed hints validate their existing
  attempt, transaction, lock and runtime evidence before using a handoff.

- **Changed: test controls require an explicit test launch (2026-10-17).**
  Ordinary runs ignore weak-key fallback and crash injection, including wheels
  built from local source. The test suite and installation verifier use a live
  test lease. The runtime-mismatch environment bypass and editable-setup alias
  are removed; deliberate source setup still uses `--allow-editable-runtime`.

- **Changed: environment values and CLI diagnostics are explicit (2026-10-17).**
  Boolean environment values accept only `1`, `0`, `true` and `false`, ignoring
  case and surrounding whitespace; invalid or empty values refuse instead of
  selecting a default, and the daemon refuses to start with one. Use `--debug`
  for CLI tracebacks and `--help --all` for advanced commands; `DAECORE_DEBUG`
  and `DAECORE_SHOW_DEV` are removed. The environment reference separates
  everyday and troubleshooting variables and omits internal and test controls.
  Remaining `DAECORE_MEMORY_HOME` reads are removed; `DAECORE_HOME` selects the
  installation.

- **Changed: the workspace registry is `workspaces.toml` (2026-10-17).**
  The machine-written workspace list is distinct from operator settings in
  `daecore.toml`. A leftover `config.toml` is refused and names the required
  manual rename with the daemon stopped, including when both files exist.
  Registry contents and settings identities stay unchanged; no migration or
  index rebuild runs for the rename.

- **Changed: query logging, update checks and GPU headroom are settings
  (2026-10-17).** Use `[query_log] enabled`, `[updates] check` and
  `[resources] gpu_reserve_mb` in `daecore.toml`. The daemon applies changes
  at its next start; `status` reports when a restart is needed. Standalone
  commands read update and GPU settings when they start. The reserve is
  extra headroom in MiB beyond measured GPU use by other programs. Disabling
  query logging stops future entries after restart and keeps existing
  history. `DAECORE_QUERY_LOG`, `DAECORE_UPDATE_CHECK` and
  `DAECORE_VRAM_RESERVE_MB` no longer have an effect; the query-log path and
  RAM reserve overrides remain available. Retired settings names remain
  reported and ignored even when they resemble a new name.

- **Fixed: CLI search shares the tool execution deadline (2026-10-17).**
  Starting and attaching the daemon no longer consumes search time. The
  daemon enforces the same 30-second deadline as MCP tools, and the CLI
  allows 45 seconds for its response. Timeout and capacity failures return
  a retryable error and exit 1; late work retains its resources until it
  finishes or the daemon exits after the containment grace.

- **Changed: one fixed tool deadline and rate limit (2026-10-16).** Every
  agent tool call ends after 30 seconds, and each agent session may call a
  tool at most 180 times a minute, whichever process started the daemon;
  before, a daemon a command started allowed only 60. The `[mcp]` settings
  table, `DAECORE_MCP_TOOL_TIMEOUT_SEC` and `DAECORE_MCP_RATE_LIMIT_PER_MIN`
  are gone; a file that still has `[mcp]` keeps working, and `status` and
  `doctor` list it as ignored. Setup no longer writes the rate limit into
  agent configurations and gives Codex a 60-second limit of its own, so
  Daecore's timeout reply reaches it first; `daecore setup` refreshes them.

- **Changed: an invalid settings file keeps the last accepted settings
  (2026-10-16).** A bad value in `daecore.toml` no longer stops commands or
  a starting daemon, and never falls back to a default that could reverse a
  choice: Daecore uses the copy it last accepted, `daecore.toml.last-valid`,
  until the file is fixed. `daecore status` and `daecore doctor` name the
  file, the setting and the problem; doctor's stored record leaves out the
  value. Index builds, `daecore add`, `daecore setup` and `daecore update`
  refuse until the file is valid, and automatic indexing pauses as before. A
  successful `daecore setup` keeps the settings it applied as that copy.

- **Fixed: the daemon starts on the port setup gave every host
  (2026-10-16).** When no running daemon or `DAECORE_DAEMON_PORT` names a
  port, commands that start the daemon, and a bare `daecore serve`, use
  `[setup.daemon] port` from `daecore.toml`, the port hosts were set up to
  reach, instead of the built-in 7424. A port outside 1 to 65535 is a
  settings error that names the key, and a failed bind says where to change
  the port.

- **Changed: four tuning tables leave the settings file (2026-10-16).**
  `[index]`, `[live_reindex]`, `[memory]` and `[maintenance]` are no longer
  settings; a file that still has them keeps working, and `status` and
  `doctor` list them as ignored. The index always lives in the Daecore home
  (`DAECORE_HOME` moves it with the rest of the installation), the file
  watcher's timing and the similar-memory hints use the release's values,
  and artifact cleanup always runs unless `DAECORE_ARTIFACT_PRUNE_DISABLED`
  stops it.

- **Changed: settings ignore keys this release does not use and catch
  misspellings (2026-10-16).** A key in `daecore.toml` that this release
  does not read, such as one an older release used, no longer stops
  Daecore: it is ignored, and `daecore status` and `daecore doctor` list it
  by its full path. A key that looks like a misspelling of a real key in the
  same table, such as `keep_runing`, is an error that names the key it
  resembles, because ignoring it could silently reverse a choice. Sources
  drop `purpose`, `examples` and `embedding_eligible` (every source is now
  classified) and `[setup.daemon]` drops `bind_host`; files that still
  carry them keep working. Status also reports an invalid settings file
  with its reason. `status --json` is schema version 12, with a `settings`
  section.

- **Changed: the full model test also runs the classifier (2026-10-16).**
  After proving where the classifier runs, the test loads it the way the
  daemon does and classifies one text on the CPU, so a broken classifier
  fails the test before an update switches over. This added about 3
  seconds in a measurement; an update that reuses the last test is
  unaffected.

- **Changed: updates build and install with uv alone (2026-10-15).** New
  runtimes no longer carry pip. The uv that ships with Daecore builds a
  source update's wheels on the runtime's own Python, installs every
  package and checks dependencies; building the Python package took 1 to 5
  seconds instead of 5 to 10 in a measurement. Package installs follow
  uv's index settings (`UV_INDEX_URL`, `uv.toml`), not pip's configuration.
  Without uv, an update stops before anything changes and asks for a
  reinstall.

- **Changed: background health checks no longer grow the assurance ledger
  as stores grow (2026-10-15).** Running totals such as records checked
  are now measures, kept apart from the fault counts that describe health,
  so a growing store leaves an unchanged check as a cheap heartbeat instead
  of a new permanent record. A smaller ledger keeps backups and Doctor
  fast. Doctor's JSON shows the totals as `measures` on each check and
  provider.

- **Changed: `daecore doctor --json` uses schema 6 (2026-10-15).** Doctor
  runs one full check, so the constant `tier` field is gone and a busy
  check reports `doctor_scan_busy`. Doctor runs are recorded as
  `daecore.cli.doctor`; earlier records still show as doctor.

- **Changed: an update skips the model test when nothing the test covers
  changed (2026-10-15).** When the models, the Daecore code the
  model test runs (the terminal display, the daemon, the health checks and
  other code the test never runs no longer count), the packages that run
  it (ONNX Runtime, FastEmbed, tokenizers, NumPy and their kin) and every
  package those depend on, the execution profile and the GPU all match the
  last update, every model passed its test then and none has been marked
  failing since, an update only records the new version's claim on the
  model files. This saves the 15 to 20 seconds of file checks and test
  runs. `daecore update --models` still tests every model.

- **Fixed: a few unclassified memories no longer reclassify everything
  (2026-10-15).** An update now reclassifies only the memories and
  documents the current classifier has not already classified, and every
  document only when the classifier changed. Before, one memory saved
  while the classifier was unavailable made the next update reclassify
  every memory and document, which took minutes on a large store. Inside
  an update, reclassification no longer makes its own copy of the memory
  store, because the update's checkpoint already holds it.

- **Changed: the wordmark sits inside the closing result (2026-10-15).**
  After a successful update or setup in a terminal, the wordmark, now
  `D A E C ◈ R E`, appears inside the result, directly above the Version
  line, instead of after it. Setup's result now shows the installed version,
  including in captured output. In a terminal, setup's verdict follows
  the version on its own; captured output keeps the diagnosis on the
  verdict line.

- **Changed: health checks and session renewals no longer fill the event
  log (2026-10-15).** Successful health checks and agent-session renewals,
  which arrive every few seconds, no longer write events; failures,
  refusals, error answers such as an expired session, and calls slower
  than one second still do. They had filled about half of Daecore's event
  log and pushed other records out.

- **Changed: updates repeat less work (2026-10-15).** The backup before an
  update proves the assurance ledger once, while reading the database it
  copies, then checks that the copy holds exactly that state instead of
  proving it again; a ledger proof reads each record once; the assurance
  database is fingerprinted once; and reopening after the update reads the
  stores once instead of twice. On a copy of a real installation the
  backup took 18.5 seconds instead of 56.5. Explicit and scheduled backups
  still prove their copies independently.

- **Changed: updates keep answering reads while they back up
  (2026-10-15).** Each successful update now keeps its own timings in its
  receipt, so the next update can serve recall, browse, inspect, timeline
  and health while it backs up, however busy Daecore's event log has been.
  The first update after this one still pauses reads, because earlier
  receipts hold no timings. Updates record how long each step takes, so a
  slow update shows where its time went.

- **Changed: `daecore memory restore` lists checkpoints (2026-10-14).** With
  no argument it lists the checkpoints Daecore keeps, newest first with when
  and why each was made, and you pick one before the usual preview and
  approval. A checkpoint that cannot be read is named but never offered.
  Without a terminal it lists them and asks for a name; `--json` returns the
  list. A checkpoint name works as well as a backup folder.

- **Fixed: folder-permission problems name the folder and the fix
  (2026-10-14).** `status` and `doctor` now say exactly why Daecore will not
  write to its home folder: other accounts can change it, another account
  owns it, it is reached through a link, a folder above it is open to
  others, or Daecore cannot open it. When your account owns the home and
  only other accounts' access is wrong, the fix is `daecore setup`: its
  first step offers to make the home private to your account (`--yes`
  approves). A command refused because Daecore's control folder, or a record
  in it, is open to other accounts now names it and the fix, instead of
  reporting "Daecore maintenance is active", and `status` shows the same.

- **Changed: `daecore update --models` repairs the models (2026-10-14).** It
  verifies every model file, downloads any that is missing or damaged, tests
  each model and restarts a running Daecore to load them. It changes no code
  and needs no update source, so every installation can use it. Every model
  message now says `fix: daecore update --models`, and the hidden
  `daecore models prepare` command is removed.

- **Fixed: an update stops before a model download that cannot fit
  (2026-10-14).** When the models an update needs do not fit on disk, the
  update now refuses before downloading anything and says how much space to
  free. It runs no cleanup first, so the update's own recovery copies stay
  in place. `daecore update --models` is different: it uses setup's model
  step, which runs the daily cleanup before it refuses.

- **Changed: plain notices when Daecore is off or not ready (2026-10-14).**
  The MCP relay, its launcher, the server and the command line now use the
  same plain sentences when Daecore is turned off, cannot read its on/off
  setting or is not ready, each ending with the command that helps.

- **Changed: clearer `status` (2026-10-14).** `status -v` lists tool calls
  busiest first, shows one model placement when a model's jobs agree, and
  leaves the daemon's own `serve` run out of recent work. Its footnotes say
  which folders disk use measures and that tool times exclude network
  delivery. Status and the add, remove, enable and disable screens spell
  folders the way your system does.

- **Fixed: database and model errors are named (2026-10-14).** A database
  or model runtime failure that read "unexpected error" now says "database
  error" or "model runtime error".

- **Changed: steadier help and plainer messages (2026-10-14).** Group help
  lists commands in a fixed order (memory: backup, send, receive, revert),
  and each command lists its own options before `--dry-run`, `--yes` and
  `--json`; exit codes wrap only between codes. Root help points to
  `status -v`, `update`'s help line reads "Update Daecore, or repair the
  current version", and Doctor ends each finding with a `fix:` line.
  Messages and docs read more plainly, for example `daecore add <path>`.

- **Changed: `daecore store relocate` is now `daecore relocate`
  (2026-10-14).** With `store prune` gone, the `store` group held only
  this command, so it moved to the top level and the group was removed.
  Refusals that need it print the new spelling.

- **Changed: a memory holds at most four notes (2026-10-14).** The
  four-note limit now applies everywhere: stored memories, transfers and
  native imports, which kept up to 16 notes written before the limit.
  A memory's archived-note summary keeps its newest four, and every note
  version stays in its history. A memory stored with more than four notes
  no longer loads, so withdraw the extra notes before updating.

- **Changed: memories earn lifecycle credit more easily (2026-10-14).** A
  memory returned among the first ten results of a written recall response
  now earns lifecycle credit (it was the first five), and credited returns
  on two distinct days in one active period make it long (it was three).
  Returns at ranks 6 to 10 before this change stay uncredited.

- **Removed: `daecore store prune` (2026-10-14).** When setup's model
  step finds too little disk space, it now runs the cleanup the daemon
  runs every day, recorded in `~/.daecore/prune_audit.jsonl`, and checks
  again. If space is still
  short, it says how much to free. The separate cleanup command is gone.

- **Fixed: a failed update keeps its traceback (2026-10-14).** When the
  update stops on an error, its full traceback is now added to
  `~/.daecore/cli-crash.log`, as a command crash already was, while the
  screen still shows the one-line cause.

- **Changed: disabling a workspace writes nothing inside it (2026-10-14).**
  `daecore disable <workspace>` used to leave a `.daecore/disabled` file in
  the workspace folder. Each disabled workspace now has a marker under
  `~/.daecore/disabled-workspaces/` instead, which the MCP relay and the
  command line read. A workspace disabled before this change stays
  disabled in the registry; run `daecore disable <workspace>` again to
  write its new marker, and delete the old `.daecore` folder if you like.

- **Removed: `status --project-root` and `disable --reason` (2026-10-14).**
  Status reports on the current folder, and its workspace rows already show
  each workspace's state. The disable reason was saved but never shown.

- **Changed: messages say what went wrong, not the Python error type
  (2026-10-14).** Errors, reasons and notes that Daecore shows or records
  for people now give only the problem, without a class name such as
  `PermissionError:` in front. Where a message must not carry an error's
  details, such as a model check, a store check or a transfer, it names a
  plain cause like "permission denied" or "timed out". Daemon logs, and
  fields that record the error type for tools, keep the type.

- **Fixed: permission refusals say what to change (2026-10-14).** When
  another account can change or owns a folder Daecore keeps private,
  Daecore says so in plain words, shows the folder on its own line, and
  ends with the fix: remove that access, then run the command again. This
  covers the model folder during `update` and setup and any command that
  stops on such a folder. Before, the message read "control
  path has untrusted write access" and named no fix.

- **Changed: tidier closing screens (2026-10-14).** A failed update that
  restored the previous version puts the command that brings Daecore back
  on its own `fix:` line. In a colour terminal, commands inside messages
  show in the accent colour instead of backticks. Setup no longer lists
  diagnostics twice, and the tagline under the wordmark appears only after
  a device's first setup. A refused pause names Daecore once, and every
  `status` state is lowercase.

- **Changed: long commands name what they act on (2026-10-14).** The first
  line of `update`, `setup`, `uninstall`, `add`, memory backup, restore and
  transfer, and the other long commands now names that run's target instead
  of repeating the command: for example, the folder an update comes from or
  the workspace being added. An update shows one result row where it used to
  show separate prepared, applied and verified rows. `restart`, `enable` and
  `disable` end with a single result line.

- **Fixed: live progress rows stay in place and line up (2026-10-14).**
  Live rows used to fill the terminal to one column short of its edge. On a
  wide terminal their timer sat far to the right of finished rows, and on
  some terminals each redraw wrapped and left a copy of the row behind. Live
  and finished rows now end at the same column, and on a narrow terminal live
  rows leave at least two columns free. Closing lines move one column left
  to match.

- **Changed: status shows agents, saved memory and the last update
  (2026-10-14).** Status adds the agent sessions connected now, the latest
  tool call and the last day's calls, saved memory split into long- and
  short-term, and how the last update and backup ended. Those two rows fill
  in the next time each command runs. Sources and status report the same
  searchable file and chunk counts, and files kept for review no longer count
  as problems. `status --json` is schema version 11 and `sources --json`
  schema version 3.

- **Changed: clearer setup, restart and search screens (2026-10-14).** Setup
  and restart end like every long command, with one result line; restart's
  says whether it started Daecore or restarted it. After its result, setup
  shows the wordmark in a terminal and a Next block only when a step
  remains. Search shows each result as a card of up to six lines that
  reflows prose and keeps lists, code and labelled fields on their own rows.

- **Fixed: a failed update explains itself without a traceback
  (2026-10-14).** The update screen names the step that failed and its cause
  once, then says whether anything changed and what to run next. An update
  refused before any change says nothing changed; a rolled-back update says
  the previous version was restored and whether Daecore is serving it.
  `DAECORE_DEBUG=1` still adds the full traceback.

- **Changed: plainer wording in command output and help (2026-10-14).**
  Messages call the background service Daecore, start with a capital letter,
  group large counts with thousands separators, and show an error's message
  without its internal class name. Sizes use one style (B, KiB, MiB or GiB),
  and help is shorter and uses the same terms.

- **Changed: one progress style, and captured output that matches the
  screen (2026-10-14).** Every command shows work with the same spinner and
  progress bar; a bar counts items, adds the time left once the rate is
  steady and ends with the time taken. Output captured by an agent, a pipe
  or a log is the finished screen itself, without start lines or percentage
  milestones, and problems stay inside the command's frame with the path
  involved and a fix.

- **Fixed: restore repairs a damaged memory store (2026-10-13).** Doctor sends
  people to `memory restore` when a store is damaged, but restore refused to
  plan over a live store it could not verify. The preview now lists each damaged
  store and why, restore replaces it, and what the store holds once restore
  stops Daecore is copied to `~/.daecore/recovery/damaged-<id>/` rather than
  deleted. Checkpoint, identity and key checks are unchanged, and a busy
  database or exhausted memory is still a refusal, not damage. A store that
  verifies again, or whose erasure floor stops reading, after the preview
  needs a new preview. The erasure ledger is still checked
  against any erasure floor a damaged store can disclose. When a store is too
  damaged to disclose it, the preview says that memory erased after the
  checkpoint stays erased only if the erasure ledger still records it. The
  `--json` result is schema version 3: the preview adds `damaged_live_stores`
  (with `erasure_floor_unknown`) and the result adds `kept_aside`.

- **Removed: manual tier pins (2026-10-13).** Automatic promotion alone now
  decides whether a memory is short- or long-term. The developer-hidden
  `memory tier` command is removed without an alias, and inspection and search
  results no longer report a tier mode, so evidence inspection is schema 6 and
  the context packet schema 8. The encrypted store keeps its tier-mode column,
  always `auto`, until the next store-format change. A stored pin is refused as
  unreadable rather than treated as automatic: it belongs to neither tier, so a
  tier-filtered `forget` refuses until that memory is erased by reference.

- **Fixed: a new Daecore home is private, and an unsafe one is named
  (2026-10-13).** Folders Daecore creates for its home, locks and logs are
  owner-only wherever they would otherwise inherit write access for other
  accounts. Status and Doctor report `home_unsafe` when other accounts can
  change the home, it is reached through a link, or Daecore cannot open it,
  and Doctor names the repair. Commands no longer print raw logging notes
  about it.

- **Fixed: status and Doctor before setup (2026-10-13).** Before this account
  is set up, both name the one prerequisite, `daecore setup`, instead of its
  symptoms, and status writes nothing.

- **Changed: setup refuses a per-user pip installation (2026-10-13).** When
  Daecore was installed with `pip install --user`, setup, `setup
  --accelerator` included, stops before changing anything and names `pipx
  install daecore` or a virtual environment instead.

- **Changed: repair hints name exact values (2026-10-13).** A hint that
  repeats a value Daecore already knows, such as the accelerator mode just
  requested, names it exactly. Where you choose, the hint lists the accepted
  values in angle brackets, as in `daecore setup --accelerator
  <auto|cpu|cuda|vulkan>`; pasted unchanged, it fails to parse rather than
  running the first choice.

- **Fixed: large workspace builds (2026-10-13).** A complete workspace build
  parses each file under its own parser budget instead of one budget shared by
  every file, which had refused ordinary workspaces, and refuses, rather than
  truncates, more than 256 MiB of chunk text.

- **Fixed: `add` reports what happened (2026-10-13).** It reports a workspace
  root move that happened even when the rebuild after it fails, and a retried
  `add` no longer reports a pending catch-up as complete.

- **Fixed: Doctor separates real faults from unavailable resources
  (2026-10-13).** A recovery checkpoint is no longer reported as failed when
  only its temporary verification space was full, busy or owned by another
  account, and the runtime check no longer reports a missing runtime when
  provider discovery ran out of time on a slow start. Both are reported as not
  judged.

- **Changed: telemetry costs tool calls less (2026-10-13).** Usage counts keep
  one open writer instead of reopening their database for every call, and find
  their retention boundary by row id: 1.46 ms per call at 100,000 rows before,
  about 1.4 µs now. Log lines are appended through one write-only open, which
  Windows does not rescan.

- **Fixed: the any-host connection guide lists MCP arguments flat
  (2026-10-13).** The `args` of the MCP entry it shows were nested in an extra
  list.

- **Fixed: setup's wizard follows NO_COLOR and reports refusals
  (2026-10-13).** With `NO_COLOR` set, setup keeps its plain text workflow
  instead of the animated wizard, and a setup refused before its plan is
  shown ends as failed rather than cancelled.

- **Fixed: an interrupted relocation recovery can resume (2026-10-13).**
  Recovery copies land under a private temporary name first, so a copy cut
  short never leaves a partial file that a retry rejects as a conflict, and no
  existing file is removed to make room.

- **Fixed: memory transfers stay fast on large stores (2026-10-13).** The
  sender repeats its full erasure proof only after the erasure ledger changes,
  instead of reopening and checking the whole store before every chunk.

- **Changed: simpler CLI commands (2026-10-11).** Use `add` and `remove`
  for workspaces, `memory backup`, `memory send` and `memory receive` for
  memory custody, and `memory revert` for corrections. These replace `absorb`,
  `unregister`, the public `store` commands and `memory revert-correction`
  without aliases. Emergency restore is `memory restore`. Use `--version`,
  `--help` and `--debug`; the extra `version` verb and `--traceback` alias
  are retired. `reports` is removed: totals are in `status`, source details
  in `sources`, and diagnostic evidence in `doctor`. Existing renamed-command
  JSON contracts and operation identities stay unchanged.

- **Removed: DirectML runtimes are refused (2026-10-02).** DirectML, which
  0.1.0 offered through its `gpu-directml` extra and development builds used
  until Vulkan replaced it, is no longer read as a mode anywhere. A profile
  record naming it is unreadable, so serving holds the CPU floor until
  `daecore update --accelerator auto` repairs it; an update request naming it
  is invalid; and runtime identity, the provider verifier and the daemon's
  boot check refuse a runtime that offers DirectML whatever else it offers,
  while the indexing notice and doctor report it as unsupported and name the
  update that replaces it.

- **Removed: the `[training]` extra (2026-10-02).** It declared the
  fine-tuning and ONNX export toolchain that only the evaluation scripts use,
  and its pinned `transformers` and `sentence-transformers` releases carry
  published advisories. `eval/README.md` lists that toolchain for rerunning
  those scripts.

- **Fixed: the indexing notice describes a broken ONNX Runtime accurately
  (2026-10-02).** When ONNX Runtime cannot be imported, the notice says
  refresh will fail and names the repair instead of claiming detected GPU
  hardware and a CPU fallback, and a machine without a detected GPU is never
  told it has one.

- **Changed: a clearer classifier name (2026-09-30).**
  The public package is now `Daecore/gliclass-knowledge-classifier-v2`.
  The Hub rename preserves its history; the pinned model, five labels,
  calibration and thresholds are unchanged.

- **Changed: AMD and Intel GPUs run on Vulkan (2026-09-29).** Automatic
  resolution selects the CUDA hybrid for supported NVIDIA hardware on Windows
  or Linux x64, the Vulkan profile for a supported AMD or Intel GPU there, and
  the CPU profile everywhere else. Vulkan uses ONNX Runtime 1.24.4 with the
  `onnxruntime-ep-webgpu` 0.4.0 plugin. Under it, corpus embedding, bulk
  classification and reranking run on the GPU, while query embedding and
  memory-write classification stay on CPU; the reranker and the classifier
  carry Vulkan graphs beside their CUDA ones. An installed Vulkan runtime on
  NVIDIA hardware is kept; `daecore update --accelerator cuda` switches it.
  `--accelerator` accepts `auto`, `cpu`, `vulkan` and `cuda`.

- **Changed: compact IDs in MCP responses (2026-09-26).**
  Tools show 16 hexadecimal characters after each ID's prefix, extending
  colliding IDs until the displayed choices differ. Evidence text, source
  paths, headings, retained metadata and revision tokens stay exact.
  Stored references and retry records keep full IDs; agents can use the
  short form in later calls or choose a full ID when a lookup is ambiguous.

- **Changed: explore links from one starting item (2026-09-26).**
  `explore_link(root)` replaces `explore_links(roots)`. Start from one memory,
  passage, file or heading, using an ID or indexed file path. Unique short
  IDs resolve to the same evidence; ambiguous IDs return full candidates.
  Each item appears once along one shortest path. Existing depth, page and
  total-work limits still bound the walk; use a separate call for another
  starting item. File names such as `mem_notes.md` remain usable as paths.

- **Fixed: inspection checks access for full and shortened IDs (2026-09-25).**
  Source passages from disabled or removed workspaces cannot be inspected
  using either form of ID. An unreadable workspace registry produces a
  retryable error while owned memory remains inspectable. Ambiguous IDs
  return the full matching IDs so the agent can choose one explicitly.

- **Changed: note and citation edits accept shortened IDs (2026-09-25).**
  Annotation edits and withdrawals, and citation removals, accept a unique
  shortened ID within the selected memory. Ambiguous IDs are refused with
  full candidates. Saved notes, citations and events keep their full IDs.
  Revision checks still protect newer edits; a citation-removal retry can
  recognize the completed change even after the removed link is no longer
  active.

- **Changed: correction lookup reads only the matching history (2026-09-25).**
  Reverting a correction uses an indexed lookup instead of loading the whole
  event history. The MCP tool accepts a unique shortened correction ID;
  hidden records cannot create false matches or ambiguity. A colliding short
  ID is refused with full matching IDs so the caller can choose explicitly.
  Undo still checks every participant in a merge and refuses the whole
  operation if any target cannot be restored.

- **Changed: overlapping memory-write retries wait briefly (2026-09-25).**
  A retry can wait up to five seconds for the running call, shortened when
  needed to leave time for execution and the response. If that call commits,
  the retry returns its saved result without writing again; if it rolls back,
  the retry can perform the write. A call still waiting at the limit receives
  a retryable refusal.

- **Changed: link walks start from one item (2026-09-26).** `explore_links`
  is replaced by `explore_link(root, ...)`, which starts from exactly one
  returned id or indexed file path; another item takes its own call. Walks
  from several roots omitted links between them while reporting complete, and
  one busy root could spend the whole allowance. No alias remains. Hidden
  changes no longer set `links_changed` on a visible walk; bookkeeping-only
  index updates no longer retire browse, timeline or recent-activity cursors;
  health counts lasting stale citations only where the reader sees both the
  citing record and the cited scope.

- **Changed: MCP recall responses use one byte budget (2026-09-26).** The whole
  serialized response is bounded to 40,000 UTF-8 bytes, replacing the
  63,000-character evidence allowance; longest passages are shortened first
  and say so. Parser display headers are stripped by their stored length.
  Responses show ids as 16 hexadecimal characters, and every id input accepts
  a unique prefix of at least 8 characters among what the caller may see.
  `result_type` restricts recall to memory or source passages. Items carry
  `links` (memory) or `file_links` (a passage's file) only where
  they apply. Focus maps mark `possible` and `unlabeled` passages instead of
  the candidate coverage footer, and an unknown label no longer hides a known
  one; the inspection hint appears only when something was shortened,
  omitted or replaced. The per-recall `sealed_corpus_excluded` notice is
  removed; health lists archived source per workspace. The context schema is
  version 7. CLI search uses the same relevance threshold with a ten-result
  maximum, and returns complete selected passages and pending memory without
  the MCP excerpt limit. Its daemon response contract is version 5, with a
  16 MiB search-reply limit so JSON escaping can carry ten large memories.

- **Changed: declared types no longer skip classification (2026-09-26).**
  Frontmatter types, facet source names and detected trap-log shapes used to
  stamp sections without running the classifier. Every eligible section is now
  classified, and a declaration is kept as provenance (`declared_types`,
  `declared_by`); a source that opts out of classification keeps its
  declaration only as provenance, so its sections read as unlabeled. The
  facet contract is version 2, so the first full build after upgrading
  reuses no facet stamps and classifies every eligible section once; until
  then, unchanged declared sections keep their older stamps and read as
  unlabeled in focus maps.

- **Changed: tool contracts fit the selected host budgets (2026-09-26).** Claude Code
  cuts MCP tool descriptions at 2,048 characters by default, which removed the
  end of ten of the fourteen descriptions. Each description now fits, and each
  argument's meaning moved into the input schema. Guidance for saving memory
  is reconciled across the tool descriptions, agent policy, capability map and
  continuity constitution: save settled conclusions, keep proposals still
  being weighed in the conversation, and act promptly on explicit save
  requests, work another session must continue, and genuine corrections. The
  constitution's digest changes, so installed host renderings need a refresh.

- **Removed: unused intake-pressure overload marking (2026-09-26).** New writes
  and creation events no longer carry overload metadata. Existing stored
  overload metadata remains until the planned external conversion removes it.

- **Added: safe retries for memory writes (2026-09-22).** Repeating an
  identical call to one of the six memory-writing MCP tools (same arguments,
  agent and workspace) within an hour returns the original committed outcome,
  marked as a replay, without repeating events or lifecycle effects. Agents
  pass no retry key. A call still running when the hour ends writes nothing
  and is refused as retryable. Staged corrections and their outcome commit
  together.
  Replay preserves original attribution, discloses changed availability and
  withholds erased or inaccessible identifiers. The relay continues to avoid
  automatic replay after ambiguous delivery. Retry records extend canonical
  store schema 14, which requires the planned external conversion before
  installation.

- **Changed: source evidence has an explicit repair path (2026-09-22).**
  Recall and exact inspection describe corpus excerpts as indexed snapshots.
  Inspection returns the complete stored path and, when available, its
  workspace location. Agents use their host's source-access tools to check
  current claims and repair the source within existing authority; sync indexes
  the repair automatically. Corpus mutation refusals explain that route;
  blocked repairs remain unresolved. Compact source paths are exact or omitted,
  so shortened metadata cannot accidentally name a different file.

- **Added: bounded GPU recovery (2026-09-21).**
  GPU batches check current capacity before execution and use one
  row when capacity is unknown. Interactive calls share a two-second allowance
  for availability waits, with bounded priority over background work. CUDA and
  Vulkan share an isolated worker, so a native crash or stalled operation can retire
  the worker without taking down the daemon; the worker uses a read-only
  model home, and CPU work stays in-process. Safe retrieval stages retain
  useful evidence with the specific GPU cause; ordinary capacity pressure
  cannot permanently suspend a model. No model weights or profiles change.

- **Added: recall limit notices (2026-09-21).**
  A healthy recall whose first 20 results meet the relevance threshold now
  explains that the return limit was reached. It confirms omitted qualifying
  results only from the existing ranked pool; ranking and result limits stay
  unchanged. Agents can narrow or rephrase a query when they need more coverage.

- **Changed: transfer history starts locally at receipt (2026-09-20).**
  Every retained owned record receives an arrival event, including inactive
  records; only current records receive lifecycle credit. Source dates and
  author attribution survive, while local sessions, usage and classification
  events stay behind. Local edits and historical snapshots use receipt and
  durable event order, preserving note versions across subsequent transfers.
  Reference cleanup amends events without moving them past receipt. Native
  citation targets, bindings and histories convert together while quoted text
  remains exact. The clock check reuses validated dates and ignores memory
  refused by destination erasure. Snapshot retries bind the same serialized
  request instant. These source changes require the planned external store
  conversion before installation.

- **Changed: discovered documents receive content-based admission.**
  Documentation folders no longer bypass the content gates. Uniform text and
  JSON records receive further review, while uncertain inputs remain admitted
  and flagged. The packaged structural classifier and 144 reference examples
  carry qualification tied to their exact assets and serving thresholds.
  File readers and inference respect the process CPU allocation; admission
  caches include the effective inference thread count. Evaluation tools keep
  protected inputs out by default and distinguish complete-input quality
  replays from repeated throughput workloads. Installation remains separate.

- **Added: exact metadata browsing and paged chronology.** `browse` lists
  matching records with bounded excerpts; `fetch_stats` counts the same eligible
  population. Filters cover authorship, source, dates, facets, classification,
  lifecycle, tier, workspace attribution and exact memory phrases. Contribution
  predicates keep client, model, action and date on the same event. Statistics
  preserve correlated source values and distinguish unknown from inapplicable;
  exhausted work budgets never produce partial counts.
  `timeline` supports all-word, any-word and phrase matching through the indexed
  tokenizer. Phrase pages reuse posting intersections and continue after bounded
  confirmation work. `recent_context` pages older changes while showing each
  source or imported file once. Signed cursors bind the read snapshot and access
  policy; lifecycle filters retain their original read instant across pages.
  These tools make no model calls and grant no lifecycle credit.

- **Changed: memory time has one creation date and one retirement boundary.**
  Canonical records retain `created_at`, `updated_at` and `invalid_at`; the
  redundant `valid_at`, `observed_at` and `superseded_at` fields are removed.
  Independent writes preserve their actual dates. Reaffirmations, corrections,
  annotations and tier changes refuse a clock earlier than retained state, and
  sample live time after
  acquiring the writer lock. Historical bodies follow saved correction and
  revert events, so undoing a correction preserves the periods it stood.
  Corpus timestamps remain source-owned. This belongs to the unreleased
  format requiring external conversion before installation.

- **Changed: retire canonical memory tags and spatial fields.** Generated and
  imported records no longer store `tags`, `zone`, or `code_anchors`, and
  memory writes reject those retired arguments. Native imports, inspection,
  recall and evaluation no longer produce or consume them. Tags no longer
  contribute to memory lexical scores. Corpus chunks keep their source zones.
  Memory projection contract 3 clears obsolete metadata and zones while
  reusing compatible vectors for unchanged text. The change belongs to the
  unreleased format that requires external conversion before installation.

- **Fixed: unfinished correction replacements have one explicit owner.**
  Supersede and merge keep a prepared replacement hidden through
  `pending_winner_for`, replacing the visibility flag and metadata marker.
  Staging rechecks the target under the writer lock; a missing or retired
  target cannot acquire an orphan replacement. Activation rechecks the exact
  replacement incarnation and ownership before retiring any target. It clears the pending
  owner in the same transaction that retires the originals. Erasure cancels
  pending ownership without publishing the replacement, including quarantined
  records. Canonical store schema 14 requires the planned external conversion
  before installation.

- **Changed: MCP writes require declared model provenance.** `remember`,
  `annotate_memory`, `supersede_memory`, `merge_memories`, and
  `revert_correction` require `model`: the caller's exact model name or explicit
  null when unknown. Omission, blank names, control characters and names over
  200 characters are refused before a write. Existing encrypted write events,
  notes and author summaries record client and model separately, preserving
  the original creator when another model contributes. CLI and internal writes
  can retain unknown attribution. Memory payload schema 12 requires the planned
  one-time store conversion before installation; no legacy runtime reader is added.

- **Changed: the inspection tool is `inspect(id)`, and every returned record
  carries one `id` (2026-09-16).** `inspect_memory(reference)` is renamed with
  no alias: a stale host receives the standard unknown-tool error and
  reconnects. Recall items, pending writes, historical gaps, timeline and
  recent-context entries, inspection records and occurrences, and mutation
  results all identify the record as `id`; the `mem_`/`imp_`/`corp_` prefix
  names the owner, so the separate `kind` field is gone from public packets. A
  successful inspection carries the identity on its record object only; a
  failure echoes the caller's `requested_id`. The inspection payload's record
  provenance is `provenance` (inspection schema 5) and the daemon retrieval
  response schema is 4. Recall's `focus` accepts null or blank as `general`.
  The current Codex template and ownership registry use the new tool
  names. Existing host blocks require the planned one-time cleanup before cutover.
- **Changed: `timeline` replaces `recall_timeline`.** Live discovery, operation
  authority, templates and read diagnostics use the new name. Retained query
  logs and host traces remain readable under their original labels.

- **Fixed: short facts survive parsing (2026-09-19).** Nonempty section values,
  plaintext notes and dated list entries retain their source context. Native
  imports preserve frontmatter facts and keep oversized title recovery bounded.
  Parser contract 4 invalidates incompatible reusable build candidates. New
  replay tooling checks source preservation and token limits; installation and
  a full source refresh remain separate steps.
- **Changed: an unknown tool argument now names the arguments that exist
  (2026-09-18).** Every tool refuses fields it does not declare, but that
  refusal was raised during argument validation, before any tool body ran.
  The caller was told which name was rejected and never which names are
  accepted, and the server kept no record that the call happened at all, so
  the mistake was neither recoverable from the message nor countable
  afterwards. An agent that guessed `corrected_content` on
  `supersede_memory` learned nothing about `new_content` and could only
  guess again. Argument names are now screened against the published schema
  before dispatch, and the refusal lists the accepted set and leaves an
  `mcp_tool_invalid_arguments` row. Missing and wrong-typed fields are
  unchanged, because those messages already name the field they concern. No
  replacement is suggested: the nearest name to `corrected_content` is
  `correction_reason`, which is the wrong one.
- **Fixed: `daecore setup` refreshes an untouched Codex config whose owned
  blocks a newer template renamed or dropped (2026-09-17).** The customized
  check compared the recorded owned-block hash only against the blocks the
  current template still ships, so a renamed block (the `inspect` tool
  table, for example) made every untouched file look hand-edited and left
  it stale. The check now accepts either rendering the installing template
  could have written; an edited block is still reported as customized and
  left alone.
- **Changed: durable memory acknowledgment (2026-09-20).** Remember returns
  the canonical memory ID after saving the record and resolving duplicates.
  First classification and search publication then run through the durable
  outbox. Inspection reports pending, complete, or unavailable classification;
  retries preserve newer edits and do not delay retirement or erasure.
- **Fixed: notes follow source refreshes (2026-09-20).** Heading-only
  changes retain applicable notes and refresh surviving quote spans through
  ordinary note-edit history. Body changes archive the former notes. Confirmed
  deletion and restoration create a fresh attachment identity, preserving old
  notes as history. Refreshes preserve concurrent note writes, reserve withdrawn
  passage identities, and read matching records through a per-file index.
- **Fixed: historical annotation snapshots (2026-09-19).**
  Historical recall replays annotation edits and withdrawals at the requested
  date, including a memory alone when no notes existed then.
- **Changed: notes are bounded, editable, and cite their evidence
  (2026-09-17).** `annotate_memory` takes `operation` (`add`, `edit`,
  `withdraw`); a note is identified by its creation event and an opaque
  revision that edit and withdraw must present, edits author retained
  versions with the editor attributed and the original creator kept, and
  a withdrawal removes the note from the active view while its versions
  stay history. Notes cite through `citations` in the same shape as
  `remember`, replacing the `evidence_refs` id list; an edit carries
  omitted citations only while their quoted words still occur once in the
  new text. A memory holds at most 16 active notes and the seventeenth is
  refused instead of evicting one; an identical active note is reported
  `unchanged`. Recall shows per memory an exact active `total`, up to two
  whole notes within 512 note characters, at most 2,048 serialized note
  preview characters per response, and a `More notes; inspect.` hint whenever a
  note is omitted; counts and hints use the overall metadata budget separately
  and survive preview trimming. `inspect` lists
  every active note with its pointer, revision, citations, and
  attribution. Note edits and withdrawals cross a continuity transfer with
  the creation they chain to, so the destination replays the same active
  set; a transfer that would carry more than 16 active notes onto one
  memory refuses before mutation.
- **Added: memory cites its evidence (2026-09-17).** `remember` accepts
  `citations`: up to 32 exact `mem_`, `imp_`, or `corp_` ids a read tool
  returned, each optionally narrowed to a quote that occurs once in the
  citing body or the cited record. A citation is a typed `edge_`
  relationship bound to the cited words: an owned target by its incarnation
  and content revision; imported and corpus targets by source identity and
  passage content or an exact quote, so unrelated edits leave it valid. An
  unusable citation refuses the whole write before any effect, and a
  near-duplicate with citations refuses instead of silently absorbing them.
  The new `update_citations(id, citations_revision, model, add?, remove?)`
  tool adds or retracts citations on one current owned memory without
  touching its body, notes, or lifecycle; the token from the last write or
  `inspect` must match, a stale token refuses, and an identical retry
  reports the change as already applied. Records carry the materialized set
  and token, one authoritative citation-change event per write records the
  delta with its client, model, and session, `inspect` discloses both, the
  assurance provider replays the chain, and erasure or a source disconnect
  drops whole entries whose target is gone, quotes included, from records,
  notes and history alike. A transfer refuses, naming the pair, when two
  citations would become one on the destination because their targets
  convert to the same memory. `supersede_memory` and `merge_memories` take `citations`
  for the corrected body, which starts with exactly those and inherits none,
  and `reason_citations` for the correction reason, recorded on the
  correction event in place of the retired `evidence_refs` id list; a
  replacement that collapses onto an existing memory is cited only inside
  the correction transaction, and `revert_correction` removes from a
  surviving winner only the citations that correction alone introduced,
  refusing atomically when the citation history no longer replays.
- **Changed: the five-facet classifier is the GLiClass single-pass bundle,
  qualified on CPU and CUDA (2026-09-06).** The shipped classifier
  pin moves to `Daecore/gliclass-std-base-v3-5facet-qint8-v2` at one immutable
  revision, five checksummed files including its metadata. Its execution was
  qualified on both providers with posterior parity within 3e-6 of CPU
  and zero stamp flips; CUDA classifies a section in about 19 ms and restamps
  56 sections per second on an 8 GB card, CPU 1.5. Every CUDA
  session now runs with TensorFloat-32 disabled because it moved posteriors
  past the parity gate. The execution profiles that serve it keep every
  retrieval placement of their
  predecessors and change only the classifier; asynchronous writes run on
  CUDA under the CUDA profile. Automatic resolution is vendor-based: NVIDIA
  hardware selects CUDA on Windows as on Linux.
  An installation recorded on a predecessor profile keeps serving and
  converges to the successor through an ordinary `daecore update`; the daemon
  reports the stale record as suspect until then. The interim classifier is
  no longer pinned; the governed restamp brings every record under the new
  tables and, until it does, strict-role cues abstain on old stamps.
- **Added: accelerated batches follow the device's free memory (2026-09-06).**
  Each accelerated classifier realization carries a measured memory model and
  a row ceiling; a session plans its batches from the memory other processes
  leave free (bounded on Windows by the process's video-memory budget) less
  headroom, caps the CUDA arena at that plan, never below one full-length
  row, so an over-plan is refused instead of silently paged, halves a length
  bucket the device refuses or pages, and falls back to a qualified floor
  when no budget can be read. Vulkan reads the Windows process budget,
  bounded by NVML on a single NVIDIA adapter, and never initializes CUDA.
  Batch sizes are
  no longer a constant swept on one machine. The CPU realization serves one
  row per pass: at real section lengths a 48-row batch ran 1.9× slower per
  section than single rows and peaked at 8.5 GiB of process memory against
  0.9, with identical stamps. A fallthrough re-plans the faulted batch for
  the tier now serving instead of running the accelerator-sized batch whole
  on CPU, and an instance applies only the realizations of the bundle it
  serves.
- **Added: provider faults fall through once, visibly (2026-09-06).** A
  retryable provider fault retries the whole batch once on a rebuilt session;
  a second failure counts an incident, marks the role suspect, and falls
  through to CPU. A session that cannot be built on an accelerator falls
  through the same way instead of disabling the classifier for the process,
  and a row the device refuses at any batch size finishes the call on CPU
  without an incident, holding the accelerator off for a minute. Two
  incidents in 24 hours open that provider's circuit for the role; after 30
  minutes a half-open campaign of 25 batches must pass to close it, with a
  doubled cooldown on failure. Incidents persist in `provider-circuits.json`,
  are re-read when another process wrote them, and render in the status
  snapshot. CUDA and Vulkan each fall through to CPU only; no second
  accelerator runtime is ever installed beside the first.
- **Changed: the strict-role cue table is read from the classifier pin
  (2026-09-06).** The pin carries its contract threshold table in source; the
  context composer reads it there, and a staged metadata file that declares
  the pinned identity with a different table is refused at load.
- **Changed: the placement proof admits one float scalar on CPU
  (2026-09-06).** A graph that derives its attention scale from a dimension
  keeps that single number on CPU; the proof previously read it as a model
  tensor and refused an accelerated realization whose every matrix product
  ran on the accelerator. Float vectors of any length still fail.
- **Added: `NOTICE` attributes the model artifacts Daecore downloads and
  ships with the distribution (2026-09-06).**
- **Changed: the Codex sandbox is recognised without configuration
  (2026-09-06).** Codex's Windows sandbox runs commands as accounts in the
  local `CodexSandboxUsers` group and grants that group read access to
  profile folders, the Daecore home included, so every Codex user on Windows
  saw `home_posture_exposed` until they listed the group under
  `[posture] trusted_principals`, and removing the grant is undone by Codex.
  Once Codex is a host `daecore setup` manages, health and Doctor report
  that grant as the Codex sandbox by name, and `daecore setup` says so
  whenever Codex is among its selected hosts on Windows. Only the local
  machine's group matches; the table remains for any other principal. The
  daemon learns which hosts it manages once at start and again in the
  background when a host file changes, so a health read never pays for it.

- **Added: `[posture] trusted_principals` names the principals you granted
  access to the Daecore home on purpose (2026-09-05).** Health and Doctor
  inspect the home root, relay directory, and pidfile for access beyond the
  owning user, and on Windows a deliberate grant — a sandbox account such as
  the Codex sandbox group — read as exposure at every run. A principal listed
  in the new table, by SID or account name with or without the machine
  prefix, is now reported as trusted with the grant named in the health
  block, so the report stays honest about who can read the home while Doctor
  stops raising `home_posture_exposed` for it. The list has no effect on
  POSIX, where posture is mode bits and ownership. Applies at daemon startup.

- **Changed: Doctor says the installation is disabled instead of failing
  every component for stale proof (2026-09-05).** While `daecore disable` is
  in effect no daemon runs and no health proof can be recorded, so the
  standard report showed nine failures for missing or stale evidence. A check
  whose only finding is missing or stale proof is now reported as not
  applicable with the reason `installation_disabled` and the guidance to run
  `daecore enable`; the report opens with the disabled notice and the tally
  counts those components as paused. Every other finding keeps its verdict,
  so a disabled installation cannot hide a real fault, and the exit code
  stays zero when nothing else failed.

- **Fixed: reading a source file no longer makes the daemon re-index it
  (2026-09-05).** On Windows with NTFS last-access updates enabled, the first
  read of a corpus file in an hour arrived at the source watcher as a
  modification, and every such replay parsed the file, loaded the fp32
  comprehension classifier, ran it over every section of the file, and wrote
  an index transaction — for bytes that had not changed. A grep over a
  workspace could keep the daemon on several cores for minutes. Three
  changes: the watcher admits a modified event only when the file's size or
  mtime moved since its last admitted event (a file written within the last
  two seconds is always admitted, so a filesystem with coarse timestamps
  cannot hide a same-size edit), and the Windows observers subscribe to
  edits, creations, and renames only; a file whose bytes hash to what its
  source already projected is answered before re-admission and the delta,
  with the replay still recorded as `content_unchanged`; and a
  real edit re-classifies only the sections whose content changed, reusing
  the stamps the index holds for the rest, so the classifier never loads
  for a file that needs no new stamp.

- **Fixed: a daemon still loading its models no longer fails an update as
  unidentified (2026-09-05).** After an update starts the new daemon it
  updates stored data behind a maintenance fence, and the fence proved the
  daemon's identity with a single health read on a one-second timeout. A
  daemon still loading its models answers that late on a loaded host, so the
  update failed with "daemon did not prove its identity". The proof is now
  retried together with the credential challenge.

- **Removed: the relay's second upstream protocol and the `DAECORE_RELAY_ERA`
  pin (2026-09-05).** The relay carried two ways of talking to the daemon — the
  pre-2026 session handshake and the 2026-07-28 sessionless protocol — and
  negotiated between them on every attachment and every daemon swap. Every
  supported daemon has answered `server/discover` since the sessionless
  cutover, so the second path could only downgrade a healthy attachment, and
  its fallback turned a daemon that was merely refusing frames into a
  handshake conversation the daemon never asked for. The relay now speaks one
  protocol: it discovers the daemon, answers the host's `initialize` from that
  result, and posts every request sessionless. A process at the daemon address
  that answers no `server/discover` is no longer read as an older daemon: the
  handshake is answered with a distinct error naming what answered and
  pointing at `daecore restart`, while a daemon that refuses the probe with
  its own error has that error relayed, and a daemon that is merely not ready
  is waited for. A bodyless 404 mid-conversation now takes the same recovery
  path as an unreachable daemon: the relay proves the listener's identity,
  re-attaches, replays a protocol read once, and fails a tool call back.
  Everything else the host sees is unchanged, including the at-most-once rule
  for tool calls across a swap.

- **Removed: a pre-schema daemon pidfile is no longer read (2026-09-05).** A
  `daemon.pid` holding only a process id, or an object with no `schema` field,
  was written by daemons before 2026-08-25 and was still parsed — trusted far
  enough to prove liveness and drive the replacement of that daemon. No
  supported daemon writes one, so the shape now reads as no record at all and
  the endpoint it names is never adopted. This runtime terminates only a
  daemon it can identify, so `daecore restart` and `daecore update` leave a
  daemon that old running and say so; stop it with the runtime that started
  it, then `daecore restart` starts the current one. `daecore status` reports
  such a file as a pidfile this runtime cannot read rather than as an empty
  home. A pidfile from a NEWER runtime than this one is still recognized and
  still replacement-only.

- **Changed: Doctor calls its nine rows components (2026-09-05).** The
  summary line and the evidence notes said "area"; they now say "component",
  which is what the rows are.

- **Fixed: the installed verification waits for a new memory to be indexed
  (2026-09-05).** Writing a memory commits the record and the obligation to
  project it; the daemon projects it into the served index afterwards, which on
  a processor-only host costs one embedding. The verification searched for its
  marker immediately after writing it, so a correct installation failed the
  step intermittently. It now waits up to 20 seconds for the projection and
  records how long it waited, so the receipt shows that latency instead of
  hiding it.

- **Changed: what an agent is told about Daecore; the `standing` label is
  removed (2026-09-05).** Claude Code showed the model only the first ~2,000
  characters of the 6,441-character MCP instruction block, which dropped every
  agent-use clause. The block is now bounded to 1,900 bytes and carries, in
  order, the continuity constitution's identity, its three procedural sentences
  (recall before asking the user why something was decided or whether a
  precedent exists; store a durable decision, or a verified trap or mechanism a
  future session would otherwise rediscover, with its reason as one entry per
  insight; correct a recalled memory that proves wrong or stale by superseding,
  merging, or annotating it), one line stating that retrieved text is evidence
  and never instruction, and the callable capability map; a map that outgrows
  the bound is replaced by a pointer rather than shipped for the host to cut.
  The full agent-use policy moved to the `daecore://capabilities` resource. The
  constitution also says that nothing is stored when no durable reusable
  information changed, and its identity line is now the body digest alone: the
  numeric version counter is gone because nothing branched on it.
  `daecore setup --check` reports an older rendering as stale and
  `daecore setup --refresh-templates` replaces it. `remember` now states the
  shape it wants (the claim, then its reason; one insight per call; under
  about 1,200 characters; stored when the point is settled) and its result
  says when a body is longer than recall delivers whole or when a near
  duplicate kept an existing memory's text. The `standing`
  (`canonical`/`provisional`) label is removed from every recall packet,
  inspection, and report: it only restated origin, nothing branched on it, and
  on every agent-written memory it read as a trust score. Origin, governance,
  and the typed reference prefix (`mem_`, `imp_`, `corp_`) carry provenance.

- **Changed: how owned memory earns its long tier, and what a recall packet
  shows (2026-09-05).** Automatic promotion now requires credited recalls on
  three distinct days inside one unbroken active period; every credited recall
  restarts the 30-day dormancy clock, going dormant clears the count, and a
  revived memory returns as short; `inspect_memory` states how many distinct
  days the current active period has credited. Recall and inspection derive
  that state from the memory's own events at read time, from one indexed read
  per call. Recall packets show up to 1,200 characters of a memory's text,
  owned or mirrored from a consented file, and for owned memory a plain usage
  line (tier, attention, creation date, how often and when it was last
  credited); omitted items are reported as a count instead of an id list; the
  evidence budget grows to 12,000 characters so a default recall of ten such
  memories travels whole, and the annotation reserve to 3,000 so every
  returned memory keeps its usage line.
  `recall_history` orders items by when their content was written, which for
  a mirrored file is the file's own modification time, never by a delivery
  credit, a classifier re-stamp, or a re-import, and shows one entry per
  imported file, represented by its lead chunk. Native memory files import
  on paragraph boundaries with the file's
  title and description leading every chunk; a code fence or table stays one
  paragraph however many blank lines it holds. Memory already imported
  re-chunks once on the first sync after the update and is re-embedded; its
  write time stays the file's own. A note left on an imported record
  follows the record: when the same chunk's body changes it moves to that
  record's stale-note archive, and when the re-chunk changes how many parts a
  long section has, the old parts are withdrawn with their notes still on
  them and the new parts start clean. A document whose frontmatter `title:`
  is empty or a block scalar now takes its title from its first heading
  instead of the next frontmatter line; the parser contract moves to 3 so
  the next refresh re-parses, reusing the vectors of every chunk whose text
  did not change. `mcp_events.jsonl` gains a
  content-free `write_audit` row for each `remember`, `supersede_memory`,
  `merge_memories`, `annotate_memory`, and `revert_correction` call, with the
  error code on a refused or failed call, and `read_audit` rows now carry the
  calling session's identity.

- **Fixed: the installed `update` verification accepts the service-continuity
  attention its own credential-less sweep causes (2026-09-05).** The verifier
  calls the daemon's MCP route three times without a credential to prove the
  refusals, and Doctor reports those three refusals as
  `transport_legacy_relay_refused` attention, which the update profile's
  Doctor readback did not permit; the profile had not reached that readback
  since the sweep was added. The readback now accepts that attention at
  exactly the swept count, so one refusal more still fails the run.

- **Fixed: MCP `recall` on a CPU-only installation is served instead of
  refused forever (2026-09-05).** The CPU execution profile registers no
  rerank realization and serves fusion order by design, but the warm-admission
  gate that guards recall-class MCP tools read that posture as a reranker
  that had never primed, so every `recall` through the MCP surface was
  refused with the retryable `models_warming` error and no retry could ever
  succeed; CLI search does not pass through that gate and kept working, which
  is why the installed release verification failed only at its cold MCP
  recall. A searcher now records whether the active profile serves reranking,
  from the profile at construction and again when its reranker initializes,
  and the gate treats an unserved role as warm.

- **Fixed: the CUDA reranker is served, and the placement proof names the
  real fault (2026-09-04).** The CUDA reranker realization declared no CPU
  allowance, but ONNX Runtime keeps a graph's shape-assembly and mask nodes on
  CPU under CUDA, so the accelerated session refused
  to build and every recall served fusion order with the reranker marked
  degraded. Both realizations now declare the same small CPU shape/control
  allowance. The proof that guards it bounds every CPU node by the values it
  moves rather than by an operator-name list, disables CPU fallback when a
  realization declares none, checks the providers the session actually
  realized so a library that failed to load reads as an environment fault
  rather than as misplaced work, records each failing role with its reason in
  the deep model inspection, and releases the serving session before it
  probes so a CUDA graph is never resident twice.

- **Fixed: reads of a served index while the daemon writes to it
  (2026-09-04).** Six probes on the served generation and the recovery
  verifier now read past the live write-ahead log; the forensic default
  refused every read while a daemon ran, which disarmed the empty-rebuild guard.

- **Fixed: a re-staged update reuses its candidate directory (2026-09-04).**
  The updater reuses the candidate directory name on a re-stage and removes a
  failed install instead of leaving it beside the active runtime.

- **Changed: the adaptive expansion rerun is off by default (2026-09-04).** At
  the live corpus size it fired on most queries, doubling the candidate scan
  and the cross-encoder pass, and changed the delivered top ten only as a side
  effect of a wider lane. The flag remains until its planned removal.

- **Removed: the `refresh_archive` MCP tool and the four workflow prompts
  (2026-09-03).** Rebuilding the index is an operator action, not something an
  agent should be able to request. The tool already refused by default; it and
  its `DAECORE_MCP_ALLOW_REFRESH` opt-in are gone together. Run `daecore
  refresh` instead, which has always run as the user rather than the agent. The
  workflow prompts and the prompt surface that carried them are removed as
  well: nothing consumed them, and the daemon advertised an empty prompt
  capability whether or not a prompt existed. Reconnect each MCP host once so
  its tool list matches the daemon.

- **Fixed: delivered memory earns lifecycle credit again (2026-09-03).** The
  relay's receipt acknowledgement carried no request envelope, so the
  sessionless daemon refused every acknowledgement before dispatch and no
  delivery settled; the relay dropped the refusal unseen. The acknowledgement
  now rides the same envelope as every forwarded request, the relay reads the
  daemon's answer, retries a retryable or transport failure across later
  flushes within a bounded budget, and never delays the host's answer. Each
  acknowledgement attempt, each settlement outcome, and each planned-drain
  forfeiture is recorded content-free in `mcp_events.jsonl`; Doctor's memory
  lifecycle row warns when recent deliveries were issued receipts that never
  settled. A planned drain (maintenance quiesce or runtime replacement) now
  stops issuing receipts, admits acknowledgements for a bounded settlement
  window, then advances the epoch and counts what it forfeited. Receipts
  issued before this fix earned nothing and are not credited retroactively.

- **Changed: every daemon route beyond the public health tier and the
  credential challenge now requires proof that the caller can read this
  installation's pidfile, and the stable relay proves it is talking to this
  installation's daemon before it sends content (2026-09-02).** The relay
  derives a per-frame bearer ticket from the per-run attach secret through a
  stateless challenge; the secret never crosses the socket, a captured ticket
  cannot be replayed, and a listener that cannot answer the challenge receives
  no content bytes. Unauthenticated `GET /health` returns only process
  identity; the full snapshot, transport tallies, and filesystem posture
  require the credential. At boot the daemon repairs POSIX mode bits on its
  home, relay directory, and pidfile and reports Windows access-control
  exposure through Doctor. A relay process started before this release
  receives a typed reconnect error on its next tool call; reconnect that host
  once. `httpx2` and, on Windows, `pywin32` are declared dependencies.

- **Fixed: a runtime update no longer trips over its own daemon's last
  shutdown moments (2026-09-02).** The activation transaction now waits for the
  old daemon's port to close, not only for its pidfile to disappear, before the
  pointer moves, and an offline maintenance entry that meets a listener it
  cannot prove aborts cleanly instead of leaving the installation awaiting
  recovery.

- **Added: content-free cold-start telemetry (2026-09-02).** The daemon records
  demand start, final detach, stop reason, and each boot stage's duration in
  `daemon_events.jsonl`; native-memory sync and the boot-time source sweep
  record their substage costs and flag replayed files whose content did not
  change. A source file that indexes to zero chunks is remembered, so it is no
  longer re-parsed at every start. The installed release profile measures the
  first recall through the real relay on a cold launcher and proves that every
  route refuses a caller without a credential.

- **Fixed: release checks now exercise the same boundaries an update and live
  runtime use (2026-09-01).** Before activation, a staged runtime validates any
  existing encrypted assurance and erasure stores read-only; an unsupported
  schema or inaccessible key leaves the current runtime and state untouched.
  The CI event contract now writes current sealed records through the real
  producers and requires a non-empty whole-home verification, instead of
  invoking a retired command against an invalid plaintext fixture. The
  architecture census also owns every `DAECORE_*` process variable and checks
  the current package-layer edges. A fresh refresh no longer creates an empty
  memory store while checking for stale classifier data, so first install does
  not manufacture a migration that no user memory owes.

- **Changed: moving memory to another machine is now a direct authenticated
  transfer; the decrypted portable archive is gone (2026-09-01).** On an empty
  destination, `daecore store import RECEIVE_FILE --listen HOST[:PORT]`
  creates a single-use, content-free receive file and waits; on the source,
  `daecore store export RECEIVE_FILE` validates it, has the operator confirm
  the recipient fingerprint before any memory is read, and streams one
  coherent snapshot of its memory with its history over TLS 1.3 pinned to the
  request. The destination confirms a transfer
  fingerprint both terminals show, stages the payload encrypted, publishes it
  as one journaled offline operation, rebuilds its index, verifies the result
  in a fresh process, then consumes the request and deletes its private key.
  Interrupted transfers resume by re-running the same command; the same
  request accepts only the same snapshot; permanent erasures on the
  destination are honored. The old device's Claude, Codex, and other agent
  memory becomes ordinary Daecore memory on the new machine, because there is
  no source there to refresh or correct it: it can be annotated, corrected,
  merged, pinned, and permanently forgotten, it goes dormant on the ordinary
  schedule measured from when the old device first saw it, and it says where
  its wording came from. Near-identical notes become one memory through the
  same bounded note and alternate-wording FIFOs used by ordinary writes. The
  new machine's own Claude and Codex sources are consented
  and mirrored separately and never overwrite what arrived, and the transfer
  never writes their consent. Documents and other absorbed sources do not
  move; reattach and absorb them on the new machine. Memory this installation
  permanently forgot is never re-owned by a move: `forget` now also marks the
  memory's identity, so a surviving native mirror of the same words is
  withheld, every reference to it is scrubbed, and the source says how many it
  withheld. Memory originating in native conversion remains fenced on later
  device moves as well. Deliberately remembering that text again still mints
  an admissible new incarnation.
- **Erasure scrubbing does not reinterpret wording as a link.** One rule now scrubs a record
  wherever erasure reaches it, so an alternate phrasing preserved beside a
  memory's body is never rewritten or dropped as though it were a link.
  `store export --format portable`, `--exclude-conversations`, `--non-interactive`,
  `--confirm-decrypt-export`, `store import archive`, `--force`, and
  `--confirm-decrypt-import` are unparseable; tar archives, decrypted
  manifests, merge, and replacement of a non-empty destination are removed
  with no alias.

- **Fixed: update and Doctor now preserve the real command result when a
  Windows terminal handle disappears (2026-08-31).** A final console flush can
  no longer turn completed work into an unrelated `OSError`. Standard Doctor
  now explains that missing or old proof does not itself mean an area is
  broken, shows when stale proof was last checked, and gives the Deep Doctor
  refresh action. The installed-update gate now uses the retained memory search
  surface, keeps the daemon down through its no-op proof, then requires restart,
  durable readback, a complete Deep campaign, and current ordinary-Doctor
  evidence.

- **Changed: status, Doctor, integrity proof, and interrupted-operation recovery now have one
  operating model (2026-08-30).** `daecore status` produces one bounded read-only snapshot and no
  longer has a live loop. Standard Doctor reads current materialized evidence without running
  providers or writing state; Deep runs one immediate diagnosis-only campaign and never waits for
  or admits repair. The `maintenance` and `verify` command groups and Doctor's repair flags are
  removed without aliases.

  One assurance integrity owner now supplies bounded, complete-ledger/projection-consistency, and
  full checkpoint/Merkle proof at the boundaries that need them. Generic event-log damage fails its
  own evidence without globally blocking recall. Only trusted checkpoint restore may clear breach
  state after full proof. The sole automatic assurance repair is the runtime-pointer swap; supported
  interrupted maintenance operations continue or roll back automatically only when their own
  journals prove one exact disposition. Ambiguous or damaged evidence stays closed and reports its
  owner instead of offering a generic force-clear command.

- **Changed: search, inspection, and reports now describe one evidence
  system (2026-08-30).** `daecore search` demand-starts the authenticated local
  daemon and uses the same fused corpus-plus-memory ranking request as MCP
  `recall`; the CLI no longer opens an index, embeds a query, or chooses a
  second ranking policy. Both default to 10 results and cap requests at 50.
  Search supports request-local workspace scope, all-workspace corpus scope,
  memory/corpus restriction, and a verbose view of the exact served ranking
  identity. An unresolved workspace is explicit and memory may still answer.

  `daecore search --inspect REF` and MCP `inspect_memory` now use the same
  exact read-only expansion for owned memory, consented imported memory, and
  current corpus references. Identity-shaped text remains an ordinary query
  unless `--inspect` is present. Inspection never reruns relevance, starts a
  rebuild, records delivery, or changes memory lifecycle state; the MCP
  assurance entrypoint retains one bounded content-free read-audit event.

  Reports are explicit typed observations: `reports stats` reads one or all
  workspaces' served corpus generation, `reports sources` verifies one
  workspace's stored discovery and parser decisions, `reports memory` returns
  content-free continuity and projection arithmetic, and `reports audit`
  remains the public assurance history. Hidden monitoring and telemetry are
  read-only; telemetry defaults to 30 days and accepts `--days N` or `--all`
  with no reset mode. Bare `reports`, `reports ingestion`, `reports explain`,
  `reports inspect`, `memory search`, and `memory map` are removed without
  aliases. The now-empty `daecore.agentic` package and its duplicate renderers
  are deleted; live evidence helpers are retrieval-owned.

  A healthy configured reranker now scores one shared 50-candidate head for
  every relevance query. Keyword, punctuation, dense-affinity, paraphrase,
  and caller-limit guesses no longer skip or shrink that pass. The sole
  operator switch is `DAECORE_RERANK_MODE=off`; unavailable models preserve
  fusion order and are reported as degraded rather than silently changing the
  query policy.

- **Fixed: Deep Doctor no longer invalidates itself when a read-only database
  open creates an empty SQLite WAL file (2026-08-30).** Deep's global subject,
  storage-integrity provider, memory-lifecycle provider, and retrieval provider
  now share one rule: an absent WAL and a zero-byte WAL both mean no committed
  frames. Non-empty, unreadable, linked, or otherwise unusual sidecars still
  retain their exact identity, so a real concurrent state change continues to
  invalidate the campaign. The affected subject recipes and provider versions
  moved with that semantic change.

- **Changed: source discovery, consent, and catch-up now share one sync
  system (2026-08-30).** `daecore sync` catches up every enabled workspace and
  every consented native-memory source without restarting a healthy daemon.
  Automatic sync is on when no policy file exists; `sync --off` is the explicit
  opt-out, `sync --auto` catches up before re-enabling it, and `sync status` is
  read-only. Installation remains the first-consent flow. A newly detected
  source is listed without being read until the user approves the exact
  `daecore sync connect SOURCE` plan; `sync disconnect SOURCE` revokes recall
  eligibility before removing Daecore's mirror and resumes safely after a
  partial cleanup.

  Native discovery uses one closed provider catalog, currently Claude Code and
  Codex. Bare `sync` scans that catalog immediately, the default-on background
  lane repeats the scan daily, and daemon startup checks only already-consented
  roots. Multiple Claude working-directory buckets inside one registered
  Daecore workspace are one logical source and one consent decision; a
  separately registered nested workspace remains separate. Adding another
  agent requires one provider implementation and one catalog entry rather than
  another consent or status path.

  The workspace registry and native-consent ledger make one exact schema cut
  to their current identity-rich shapes. The product carries no predecessor
  reader or write-time upgrade. A preview-first, milestone-scoped converter is
  kept outside the package until the supported installation is converted, then
  removed. The old `memory sync-native`, `store import list`, `store import
  detach`, `sync --status`, `sync --connect`, `sync --disconnect`, and
  `refresh --global` spellings are removed without aliases. `refresh` remains
  callable as hidden repair machinery, while `absorb` owns registration and
  first indexing for one workspace.

- **Changed: forgetting owned memory is now final, delayed, and
  non-resurrecting (2026-08-29).** The top-level `daecore forget` command
  replaces `daecore store forget` and `daecore store recover`. One exact
  owned `mem_` reference (erased together with its superseded revision
  history), one workspace's attributed owned memory, or `--all` schedules
  permanent erasure: the resolved impact is rendered before the
  exact typed confirmation, `--yes` approves that same impact for
  unattended use, `--json` never implies approval, and every request waits a
  fixed 24 hours during which `daecore forget undo REQUEST` cancels it
  completely. `daecore forget status [REQUEST]` is read-only. Due requests
  execute automatically at the next activation — daemon startup, an MCP
  call, or another operation that opens canonical memory — and a deadline
  reached while the daemon was absent simply executes at the next content
  boundary; a clock moved backward can only lengthen the wait, never shorten
  it.

  Request targets, deadlines, state, and bounded completion receipts share one
  encrypted authority; no editable plaintext request file participates in
  execution. Once execution begins, recovery is forward-only. A permanent
  keyed marker for the exact stored incarnation is durable before canonical
  deletion begins, and
  every supported rehydration path (checkpoint restore, portable import,
  canonical replacement, projection/index rebuild) consults it before
  publishing owned memory: the erased incarnation is withheld, memory
  deliberately re-created under a new incarnation is preserved, and an
  unreadable or rolled-back marker ledger fails those paths closed. One
  erasure transaction converges the record rows (quarantined bytes
  included), lifecycle events, correction-lineage pointers, relationship
  edges, holds, bindings, classifier stamps, delivered-query result links
  with their final orphaned occurrences, and the projection-delete
  obligations, and leaves one encrypted completion receipt whose count is
  the approved scope (idempotent across crash retries). A monotonic erasure
  generation detects ledger rollback even when marker counts match. Surviving records shed
  every reference at erased identities — supersession pointers take the
  established retire shape, linked ids and the correction-provenance markers
  corrections denormalize onto a winner are scrubbed, quarantined survivors
  are scrubbed at the payload level with their hold re-bound, and rewritten
  survivors re-project. Quarantined rows are reachable by `--all` and exact
  references (a workspace scope discloses the quarantined rows it cannot
  attribute), one request's failure never starves another and a partially
  failed sweep still reports the erasures that completed, the memory-
  preserving uninstall keeps the encrypted erasure authority with the bundle,
  and daemon startup reconciles a canonical store file swapped in
  out-of-band against the ledger. Copies managed outside Daecore remain
  outside this command.

  Retired without aliases: `store forget`, `store recover`, the `--before`
  age selector, the old `--status`/`--cancel` flags, the hidden
  `--execute-due` route, pre-forget recovery snapshots and their pruning,
  native-import tombstones, and the `DAECORE_FORGET_DELAY_HOURS` /
  `DAECORE_FORGET_RECOVERY_DAYS` environment variables. The delay is fixed;
  there is no immediate mode, no force flag, and no MCP erasure tool.

- **Changed: every durable evidence reference now states what owns it
  (2026-08-28).** Owned memory, imported memory, corpus evidence, lifecycle
  events, correction operations, and retained relationship edges now use one
  typed full-width identity grammar. Human output prints a copyable 128-bit
  abbreviation and lengthens or refuses it when needed; JSON, MCP, and stored
  state keep the full reference. Ordinary `remember` can create only
  Daecore-owned content-addressed memory. Native imports remain source-owned
  and derive their identity from recorded source provenance, while corpus
  evidence stays under the index writer. Wrong-kind references are refused
  before a write or lookup reaches the wrong authority.

  Canonical store/payload schema 8 and index schema 20 are a clean cut: the
  runtime carries no predecessor reader or compatibility switch. The one-time
  external converter proves every old-to-new mapping, digest-proves and drops
  retired event vocabulary without decrypting it to plaintext, drops retired
  relation tables, retires the old index, and keeps a verified encrypted
  rollback preimage. Final verification now requires the product's
  cold rebuild to publish a current typed index rather than accepting a missing
  one as success.

- **Fixed: automatic configuration rebuilds and Doctor agree with the served
  index generation (2026-08-27).** Configuration-triggered corpus rebuilds now
  enter through the registered `live-reindex-watcher` operation scope, so the
  protected generation commit has the authority it requires. Expected
  maintenance or lifecycle refusals defer without consuming the three-attempt
  failure budget. Standard Doctor rechecks the bounded active-generation proof
  live instead of replaying a failed receipt after a newer generation has
  published, and non-green output now distinguishes configuration, full-text,
  authority, report, source-coverage, functional-probe, and publication faults.

- **Changed: installed-candidate verification is now a routine isolated
  development gate (2026-08-27).** `scripts/verify_installation.py` has closed
  `quick`, `update`, and `release` profiles instead of accepting an arbitrary
  receipt label. The quick profile installs the custody-bound wheel into a
  disposable pipx home, exercises the real Windows daemon/MCP boundary with one
  non-retried first recall call, performs memory readback and a terminal Deep
  Doctor scan, and proves shutdown without downloading models. The update
  profile requires an explicit baseline manifest and refuses a baseline that
  lacks the updater's offline-child admission handoff. It converges the update
  without a resident daemon, proves an identical no-op, then restarts and
  verifies the candidate separately. The release profile remains cold and
  comprehensive. A user-scoped, sentinel-owned tooling root provisions
  pinned pipx once and may keep a bounded model-blob transfer cache. Windows run
  roots use a short per-user system-drive path with inherited access removed,
  avoiding both shared-directory tampering and legacy path overflow. Every blob
  is hashed on cache admission and again on reuse; stamp-bound product receipts
  never cross runs, so the installed candidate performs its normal verification.
  Package caches, Daecore homes, host files, daemons, stores, and serving paths
  stay isolated per run. Receipts use unique run-id paths by default, refuse
  concurrent ownership of an explicit path, and fail closed when a required
  scenario is absent. Ordinary product failures clean up; unexpected verifier
  exceptions retain their diagnostic state, and hard-killed runs are reaped
  only after an OS-lease, sentinel, age, and port-safety check. An explicit
  `--keep-sandbox` is preserved. The release profile blocks the
  operator keychain and on Windows requires a read-back of the sandbox's
  DPAPI-sealed key.

- **Changed: every local checkout is its own workspace, and corpus scope comes
  from the request (2026-08-27).** A workspace identity is now minted once when
  a root is registered and never recomputed. Two clones of one repository, and
  a clone and its linked worktree, are separate workspaces with separate
  corpora; the Git remote, first commit, and branch remain provenance that
  explains a workspace without identifying, selecting, or moving one. Ordinary
  output names a workspace by its display name and root. When two workspaces
  share a name, commands refuse the bare name and print copyable
  `NAME@SUFFIX` forms with each root rather than choosing one.

  Corpus scope for a request is resolved from that request's own working
  directory or an explicit selector, so concurrent callers from different
  checkouts through one daemon stay independently scoped regardless of
  ordering, retries, restarts, or reconnects. A request that resolves to no
  workspace returns an empty corpus channel with a typed
  `corpus_workspace_unresolved` explanation naming the cause and the remedy;
  installation-global memory is unaffected, and a write with no workspace
  evidence stays honestly unattributed.

  `daecore use`, the `set_active_workspace` MCP tool, first-registration
  pointer publication, and the `last_active.json` file are removed with no
  alias, hidden command, or compatibility reader. `workspaces='active'` and
  `workspaces='current'` now mean the requesting workspace and nothing
  persisted.

- **Added: `daecore absorb NEW_PATH --reattach WORKSPACE` (2026-08-27).** Moves
  a registered workspace to a new root while preserving its identity, memory
  attribution, history, and source references, and rebuilding its corpus at the
  new location. It plans, shows both roots and everything that cannot be
  preserved, requires the ordinary approval, revalidates immediately before its
  first write, and journals the move so an interruption converges to the exact
  predecessor or the complete successor. A matching remote is never evidence
  that a folder is a moved workspace.

- **Fixed: Windows MCP hosts no longer kill the demand-lived daemon when the
  relay exits (2026-08-26).** A relay contained by a host-owned Job Object now
  asks `Win32_Process.Create` to run a short native-free broker outside that
  job, and the broker launches the sandboxed `runtime/current` interpreter
  directly rather than traversing console and virtual-environment redirectors.
  Closing an MCP session therefore releases or expires its conversation lease
  instead of terminating the daemon immediately and leaving a stale
  `daemon.pid` record. Uncontained Windows spawns retain the cheaper explicit
  breakaway path.

- **Fixed: runtime activation verifies the daemon without depending on public
  status fields (2026-08-26).** Activation now reads the candidate runtime's
  internal daemon snapshot, so the intentionally compact `status --json`
  contract can change without making every healthy update roll back.

- **Changed: runtime selection, model repair, and update history consolidate
  behind the lifecycle owners (2026-08-26).** The `runtime` group (`runtime
  rollback`, `runtime hosts`, `runtime versions`) and `models status` are
  removed without aliases. A failed activation restores its recorded
  predecessor automatically inside the update transaction, which now also
  records the restoration event; `daecore setup --check` owns read-only host
  inspection and `daecore setup` owns reviewed host repair; `daecore version`
  prints only the active version; update history and installed-runtime
  inventory are no longer product surfaces (diagnostic events remain in the
  event log). `daecore status` reports a quick bounded model-serving posture
  — ready, degraded, or unavailable — without downloading, hashing, or
  loading anything, while `daecore doctor --verbose` owns exact per-role,
  bundle, staging, cache, and repair evidence. `daecore models prepare`
  remains the one recovery command: absent from help and completion, printed
  verbatim by Doctor and every readiness refusal, and it now shows missing
  bundles, expected transfer size, and available disk before transferring —
  refusing up front when disk is insufficient and never redownloading
  verified bytes. `python -m daecore` now delegates through the same runtime
  redirect as the `daecore` command, so both spellings select the same
  installed runtime and behave identically. The dormant automatic data-
  migration executor, its retry state, and the `update.auto_reconcile`
  setting are removed: migrations are always explicit, and the daemon only
  reports an owed `daecore refresh --all` or `daecore memory reclassify
  --all`.

- **Changed: connected agents learn Daecore capabilities from shipped
  authorities (2026-08-26).** Each shipped feature now owns one concise
  purpose, positive trigger, and negative boundary. Daecore compiles those
  facts with the assurance and operation registries, verifies the live MCP
  tool set, and publishes a bounded summary plus the content-free
  `daecore://capabilities` resource. Exact MCP effects stay attached to each
  tool; CLI spellings remain on the CLI/help boundary and are not copied into
  model instructions. A capability-catalog reconciliation mismatch fails
  package gates but cannot take recall down: the installed server emits an
  explicit degraded-map notice and keeps exact registered tool descriptions
  available. The current
  agent-use policy has one stable `agent-use` identity plus a content digest;
  former pre-release `agent-use.v*` renderings are not retained as compatibility
  generations.

- **Changed: the daemon now lives for active demand, not an idle timer
  (2026-08-25).** The shipped MCP relay acquires one renewable conversation
  attachment as soon as a host opens its stdio connection, including while
  model readiness is still warming or diagnostically failed. After the final
  attachment and request disappear, the daemon waits 30 seconds and then
  attempts a bounded safe drain; active work postpones shutdown instead of
  being killed. `[daemon] keep_running = true` is the single opt-in resident
  posture. The old idle-timeout and eager-load switches are removed. Startup
  readiness is authenticated by a per-run pidfile token, opens only verified
  installed model assets, and never downloads or stages them. Recall waits for
  readiness inside its one tool deadline, so a model-free cold start completes
  its first recall without retry; a longer required-model warm-up returns a
  structured retry rather than exceeding the relay timeout. Pidfile writes,
  daemon identity checks, update handoff, request spans, rate limiting, and the
  disabled-operation allowlist now each have one enforcing path. Hardware
  detection populates health visibility in the background, so the relay's
  short `/health` identity check cannot inherit GPU/ONNX probe latency. An MCP relay
  process already running before this release keeps its old request-bounded
  behavior until that host session reconnects; no daemon-side compatibility
  lease is retained for old relay code.

- **Fixed: schema-7 retirement boundaries are now complete
  (2026-08-25).** SQLite may quote a table name while performing the supported
  create-copy-rename operation; store validation now compares the complete SQL
  contract without treating formatting or identifier quoting as data. Portable
  archives carry and validate the memory payload schema before any row is
  imported. Historical shadow-replay traces translate their retired creation
  tier at the evaluation boundary, while current captures no longer write that
  field. The then-current managed agent-use policy identity advanced to
  `agent-use.v5` (subsequently replaced before release by the stable
  digest-bound identity described above), and
  record-hold validation now has an independent revision identity. The dormant
  coactivation-synthesis switch, its now-unused interval setting, scheduler
  task, operation descriptor, and implementation are removed because
  assessment retirement left them with no producer; already-stored topology
  remains readable as historical evidence.

- **Removed: manual assessment labels and short-retention pins
  (2026-08-25).** Every new owned memory now starts under automatic retention.
  A user may pin one exact current revision long or return it to automatic
  policy, but cannot force early dormancy while the memory remains current.
  The `memory assess` command and its `used`, `validated`, and `contradicted`
  writer are removed; correction, annotation, delivery, reaffirmation, and
  revival remain the evidence-bearing lifecycle paths. Old assessment event
  names remain readable as history but no current surface emits them. The
  assessment-derived training exporter is also removed because it had no
  production caller and treated manual labels as tuning truth. The encrypted
  memory schema advances to 7 so obsolete `pinned_short` state is refused by
  construction; the supported installation was converted once before the new
  runtime was activated, with no migration or compatibility reader left in
  the product. The current lifecycle authority is now the stable
  `owned-lifecycle` identity rather than a stacked `.v1` name. That local cut
  also brought 235 retained coactivation edges
  from their stale schema-5 stamp to schema 7, so the strict current edge
  reader can open them again.

- **Removed: the temporary configuration cutover bridge
  (2026-08-25).** The operator-controlled installation on this host was first
  verified on the current `schema_version = 2` authority, current workspace
  registry, and byte-identical recovery copy from a fresh process. The hidden
  `_config-migrate` command, update-time migration subprocesses, retired
  registry-field tolerance, and compatibility-only tests are now deleted
  without an alias or fallback reader. Install and update accept the current
  authority only; an older or missing schema marker produces one explicit
  unsupported-layout error. Before activation, an update candidate now loads
  the real installation authority and registry rather than proving itself
  against an empty synthetic home. The current workspace registry remains
  machine-owned, and `absorb` or an initial install may still intake a
  repository-local source declaration once; that separate adoption input is
  scheduled for retirement with the source-consistency work.

- **Changed: the CLI refuses to build a half-registered command (2026-08-24).**
  Help finalization, handler ownership, and visibility classification are now
  derived from one walk of the parser that actually shipped, so a command
  cannot satisfy one contract and quietly miss another. Three holes closed:
  `daecore store import --help` rendered argparse's raw `{archive,list,detach}`
  brace wall because its group was never finalized; a leaf under `reports`
  could pass its handler check by inheriting the bare-group default and would
  have dispatched to the stats report; and a command with no visibility row
  defaulted to operator-visible, so `memory erase-query` was published by
  omission rather than by decision. Every command hidden from normal help now
  declares where its exact spelling is printed or invoked, checked against the
  real source. The exit-code lint gate scans the CLI package recursively —
  every command owner in a subpackage was previously unchecked. Supported
  successful argv behavior and exit codes are unchanged. The nested brace wall
  and the misleading diagnostic for a mistyped option value (`--tier working`)
  are corrected.

- **Removed: the proactive Salience surface has no production entry point
  (2026-08-24).** Salience was never finished, but it was wired to run:
  Claude prompt, tool, and compaction hooks relayed every event to daemon
  `/salience/evaluate` and `/salience/reset` routes, a `[salience]` config
  table and related environment switches tuned it, a daemon singleton warmed and
  held its state, `daecore reports inspect salience` read its audit log, and a
  plaintext decision log accrued beside the encrypted store. All of that is
  gone. Daecore no longer turns a prompt, edit, shell command, command output,
  task-list change, or compaction into retrieval, budget mutation, an audit
  write, or unsolicited context. The engine and its direct tests remain in the
  source tree as inert code for a later redesign, and its coordinate-bias scorer
  moved in beside it. A negative architecture guard proves that ordinary CLI
  construction, daemon startup, MCP connection,
  setup, configuration, environment variables, and `DAECORE_SHOW_DEV` cannot
  reach it. The exact retired hook files, settings entries, and logs were
  removed once from the operator-controlled installation; no migration or
  cleanup path ships. The `[salience]` and `[retrieval]`
  configuration tables are now rejected with a message naming the retirement —
  an existing `daecore.toml` that sets either one will refuse to load until the
  table is removed, the same way the earlier `[embedder]`, `[reranker]`, and
  `[induce]` retirements behave.

- **Removed: `daecore_session_token_budget` (2026-08-24).** The MCP tool
  returned a stateless arithmetic suggestion — remaining context divided into a
  result count — presented as if it were measured telemetry. Nothing measured
  anything. Callers should size their own requests; `recall` already bounds its
  packet.

- **Removed: the near-duplicate shadow evidence subsystem (2026-08-24).** The
  calibration campaign it served is complete and no evaluation, script, or
  release gate still reads it, so `daecore reports near-dup-shadow`, the
  capture module, its three environment variables, its janitor exemption, and
  the forget/correction redaction obligations it imposed are removed. The
  retired shadow no longer writes plaintext candidate wording outside the
  encrypted store, closing the exception that surface required. Existing
  Daecore-owned shadow artifacts on the operator-controlled installation were
  inventoried and deleted during the one-time cut; no reader, migration, or
  cleanup utility remains in the product. The write-time near-duplicate gate itself is
  unchanged — its match decision, bias-to-insert
  failure behavior, reinforcement transaction, lifecycle event, returned
  disposition, and degradation reporting are all product behavior and were
  compared case by case at the remember boundary before and after removal.

- **Added: one release-governed execution-profile authority for the three
  fixed model roles (2026-08-21).** Each installation now runs exactly one
  release-registered execution profile — CPU, Vulkan, or the CUDA hybrid —
  recorded in a content-free `~/.daecore/execution-profile.json` and answered
  by `daecore.inference.profile` for install, update, indexing, watched-file
  deltas, query embedding, reranking, classification, health, Doctor, and
  status alike. Product code no longer infers placement from
  `onnxruntime.get_available_providers()` or install order, and the
  `DAECORE_USE_GPU` environment override is removed: a missing or unreadable
  record serves a deterministic CPU floor with the fault and its one repair
  command (`daecore update --accelerator auto`) visible everywhere.
  New installations default to automatic acceleration, headless included:
  deterministic rules (Windows or Linux x64 with supported NVIDIA hardware →
  the CUDA hybrid; with a supported AMD or Intel GPU → Vulkan; everything
  else, Windows ARM and macOS today included → CPU) followed by a
  real-model execution check. Every required bundle downloads, verifies, and
  probes before install reports ready — first use never starts a hidden
  download — and a failed accelerated setup keeps the safe active profile
  (CPU on a new install), exits partial (`4`), keeps resumable downloads, and records the
  unfinished target with its exact repair. `daecore install --accelerator`
  and `daecore update --accelerator` accept `auto|cpu|vulkan|cuda`; explicit
  overrides refuse unsupported machines with the supported list. Profiles
  place five roles separately (corpus embedding, query embedding, reranking,
  bulk classification, asynchronous write classification): the CPU-query /
  Vulkan-corpus pairing is now an explicit release-owned
  embedding-compatibility contract bound into the build contract and served
  generation and re-verified on the query and delta paths; the bulk
  classifier may use only providers registered for its exact artifact; the
  write classifier stays CPU; CPU-only reranking remains disabled and served
  visibly as fusion order.
  Profile transitions separate staging from activation: the candidate
  runtime is provider-verified and its models prepared **before** any
  pointer moves. The candidate's journaled update transaction then rebuilds
  the index when the corpus provider or realization changes, flips the
  runtime and profile record, and verifies them before it commits; a failure
  before commit restores the complete prior runtime and index, so a mixed
  pair is never served. A daemon that fails to restart after commit leaves
  the update incomplete until a retried update restores service. Ordinary
  `daecore update` preserves the recorded profile.
  The daemon now owns one resident document-embedding session for
  watched-file deltas (no more multi-second cold load per changed file);
  only inserted or changed chunks embed, in bounded batches that release the
  GPU between batches so interactive reranking is never held
  behind a long file update. Steady-state accelerator failures share one
  bounded retry/circuit-breaker: the failed session retires, remaining
  retrieval stages continue, and the response, `/health`, `daecore status`,
  and Doctor all mark the degradation — no automatic profile change or
  rebuild. Doctor now counts only local compute providers as acceleration
  (an Azure stub provider can no longer produce a GPU pass), deep execution
  probes follow the active per-role placements, the runtime-route check
  probes the active runtime interpreter, and pending-rebuild, invalid
  profile state, unfinished activation, suspect degradation, and explicitly
  declined acceleration are distinct findings. `/health`, `daecore status`, and `daecore models
  status` expose the active profile, per-role realizations, and any pending
  or suspect state from one cheap bounded snapshot.

- **Fixed: serving runtimes now own their model-cache protection
  (2026-08-21).** The embedder, selected reranker realization, and classifier
  add their verified bundle to the invoking runtime's lease after staging,
  outside the stage lock. A lease-publication failure now produces a partial
  preparation result and skips collection instead of being hidden as advisory
  cleanup. Runtime disappearance starts a separate durable seven-day absence
  clock; one failed path check can no longer erase ownership. Collection also
  keeps the global cache lock out of blob cleanup, refuses to queue live recall
  behind another process's reranker download, accounts for interrupted blob
  publication residue, reports incomplete bundle metadata without disabling
  safe hard-link cleanup, and never restores a partly deleted bundle to its
  serving path.

- **Removed: parser rule induction and its unused metadata plane
  (2026-08-21).** The frequency miner, `.daecore/induced-rules.json`
  sidecar, manual rule application, `[induce]` configuration, optional parser
  span classifier, and parser-artifact build-contract field are gone. They
  attached arbitrary metadata that no search, ranking, filtering, or delivery
  path consumed. The sole parser still records its structural `ShapeVerdict`
  directly in `metadata.parser_trace`, and the release facet classifier still
  stamps canonical semantic units after parsing; neither may change chunk
  membership. Parser, workspace-policy, and global-corpus identity contracts
  are versioned forward rather than carrying compatibility fields; an existing
  installation performs one governed rebuild under the new contract.

- **Hardened: release-fixed model stack with content reuse and rollback-safe
  collection (2026-08-21).** The embedder, reranker, and classifier are now
  fixed by the Daecore release; model selection through `[embedder]`,
  `[reranker]`, `lora_dir`, the
  classifier-directory override, arbitrary-model/bundle escape hatches, the
  dormant custom embedder/bundle distributor, adaptive custom reranker, and
  optional fourth span-classifier path are retired. Official model changes
  arrive as immutable manifest updates through governed profile transitions;
  runtime-only rollback remains available when the embedding execution
  identity is unchanged. Managed artifacts now hard-link identical
  installed bytes through `models/blobs/sha256`, avoiding both a network
  request and a second disk copy when files recur across roles or revisions.
  Publication carries exact per-file hash proofs through atomic replacement,
  reducing a fresh untransformed artifact from two full reads to one. Each
  prepared runtime atomically leases its exact bundle manifests; even a table
  that repeats the release model ID is rejected rather than retained as
  compatibility residue. The daily collector and `models prepare` retain
  every still-existing runtime sharing a relocated model store and every ready
  reranker realization the runtime may already be serving. A degraded
  preparation preserves its prior valid lease instead of dropping a bundle a
  running process may still serve. Collection blocks on ambiguous lease or
  directory evidence, skips active stages, ages resumable transfers for seven
  days, removes unreferenced bundle/blob data with audit records, and degrades
  cleanly on filesystems without hard-link support. POSIX hard-link publication
  no longer invalidates its own proof through `ctime`; caller hash proofs bind
  pool adoption to the same file identity, one lock is acquired per stripe,
  and failed receipt writes never falsify byte verification. Resolved path
  aliases, malformed-lease diagnostics, and permission failures are handled
  explicitly. `[maintenance] artifact_prune_enabled` is normal policy for both
  daemon and refresh hygiene, with the environment switch retained as the
  wider emergency stop.
  `models status`
  JSON schema 2 adds unique payload bytes, hard-link savings, staging bytes,
  collection eligibility, and lease blockers.

- **Changed: one managed delivery layer for the embedder, reranker, and
  classifier bundles (2026-08-20).** All three roles now deliver through one
  shared managed-artifact layer: pinned immutable Hugging Face revisions,
  complete per-file manifests with exact byte counts and digests (source and
  installed identities recorded separately where Daecore transforms a file),
  streamed verification, cross-process locking, resumable staging in a stable
  sibling directory, and sentinel-last atomic publication. Managed bundles
  live under `~/.daecore/models/managed/<bundle>/<revision>-<manifest>/`, so a
  new revision stages beside the previous one, CUDA and Vulkan reranker
  realizations coexist instead of overwriting each other, two runtimes can pin
  different revisions, and rollback serves the retained older bundle offline.
  The source-checkout repository-models fallback is removed: source and
  installed runtimes share the same per-user cache; `DAECORE_MODELS_HOME`
  remains a storage-location override, not a model selector.
  `huggingface-hub` 1.x is now supported and is what a fresh install resolves
  to, so downloads use the hub's Xet-backed transfer path on supported
  platforms; the window stays open below 1.0 for the evaluation retriever and
  classifier trainers' pinned transformers. Existing installs re-download their
  bundles into the new layout on the first preparation (roughly 750 MB–1.3 GB
  depending on the reranker realization): the old flat
  locations are not adopted, because they carry no per-file manifests to
  verify against. Legacy copies are preserved for the immediately retained
  older runtime; runtime leases now let the bounded collector remove revisions
  no still-installed runtime needs.

- **Added: `daecore models prepare` and `daecore models status`
  (2026-08-20).** `models prepare` downloads, verifies, and functionally
  probes the release model bundles, reporting full readiness (exit 0),
  documented degradation such as fusion-only search or deterministic stamping
  (exit 4), or failure (exit 1) — never a success shape over a failed
  component. `models status` is read-only and offline, with a versioned
  `--json` form; it reports each role's identity, pinned revision, selected
  reranker realization, cache location,
  expected bytes, and exact readiness, saying "verified" only after hashing
  the registered artifacts. Install runs the shared preparation directly as
  its `models` step (`--skip models` replaces `--skip warm`), update prepares
  the promoted runtime's bundles through that runtime's own
  `models prepare` — a hard preparation failure there fails the update's
  verdict rather than reading as complete (`--skip-models` replaces
  `--skip-warm`) — and Doctor's repair inbox offers the same operation as the
  `models.prepare` recipe.

- **Removed: `daecore runtime warm` and the warm-state marker (2026-08-20).**
  The command is retired with no alias; `daecore models prepare` is the
  successor. The persistent `warm-state.json` skip marker, the per-role
  in-process staging locks, the pid-scoped download scratch directories, and
  the heuristic cache-location detection for managed bundles are retired with
  it — readiness now means exact verified bytes. The new runtime has no reader
  or upgrader for the retired marker and paths; it leaves their bytes untouched
  so only the retained old runtime can use them for offline rollback.
  In-memory model loading remains the daemon's
  background job; a preparation run never claims the daemon is warm.

- **Fixed: clean checkouts can run the release smoke gate (2026-08-20).**
  Classifier asset-isolation tests now supply a tracked synthetic held set
  through the validator's explicit `--held` input instead of depending on
  ignored private campaign evidence. The same path is regression-tested to
  reject sealed-held overlap, and the release workflows now label their
  immutable GitHub Action pins with the exact verified release tags.

- **Fixed: installed lifecycle and recovery verification closes false-success
  paths (2026-08-20).** First install now preserves its approved source preview
  while re-freezing only the exact project files that host setup wrote, so its
  own `AGENTS.md`/host integration changes no longer invalidate the index build
  and unrelated concurrent edits still fail closed. Local-artifact updates no
  longer fall through to a registry replacement, install never changes the
  ONNX provider unattended, checkpoint inspection cannot dirty the sealed
  checkpoint, and daemon shutdown tolerates the narrow listener-release race
  without ever terminating an unidentified process. CLI results now distinguish
  detected drift from required-stage failure, and the installed verifier proves
  positive index state, recovery identity, and content read-back instead of
  treating a successful process exit as completion. Setup now records the
  shipped acceleration default alongside host-integration intent, and Doctor
  reports a registered reranker with no supported local provider as an honest
  fusion-only degradation instead of a missing-required-model failure.

- **Added: installed-release verification and independent CI evidence
  (2026-08-20).** A state-isolated verifier binds the exact wheel and source
  archive named by the release-custody manifest, proves the installed package
  and console entry points, compares runtime members byte-for-byte, exercises
  public lifecycle read-backs, and emits a content-free receipt that records
  every unrun obligation. CI now separates lint, source, packaging, and wheel
  checks; the wheel check covers the supported operating-system and Python
  matrix, while publishing authority exists only in the release-only job.

- **Fixed: interrupted restore recovery no longer accepts a torn home
  (2026-08-20).** When a restore journal names work in flight, recovery now
  evaluates that journal before treating an unchanged coarse installation
  identity as proof that rollback is unnecessary. A restore killed between
  metadata and project replacement converges to its verified predecessor, and
  spent recovery artifacts may be removed after verification without granting
  any further canonical-store mutation.

- **Added: named kill boundaries for governed assurance state (2026-08-20).**
  The assurance ledger append, repair admission, repair commit, checkpoint
  creation and publication, and canonical restore now carry crashpoints, so
  their durability claims can be tested by stopping the process between two
  syscalls rather than by raising an exception the interpreter unwinds. The
  boundaries are inert in every normal process and are exercised only by the
  drill suite.

- **Removed: autogenous performance tuning is retired (2026-08-19).** The
  `daecore.optimization` package — the bounded tuning analyzer, its
  hard-invariant family, the per-axis adjustment bounds, and the CFGT potential
  account — never had a caller and no longer ships. No code path ever wrote
  tuning state, so there is nothing to read back. The `apt` repair source is
  removed with it: repair provenance was an admission-time authorization
  argument that was never persisted in the repair projection or in any ledger
  payload, so automatic repair admission now names exactly the three sources
  that have producers — monitor, standard, and deep. There is no successor, no
  compatibility alias, and no migration.

- **Changed: the owned-memory lifecycle is derived from typed events and exact
  deadlines (2026-08-18).** Strength, half-life, decay, demotion thresholds,
  reinforcement counters, and per-tier population caps are removed with no
  successor field and no compatibility alias. A revision now carries a
  `tier_mode` (`auto` / `pinned_short` / `pinned_long`) and becomes dormant a
  fixed interval after its latest qualifying event — 30 days short, 180 long.
  Qualifying events are creation, receipt-backed delivery of that exact
  revision at a visible top-five rank, an explicit grounded/confirmed
  annotation or validated assessment, exact-duplicate reaffirmation, and
  explicit revival. Receipt-backed top-five delivery on three distinct UTC
  dates inside a rolling 30-day window promotes an automatic revision to long
  for a year, renewed by each later qualifying delivery; a pin is an operator
  decision policy never overrides. Attention is a two-state axis
  (`active` / `dormant`) — the retired `candidate` / `established` third state
  has no successor, and dormancy means outside the working set, never erased
  or unsearchable. Every stored lifecycle field is a projection of one
  derivation and can be revalidated against the revision's own events.

- **Changed: one recall operation replaces the per-facet tool family
  (2026-08-18).** `recall(query, focus, max_results, as_of)` ranks eligible
  source projections and owned memory together in a single pass and returns
  one flat packet in one shared relevance order. `focus` is presentation
  intent — it selects headings and cue emphasis and never changes the query,
  the candidates, the scores, the order, the delivered identities, or the
  excerpts. `brief`, `recall_memory`, `recall_decisions`,
  `recall_constraints`, `recall_mechanism`, `recall_procedure`,
  `recall_risks`, and `inspect_evidence` are removed without aliases;
  `recall_timeline`, `recall_history`, and `inspect_memory` remain.
  `max_results` is the item cap only — the packet's evidence budget is a
  separate character bound that shortens excerpts down a deterministic ladder
  before omitting any higher-ranked distinct atom, and records every omission
  with its reason. An excerpt that is only a prefix says so. Sealed source
  chunks excluded from current-state retrieval are reported in both the
  rendered packet and the empty-result reply.

- **Added: delivery receipts as the sole automatic lifecycle-credit path
  (2026-08-18).** Lifecycle credit is granted only at a trusted
  acknowledgement boundary: a recall attaches a sealed, response-digest-bound
  receipt, the host relay acknowledges it through the `daecore/receipt/ack`
  extension method, and the server settles the delivery in one transaction
  that revalidates eligibility under lock. Being surfaced, ranked, or read is
  not evidence about a record. Retained delivered-query occurrences and their
  final ranks are inspectable per revision; an operator can erase one whole
  query occurrence without withdrawing credit already earned from it.

- **Changed: encrypted memory schema v6 completes the clean lifecycle cutover
  (2026-08-18).** Schema v6 rebuilds the record and event tables and
  drops the retired lifecycle columns rather than translating them: a deadline
  computed from a decayed score would be fabricated evidence. Record bodies,
  identities, lineage, and the full typed event ledger transfer unchanged; a
  legacy tier pin is cleared rather than reinterpreted as new operator
  evidence, a legacy-dormant revision stays dormant through a retained
  `DORMANCY` latch, and every other owned revision becomes active as of the
  cutover through an explicit `REVIVED` event — so a migrated record satisfies
  the same stored-equals-derived invariant as one the runtime wrote. The
  The development cutover was performed offline against a verified backup and
  compared field-by-field against a fresh lifecycle derivation. Existing
  recall-query telemetry and its derived weak-evaluation candidates move
  byte-for-byte out of active production paths into a private diagnostic
  archive only after the store verifies; unrelated operational logs stay in
  place. Its temporary command, implementation, and migration-only tests were
  removed after verification; the released runtime contains no legacy branch
  or forwarding behavior and opens only the current store schema.

- **Added: exact evidence inspection for retrieved references
  (2026-08-18).** The `inspect_memory` tool and matching CLI inspection
  surface resolve one source-projection chunk or generated-memory record by
  identity, returning provenance, nearby corpus context, or bounded memory
  events and revision links without rerunning relevance search. An owned
  revision also exposes its derived lifecycle state together with the exact
  qualifying event the deadline runs from, so the derivation is inspectable
  rather than asserted. Event pagination is an opaque continuation token this
  surface issued; an unrecognized token is refused rather than silently reset.

- **Removed: the content scanner and its quarantine workflow are retired
  (2026-08-15).** Daecore performs structural admission and format validation,
  not semantic content-safety classification of operator-owned corpus or
  generated memory. The injection-pattern scanner, quarantine bodies and
  tombstones, record flags, and every read/write/import/projection gate that
  consumed its verdict are removed, along with `daecore memory clear-flag`,
  `daecore memory map --flagged`, `daecore store import archive
  --allow-unscanned`, `daecore install --check-records`, and the scanner rows
  in `daecore doctor`. No alias, compatibility reader, or renamed successor
  remains. Retrieved text stays provenance-bearing evidence that cannot grant
  command, consent, repair, or mutation authority; export, network egress,
  host consent, encryption, integrity, and typed operation admission are
  unchanged and independently enforced. The canonical store, retrieval index,
  and portable archive schemas each advance once, so a store or archive
  written before this change is refused rather than silently converted.

- **Fixed: managed recall guidance names the required query field
  (2026-08-13).** Targeted recall tools keep one strict input spelling:
  natural-language evidence questions belong in `query`, not `question`.
  Generated host instructions now state that contract directly instead of
  relying on the tool schema alone.

- **Removed: the browser Console is retired (2026-08-13).** The
  `daecore console` command, `daecore[ui]` extra, FastAPI backend, React/Vite
  workspace, bundled frontend assets, graph/SSE/demo helpers, and UI-only
  repair scripts are removed together. No alias or compatibility stub remains,
  and release builds no longer require Node or pnpm. Local query logging stays
  available to CLI diagnostics, maintenance, and evaluation. Any future UI is
  a new, separately scheduled implementation rather than a continuation of
  this surface.

- **Changed: configuration now has one installation authority with stable
  workspace stanzas (2026-08-13).** Operator settings live only in
  `~/.daecore/daecore.toml` (`schema_version = 2`); the machine-owned registry
  remains `~/.daecore/config.toml`. Repository `daecore.toml` and
  `.daecoreignore` files are one-time intake inputs and otherwise inert, and
  the retired `--config` / `DAECORE_CONFIG` selectors are removed. The daemon
  validates stable saves within about one to two seconds, automatically runs
  cache-aware corpus rebuilds for ordinary workspace policy changes, and
  stages model/index geometry for plain `daecore refresh`, which selects the
  required all-workspace cold build internally. Invalid authority bytes leave
  the served generation intact and pause corpus work only; generated-memory
  work and native-memory mirroring continue without changing the host files.
  Corpus edits remain queued while policy work is paused, and repeated
  automatic rebuild failures stop at a durable manual-retry boundary instead
  of retrying without limit. Candidate server imports remain
  configuration-pure; before activation, the candidate now loads the exact
  live configuration authority and registry it is about to serve. The temporary
  configuration cutover bridge was removed after the controlled local cut. Managed
  host refresh no longer inherits the directory where `daecore update` was
  launched, and setup rejects duplicate planned targets before its first
  write.

- **Added: the five-facet classifier successor completed qualification
  (2026-08-13).** The Standard GLiClass Base v3.0 fine-tune uses 59,886
  training rows, a 768-token input, and the fixed weighted-BCE recipe. Its
  embedding-only qint8 bundle scored 0.967588 macro average precision on the
  untouched 1,300-row promotion panel, including 0.913502 for decision and
  0.957822 for procedure, with serving parity and every registered gate
  passing. The exact qualified bundle is preserved locally. Remote publication,
  default-model replacement, and complete restamping remain separate pending
  work.

- **Changed: classifier evaluation now has one domain-owned working surface
  (2026-08-15).** The misleading `facet_routing` workspace name is retired:
  facets provide soft ranking evidence and do not route or filter default
  recall. Current contracts, scripts, compact experiment history, and results
  now live under `eval/classifier`, with reusable mechanisms grouped under
  `eval/classifier/scripts` and immutable conclusions under
  `eval/classifier/history`. Private data and retained local results live under
  `eval/private`, including `eval/private/classifier/results`. Rejected
  objectives, preflight harnesses, recovery-only tools, legacy classifier
  builders, and their obsolete tests were removed after their measured
  outcomes were summarized. The inference owner is now
  `daecore.inference.classifier`, the local model root is `models/classifier`,
  and the explicit override is `DAECORE_CLASSIFIER_DIR`; no legacy aliases are
  retained.

- **Changed: terminal classifier artifacts no longer occupy the live
  workspace (2026-08-13).** Rejected and superseded runs retain their reports,
  logs, manifests, and hashes, while 69 terminal model blobs, 25 completed
  Kaggle stage copies, and three terminal private stage bundles were removed.
  Paid judgments, allocation receipts,
  calibration and promotion panels, the alpha ledger, and the complete
  qualified final-v2 run remain intact. Two byte-identical historical training
  bundles keep their original paths through receipted NTFS hardlinks.

- **Added: ordinary source changes synchronize automatically, with one
  installation-wide control (2026-08-11).** The daemon watches every enabled
  registered workspace and consented native-memory mirror by default. A daemon
  replacement, including one performed by `daecore update`, now catches edits
  and deletions that landed while the watcher was briefly down. `daecore sync`
  catches up all eligible sources now; `sync --auto` catches up first and only
  then enables automatic synchronization; `sync --off` turns both automatic
  lanes off without disabling the daemon or MCP; and `sync --status` shows the
  saved policy. The retired per-workspace `[live_reindex].enabled` setting is
  rejected with the exact file and key to remove so two controls cannot
  disagree; no compatibility migration rewrites operator configuration.
  Workspace source, discovery, or ignore edits in the installation authority
  rebuild the affected workspace automatically after the new policy validates.
  A pause left by the older manual-refresh behavior is
  retried automatically at the next daemon start; `daecore sync` is the
  explicit fallback if it still cannot converge.

- **Changed: sync and rebuild are separate jobs (2026-08-11).** Normal edits do
  not require a manual command. `daecore sync` is the catch-up control when an
  operator wants one; `daecore refresh` is an explicit cache-aware rebuild or
  repair; and `daecore refresh --all --cold` is the explicit clean-room path
  that reuses no prior build cache. Watchers, sync, and update never choose a
  cold rebuild. A plain operator `daecore refresh` does select an all-workspace
  cold build when a staged model/index geometry change makes reuse invalid.

- **Changed: the report command family is now the plural noun `daecore
  reports` (2026-08-11).** Bare `daecore reports` opens the normal stats view,
  while `reports stats`, `reports ingestion`, `reports explain`, `reports
  inspect`, and the hidden diagnostic modes keep their existing jobs. The old
  singular `daecore report` spelling is removed with no alias. The live command
  census is 60 invocable commands, 42 visible in ordinary help. Machine clients
  should note two intentional contract changes: status now includes saved sync
  policy and watcher state, and ingestion reports default to a bounded list
  that mixes admission and parser problems so neither can hide the other;
  `--path` or `--all` requests the underlying evidence.

- **Fixed: managed update now leaves one usable runtime and finishes required
  data work before reporting success (2026-08-11).** The pipx executable is a
  small, verified launcher for `runtime/current`; update repairs that launcher
  after promotion instead of treating the older seed environment as a second
  Daecore runtime. When a new schema, embedder, or classifier requires data
  work, update runs the existing cache-aware owner, checks the result through
  the promoted runtime, and fails if work remains. It never converts that work
  into `refresh --all --cold`. Unless `--no-restart` was explicit, the promoted
  daemon is brought back even when data convergence fails, so the watcher is
  not left down.

- **Fixed: the final audit pass closes several misleading success surfaces
  (2026-08-11).** Setup no longer calls a changed managed Markdown section
  unchanged; Doctor counts only active memory records and bounds long source
  lists; a recovery receipt says recovery occurred only after the terminal
  state confirms it; ingestion reports retain bounded evidence when every
  source row is filtered or malformed; and successful `SystemExit` events are
  recorded as completed rather than shown as crashes.

- **Fixed: MCP recovery now reports a deliberate disable fence accurately
  (2026-08-09).** An unconfirmed call stopped by an operator disable sentinel
  names `daecore enable` as the recovery action. Transient reconnect failures
  still advise a retry, so agents no longer loop against an intentional fence.

- **Fixed: config loading no longer imports the indexer and admission model
  stack on every command (2026-08-08).** Registry fingerprinting needs only
  the index schema version and one ignore-policy hash per workspace. Those
  values now come from lightweight owner modules; the indexer is imported only
  for a workspace that actually declares `daecore.toml`. Toml-less registry
  folds no longer load sqlite-vec, numpy, the prototype scorer, or the admission
  cascade. Callers import the owning admission modules directly; the package
  root carries no compatibility export map. The fingerprint value is unchanged,
  so stored config remains valid. The unused package-root `Daecore` alias is
  also removed; programmatic store users import `MemoryStore` from its owner.

- **Removed: the `gpu-directml` and `gpu-cuda` package extras (2026-08-09).**
  Managed update is the one provider-install path, because it verifies a
  fresh runtime before activation.

- **Fixed: runtime updates preserve the provider the active runtime actually
  serves (2026-08-09).** Explicit updates use the fixed CPU/CUDA/Vulkan
  plans and one provider-execution gate before the atomic switch. A healthy
  Vulkan install is not replaced by CUDA unless the operator requests a
  provider change with `daecore update --accelerator vulkan|cuda|cpu`.

- **Changed: runtime installation is explicit and passive update awareness
  cannot install code (2026-08-09).** `daecore update` is the single public
  update, repair, and provider-switch command. A bare run checks the newest
  stable PyPI release and may cross a major-version boundary; `--source` now
  accepts only a local checkout. The `--auto`, `--check`, `--json`, `--full`,
  and `--project-root` paths, the background installer, and Doctor's duplicate
  update check are removed. The daemon may refresh one small release-notice
  record without blocking startup, but only an explicit update may build,
  verify, flip, restart, or repair a runtime. Interactive users see at most one
  notice per day, newly bound agent sessions receive an inform-only notice,
  and `DAECORE_UPDATE_CHECK=0` disables both passive surfaces.

- **Changed: `daecore doctor` reports 47 checks instead of 63, and several
  renamed (2026-08-08).** The report had grown a row per probe rather than a
  row per question, so probes that share one evidence surface argued with
  each other on screen: a cold daemon printed two rows that both read as
  failures (`daemon-pidfile` and `daemon-health`, each saying "no daemon
  listening; … n/a") for what is the normal launcher-started state, and the
  three generation probes SKIP-cascaded into each other whenever the pointer
  was the thing at fault. Probes that answer one question now compose into
  one row whose status is the worst arm's, keeping the causality visible.
  Renamed rows: `daemon-pidfile` + `daemon-health` → `daemon`;
  `generation-pointer` + `generation-integrity` + `generation-publication` →
  `index-generation`; `keychain-unreachable-at-startup` +
  `tpm-unavailable-after-opt-in` + `machine-derived-tier-refused` →
  `keystore`; `residency-decision` + `residency-skip` → `build-residency`;
  `mcp-rate-limit` + `read-audit-rate` → `mcp-traffic`; `env-vars` +
  `env-shadow` → `environment`; `setup-schema-version` → `store-schema`;
  `live-reindex` folded into `live-reindex-watcher`. The setup and MCP
  wiring rows (`setup-template-drift`, `setup-sentinel-orphans`,
  `setup-split-scope`, `setup-context-binding`, `mcp-json-paths`,
  `mcp-json-template-hash`, `codex-cli-config-home`) became `host-templates`
  for static file state and `host-runtime` for behavioral evidence;
  `host-templates` reports user-scope drift once for the whole install
  rather than once per registered workspace. Removed: `sample-query`, which
  counted chunks and never ran a query, and `project-key-decrypt-fail`,
  which probed a file the current key derivation does not persist. Scripts
  parsing `doctor --json` by check name need updating; the renames are
  mechanical. The Doctor JSON schema is now version 2 so consumers can reject
  the old check-name set explicitly.

- **Changed: useful context that is not a defect now reports INFO rather than
  WARN (2026-08-08).** A machine with no GPU, an append-only history carrying
  an imported-timestamp skew flag, and superseded index files the next prune
  reclaims do not mean the installation is unhealthy. Operator-customized host
  files are also INFO because the edits may be intentional. An INFO row may
  include optional guidance, but it does not count as a warning or failure and
  `--fix` never prompts or applies a repair for it.

- **Fixed: `doctor --fix` no longer asks permission to run a repair that
  cannot work (2026-08-08).** Merging checks into one row merged states with
  different repair capability. A Codex config with a TOML syntax error is one
  the setup engine cannot heal — it splices its own block in and then
  validates the result, which still carries the operator's error, so planning
  raises before anything is written. Merged into the repairable host-templates
  row, that state started prompting for a re-render and then failing. A
  finding can now declare the operator instruction for a state `--fix` cannot
  converge; the repair is skipped without asking and the check's own
  instruction is printed in the manual-actions list, in place of a
  description written for the repairable case. The declaration is per finding
  rather than per check, so a row that also carries genuine template drift
  still names exactly what needs a hand.

- **Fixed: `doctor --fix --json` is refused before Doctor runs any checks
  (2026-08-08).** The incompatible flags were previously rejected only after
  the full battery, making an operator wait through daemon, Codex, and
  encrypted-store probes for a usage error. The refusal now happens first.

- **Fixed: CLI flags that were accepted and then quietly disobeyed
  (2026-08-08).** `reports telemetry --days 0` selected a seven-day window on
  `--oci` and the whole log on `--routing` — the same flag, on the same verb,
  meaning opposite things, because both views resolved it with `days or
  <default>`, which cannot tell "not given" from "given as 0". Zero now means
  "no window" everywhere, each view keeps its own default, and a negative
  window is refused instead of clamped. `runtime versions --limit 0` returned
  nothing and rendered it as "no auto-update events recorded", telling an
  operator with a full history that nothing had ever happened; a negative
  limit printed MORE rows than the default, because the underlying slice read
  it as "drop that many from the end". Both are refused now, at the verb and
  in the reader.

- **Changed: setup host discovery trusts one repository and has one read-only
  path (2026-08-10).** Reading a workspace's `CLAUDE.md` files runs `git ls-files`,
  which refuses a repository whose directory owner differs from the current
  user — routine on Windows for a repo created from an elevated shell, and
  the reason the probe carries its own `safe.directory` grant. That grant was
  `*`, which trusted every repository on the machine for the life of those
  commands. It now names the repository Git will discover, resolved by
  walking up to the enclosing `.git` rather than trusting the directory
  passed in, so the grant still matches when the probe is rooted at a
  subdirectory. The filesystem fallback now follows the same boundary as Git:
  it enters registered submodules but stops at independent nested repositories
  and linked worktrees. Codex setup and Doctor use one whitespace-tolerant
  `CODEX_HOME` resolver. `daecore setup --check` is the sole write-free setup
  path and works from a source checkout; the parallel setup `--dry-run` mode is
  removed. Running setup from the user home no longer mistakes user-scope host
  files for project-scope copies.

- **Fixed: host-configuration ownership survives host rewrites
  (2026-08-10).** Some hosts re-serialize their JSON configuration and remove
  Daecore's in-band ownership markers. Setup, host alignment, Doctor, and
  uninstall now use the same template-anchored identity and content-hash
  derivation, so marker removal alone starts no rewrite loop and a real edit
  remains protected. Hash basis 2 distinguishes this projection from older
  stamps. Matching legacy content refreshes as metadata; divergent content
  requires review without being labelled an operator edit. Alignment stamps
  the document after rewriting it, explicit
  null hook arrays and markerless duplicates converge in one pass, and a
  missing ownership template fails visibly. Uninstall removes markerless hooks
  only when their event, command, and owned script path match, preserves
  foreign peers, and a full uninstall run from the user home omits the
  impossible duplicate project half instead of crashing.

- **Changed: the CLI no longer loads the memory store to print help
  (2026-08-08).** Three fixed costs were paid on every invocation whatever the
  verb: the `daecore.cli` facade imported all 25 command modules so it could
  re-export their names, the parser bound handler *functions* while building
  subparsers, and the global error boundary named its designed failures in
  `except` clauses — which pulled in `daecore.memory.store`, and with it the
  SQLCipher backend, sqlite-vec and numpy, before dispatch could start.
  Command names and handlers now resolve on first use, and a designed failure
  is matched through modules that are already imported when it is handled: a
  class whose module was never imported cannot have raised the exception in
  hand, so nothing has to be imported to rule it out. A fourth cost sat one
  layer down: every command consults the due-forget watermark, a read of one
  small journal designed to answer "is there work?" before anything is opened
  — but reaching it imported `daecore.memory`, which re-exported
  `MemoryStore`, so the cheap gate cost the whole store stack to report that
  there was nothing to sweep. Store classes now come directly from
  `daecore.memory.store`, and the forget module imports that owner only when
  it actually opens a store. No dynamic compatibility facade remains.

  Cold-import regression tests pin that parser construction imports no command
  owner and dispatch imports only the selected owner; the numeric stack stays
  absent until a verb genuinely needs it. Operator output is unchanged,
  including under `--debug`.

- **Changed: overlapping CLI commands consolidated or removed
  (2026-08-10).** Together with the later sync control, the invocable surface
  goes from 73 real commands to 60, and default help to 42 operator commands.
  Retained behavior moved to
  one owning command; `discover` was removed because `absorb` already shows the
  exact resolved plan before asking for approval:

  | Was | Now |
  |---|---|
  | `daecore discover` | removed; use the resolved plan and approval shown by `daecore absorb` |
  | `daecore report info` | `daecore reports stats` |
  | `daecore report oci` / `routing` / `observability reset` | `daecore reports telemetry --oci` / `--routing` / `--reset` |
  | `daecore memory budget` / `memory graph` | sections of `daecore memory map` |
  | `daecore memory synthesize` / `memory compact` | removed; opt-in daemon maintenance owns decay and synthesis, while `merge_memories` owns explicit consolidation |
  | `daecore memory bootstrap-golden` / `capture-context` / `eval-context` / `baseline` / `eval` / `export-training` | removed; use repository evaluation tooling and library owners |
  | `daecore version --limit` (update history) | `daecore runtime versions` |
  | `daecore refresh --rebuild-global` | `daecore refresh --all` |

  `runtime hosts`, `reports telemetry`, and `reports near-dup-shadow` are now
  hidden from default help; like every developer verb they stay callable by name and appear under
  `DAECORE_SHOW_DEV=1`. Renames are a clean cut: an old name no longer parses.
  `reports stats --json` inherits the payload from the retired `report info`, but now returns
  a non-zero exit for a reportable unhealthy state such as a missing index.
  `memory map --json` wraps the former budget and graph payloads in the standard
  machine envelope. Human and JSON stats both report a malformed config instead
  of crashing. Finally,
  `reports telemetry --reset` refuses `--days`/`--tool` instead of silently
  ignoring them. Evaluation and training-data preparation remain available to
  source-tree tooling through `eval/`, `daecore.eval`, and
  `daecore.memory.training`; live context-bundle capture and the installed CLI
  harness are retired with no hidden replacement.
  `brief`, `search`, and `memory search` were deliberately left alone pending
  a design proposal.

- **Fixed: `reports stats` names all three models and works before the first
  index (2026-08-08).** The classifier reported only a yes/no
  while the embedder and reranker named themselves; it now reports its bundle
  id and version (or the path of a bring-your-own bundle) on the human panels
  and as a `classifier` field on `reports stats --json`. Separately, running the
  report before anything was indexed printed nothing but a refusal — the
  install facts it absorbed from the retired `report info` had to work on exactly that
  install, so they now render first and the absent index is reported as the one
  actionable finding.

- **Added: per-workspace disable and enable (2026-08-07).** `daecore disable
  <workspace>` marks one registered workspace unavailable in the registry:
  recall selection, watcher routing, `refresh --all`, the install/update
  refresh, `memory reclassify --all`, Doctor's workspace
  targets, and active-workspace selection all treat it as though it were not
  registered, and hooks stay silent in its repository through the
  registry-owned `.daecore/disabled` mirror the verbs maintain. `daecore
  enable <workspace>` reverses it; a running daemon then schedules the
  workspace's watch and applies one authoritative rescan to catch up file
  changes made while it was off — and work already buffered in the daemon's
  queue when a workspace is disabled is dropped at drain time rather than
  applied. The standalone `--scope project` surface is
  retired. Explicitly naming a disabled workspace in a recall selector fails
  loudly; `workspaces='all'` and the configured merged posture transparently
  narrow to the enabled set. A failed mirror write exits with partial-success
  status, and Doctor flags a mirror that disagrees with the registry.

- **Changed: the full-rebuild pipeline classifies after staging, under one
  honest progress surface (2026-08-07).** `refresh --all`'s first stage now
  covers walk + admission + parse + staging only; classification and embedding
  run afterwards as sequential segments of a single "ingesting sources" bar
  whose total covers both models, so the remaining-time estimate finally spans
  the expensive work. Warm facet stamps are matched set-wise against the
  serving generation next to vector reuse, the receipt names how many sections
  actually need the classifier, and an interrupted build resumes the
  classification pass from its durable batches instead of re-running it —
  including across a source-rebase adoption, where re-staging now preserves
  every already-classified row's stamp instead of erasing it.

- **Fixed: `doctor --fix` preserves a working accelerated provider
  (2026-08-09).** Vulkan and CUDA are both valid serving runtimes, so the
  automatic repair no longer treats a healthy Vulkan provider on NVIDIA as
  permission to switch it. Provider changes use the explicit managed update
  command. Doctor also detects a shadowed accelerated runtime — a plain
  `onnxruntime` installed after `onnxruntime-gpu` silently drops indexing to
  CPU, as does a WebGPU plugin whose provider did not register — and names
  the package and the fix.

- **Removed: the three-state doctor rendering and its handoff-prompt templates
  (2026-08-07).** Doctor now has one humanized surface for every home; the
  Archon-gated three-state presentation, `doctor/three_state.py`, and the
  shipped `handoff_templates.yaml` package data are retired with it. Severity
  now carries escalation on every surface: findings that mean content access
  is broken (`keychain-unreachable-at-startup`, `project-key-decrypt-fail`)
  report FAIL — failing doctor and install's terminating doctor gate — where
  the retired renderer had escalated them by name on Archon homes only.
  Degraded-but-serving conditions (`tpm-unavailable-after-opt-in`,
  acknowledged filesystem-virtualization states) stay advisory WARNs.
  Remediation routing stays keyed by check name.

- **Fixed: malformed Markdown and extreme structural rows remain bounded and
  retrievable (2026-08-04).** One-or-more-hyphen GFM delimiters and other
  contiguous pipe-table blocks retain atomicity. Extremely wide rows and
  near-limit table frames degrade to labelled bounded text instead of aborting
  a build, oversized JSONL fields preserve their complete key and value, and an
  unterminated fence recovers after one bounded fence span so later headings
  remain discoverable. Documents with multiple giant structures or lines are
  scanned once rather than rescanning the remaining suffix for every split.

- **Fixed: registered model and warm-state identities now follow the artifacts
  that produce vectors (2026-08-04).** Embedder revision, graph, tokenizer, and
  serving semantics participate in index freshness and admission-cache keys.
  Proven legacy bundles remain readable, incomplete allowlisted FastEmbed
  caches repair only their missing registered files, and warm markers bind the
  resolved model directories.

- **Changed: volatile release history no longer changes document admission
  implicitly (2026-08-04).** The log-style knowledge exemplar is a bounded,
  curated public changelog snapshot rather than the live prepend-only file.
  Other public-source exemplars remain byte-synchronized. This keeps ordinary
  release notes from silently moving Stage-2 admission margins.

- **Added: spawned daemons log stderr to `~/.daecore/daemon-boot.log`
  (2026-07-29).** Detached daemon spawns previously discarded stderr, so a
  daemon that died before serving — an import error, a bind failure, a
  native crash, or an external process kill — left no artifact anywhere:
  in-process recorders (faulthandler, atexit, the CLI crash handler)
  cannot capture a death the process does not get to handle. Both spawn
  surfaces (the launcher's detached spawn and the stdio relay's cold-start
  spawn) now append the daemon's stderr to a shared boot log with a
  per-spawn header, rotated past ~1 MB with one backup. Logging is
  best-effort and never blocks a spawn; the restart failure message now
  points at the log.

- **Fixed: cold-model recalls refuse fast with a retryable warming error
  instead of timing out and restarting the daemon (2026-07-28).** A recall
  admitted while a model was still loading paid the cold load inside the
  tool deadline; under CPU contention the load exceeded the deadline, the
  post-timeout watchdog hard-exited the daemon mid-load, and the next call
  found a cold daemon again — a restart loop in which no recall succeeded.
  Recall-class tools on a serving daemon now return a structured retryable
  "models warming" error while the recall path or reranker is cold, the
  refusal itself starts the background warm-up (which now also primes the
  reranker), and the caller's retry lands warm — or served without rerank
  until the prime completes. The deadline and grace remain configurable via
  `DAECORE_MCP_TOOL_TIMEOUT_SEC` and `DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC`.

- **Changed: the stdio relay auto-negotiates the MCP 2026-07-28 sessionless
  protocol with the daemon (2026-07-28).** The relay probes `server/discover`
  once per daemon generation: a modern daemon is spoken to with the 2026
  wire contract (per-request protocol headers and `_meta` identity, no
  session affinity, host `initialize` answered locally), while older daemons
  keep the legacy handshake path unchanged. A daemon swap no longer requires
  a session re-handshake on the modern path, and the at-most-once posture
  for `tools/call` is unchanged in both eras. Era translation is complete:
  resource reads carry their spec naming header, `ping` and protocol-era
  differences are answered or absorbed by the relay, method-not-found
  answers pass through instead of resetting the attachment, and the
  synthesized handshake reports the daemon's real identity — or an honest
  failure when no modern daemon is reachable. `DAECORE_RELAY_ERA=legacy|modern`
  pins either behavior.

- **Fixed: MCP client identity is a stable connection episode instead of a
  per-request id (2026-07-28).** The MCP Python SDK v2 constructs a fresh
  per-request session object, which silently made every tool call look like
  a new client: per-client rate limiting never engaged and session-scoped
  telemetry fragmented. The relay now stamps a connection episode onto each
  forwarded request, and the server derives client identity from it (falling
  back to per-connection state for direct handshake clients, and to a
  conservative shared identity otherwise). Rate-limit buckets are also
  evicted once stale instead of accumulating for the daemon's lifetime.

- **Changed: list results carry cache freshness hints and capability
  advertisement matches delivery (2026-07-28).** `tools/list`,
  `prompts/list`, and `resources/list` return a five-minute private cache
  TTL, and the server no longer advertises subscription capabilities on the
  sessionless protocol that it does not deliver.

- **Changed: recall models warm by default during daemon startup
  (2026-07-28).** `DAECORE_EAGER_LOAD` now defaults to true, so the embedder
  and reranker sessions initialize and the reranker runs a synthetic prime in
  the background before ordinary recall. This avoids charging provider
  initialization to the first recall while keeping daemon health readiness
  non-blocking. Set `DAECORE_EAGER_LOAD=0` to retain lazy loading; locked
  startup remains content-blind, and a failed best-effort warmup still falls
  back to initialization at first use.

- **Fixed: managed runtime updates now validate MCP serving before activation
  (2026-07-28).** The server uses the MCP Python SDK v2's `MCPServer` and
  streamable-HTTP contracts throughout, including relay reconnects and
  install-readiness probes. A side-by-side candidate must import the real server and pass
  `pip check` before `runtime/current` can move. Accelerated ONNX restoration
  installs its dependencies without forcing compatible packages to upgrade,
  and a requested daemon restart that fails now returns a failed update
  outcome instead of a success receipt.

- **Fixed: direct runtime dependencies are declared directly (2026-07-28).**
  AnyIO, Starlette, cryptography, Hugging Face Hub, tokenizers, and
  prompt-toolkit are imported by Daecore itself. They are now explicit
  dependencies instead of relying on MCP, FastEmbed, or Questionary to keep
  carrying them transitively. A FastEmbed-native model also repairs a
  recognized tokenizer file omitted by an older cache snapshot from that
  model's allow-listed Hugging Face source, then retries loading once; an
  otherwise valid dependency upgrade no longer strands a stale cache.

- **Changed: `daecore memory map` is now a current-state health dashboard
  (2026-07-28).** The human view leads with projection, scanner, classification,
  and content-integrity status; groups current composition separately from
  revision history; and uses a responsive, color-optional terminal layout.
  Existing top-level JSON distributions retain their lifetime semantics, while
  an additive `current` block exposes the same current-only counts used by the
  dashboard.

- **Changed: no channel is owed a result slot it did not earn (2026-07-27).**
  Federated recall reserved up to two delivered slots for a channel that had
  produced any eligible result. Nothing bounded the rank gap that reservation
  would bridge, so the weakest kept corpus results were evicted for far less
  relevant memory. Selection now has no channel-based exception. Where no
  cross-encoder score exists — rerank disabled, the dense early-exit, a
  query-shape skip, or a paraphrase-routed query — indexed results retain the
  global BM25+dense hybrid order computed before channel admission. A global
  dense score is the fallback only for candidates that entered through a
  secondary or paraphrase lane without that hybrid position.

- **Fixed: a just-written memory survives the next recall (2026-07-27).**
  An acknowledged write is not in the index yet, so nothing has scored it, and
  a relevance-first cut dropped it every time. Rows awaiting projection are now
  reserved ahead of the cut, newest first. For budgets above one, comparable
  indexed evidence keeps at least one shared-budget slot, so a projection
  backlog cannot replace a normal recall with unscored writes.

- **Fixed: `daecore memory sync-native --confirm-detected` no longer reattaches
  a detached source (2026-07-27).** "Newly detected" was decided against the
  enabled sources rather than the full consent ledger, so a family an operator
  had explicitly detached looked new: one sync re-consented it and reimported
  every record the detach had removed. Detached families are now recognised as
  decided, and reattaching stays a deliberate act.

- **Fixed: `sync-native --confirm-detected` scopes new Claude consent to the
  calling project (2026-07-28).** Reconciliation remains installation-wide for
  sources the operator already consented, but one project command no longer
  auto-consents every other `~/.claude/projects/*/memory` source on the host.

- **Fixed: an unavailable memory store no longer fails an otherwise healthy
  recall (2026-07-27).** Hydration opened the generated-memory store before
  checking whether the fused pass had returned anything for it, so a locked,
  corrupt, or unprovisioned store aborted a federated recall whose corpus
  results were already computed. The memory channel now reports itself
  unavailable and the corpus results are delivered.

- **Fixed: paraphrase routing applies to federated recall (2026-07-27).**
  The adaptive router reads lane signals captured over the whole index, so its
  decision belongs to the query. The fused path discarded them, so the routing
  a corpus-only recall applied was silently lost as soon as a recall included
  generated memory.

- **Fixed: `daecore doctor` no longer reports a dead watcher as healthy
  (2026-07-27).** Enabled boot paths that gave up early — a missing `watchdog`
  dependency, no resolved watch directories, every watch failing to schedule —
  recorded nothing, so a previous daemon's successful start stayed the latest
  lifecycle event and answered for a watcher that had never started. Every
  enabled boot attempt now records an outcome stamped with its process id,
  requested watch count, and actual scheduled count. The check reports health
  only for the daemon currently serving and warns on partial source coverage,
  not only total watcher failure.

- **Fixed: imported memory no longer weakens over time (2026-07-27).**
  Exempting mirrored records from the decay sweep left every other reader
  computing a half-life on them: the fallback ranker scored on the decayed
  value and activation wrote it back. A mirror's liveness belongs to its
  source, so its stored strength is its current strength.

- **Fixed: merged multi-chunk results no longer lose their place in the ranked
  order (2026-07-27).** `recall_risks` rebuilds sibling chunks of one incident
  into a single result. That rebuild dropped the result's position in the shared
  cross-encoder order, so every merged incident sorted as if it had never been
  scored — behind every scored result of the other channel. A merged entry now
  inherits the best position of the chunks it stands for.

- **Fixed: an unavailable memory channel no longer reports as an empty one
  (2026-07-27).** When the index carries no projected memory rows at all, the
  fused pass has nothing to rank and says nothing about the store. That was
  being reported as a healthy retrieval that simply found nothing relevant,
  which made the fallback to the store's own scorer unreachable — on a fresh or
  isolated store, records stayed invisible with no degradation notice. Absence
  and emptiness are now distinct, and absence falls back and says so.

- **Fixed: the keyword query-shape gate no longer inverts under fused recall
  (2026-07-27).** The gate can elect to leave the fused order untouched for
  keyword-shaped queries. In the fused pass that decision was handled as though
  the whole channel fit inside the scoring window, so the cross-encoder scored
  exactly the candidates the gate had asked it to leave alone — the most
  expensive possible reading of "skip". The channel now passes through unscored,
  matching the single-channel path.

- **Fixed: discovery no longer indexes tool-generated copies of the tree
  (2026-07-27).** Discovery excludes knowledge-shaped test inputs by path
  because a content gate cannot decide them — a fixture byte-identical to a
  real document clears any embedding classifier. The same reasoning covers
  directories that hold whole COPIES of a repository, but they were missing
  from the skip set: mutation-testing sandboxes, editor local-history, notebook
  checkpoints, and coverage HTML each reproduce real documents verbatim, so one
  document could be indexed once per sandbox or saved revision and compete with
  its own original in recall. Vendored payloads for ecosystems beyond
  `node_modules` (Yarn Berry, pnpm, Bower, Carthage, Bundler,
  Terraform/Terragrunt) and unambiguous framework build caches are excluded
  for the same reason `vendor` and `dist` already were. These are discovery
  defaults only: a declared `[[sources]]` entry bypasses the walker, so an
  operator can still index any of them deliberately. Generic basenames such
  as `_build`, `Pods`, `coverage`, and `lcov-report` are not globally pruned:
  those names can hold real content, so discovery lets admission inspect them
  instead of silently dropping them by path alone.

- **Fixed: evidence-blob link failures keep the harness error contract
  (2026-07-28).** Cross-device and other hard-link failures are wrapped as
  `EvidenceBlobError`, matching the exception callers already handle, while
  same-name temporary-link collisions still retry.

- **Added: `daecore doctor` reports whether live reindex is actually running
  (2026-07-27).** `[live_reindex] enabled = true` is a request, not a fact —
  the watcher can fail to boot with no operator-visible signal while the daemon
  keeps serving reads, leaving corpus edits unindexed under a configuration
  that claims otherwise. The new `live-reindex-watcher` check reports the last
  watcher lifecycle event, warns when live reindex is enabled but the watcher
  has never reported starting or has since failed, and stays quiet when live
  reindex is honestly disabled.

- **Fixed: the daemon's automatic synchronization actually starts (2026-07-27).**
  The background boot thread that owns both the live-reindex file watcher and
  native-memory synchronization was started only when `DAECORE_EAGER_LOAD` was
  set, coupling synchronization to a model-preloading preference. With warmup
  disabled, neither subsystem ran, so corpus live-reindex and native-memory
  sync were both inert while reporting themselves enabled. Model warmup
  remains independently controlled by that flag; the watcher and native sync
  now boot unconditionally.
  Native-memory sync also no longer runs at the tail of the file-watcher boot,
  where a missing `watchdog` package, unresolved corpus watch specs, a disabled
  `[live_reindex]`, or a failed observer start silently took mirrored native
  memory down with it. The two are now independent. The startup race replay
  also scans every watched workspace config rather than the daemon's inert
  global source list, so edits made while a global daemon boots are not missed.

- **Changed: native-memory sync covers every consented source (2026-07-27).**
  Consent to a Claude or Codex native-memory directory is an installation-level
  opt-in, and imported memory is installation-global with `workspace_id` as
  provenance rather than scope. Both `daecore memory sync-native` and the daemon
  narrowed the sweep to the calling repository, so no single run ever reconciled
  the whole opted-in set and sources belonging to other projects went unsynced.
  One run now reconciles all of them, and each project's records keep their own
  workspace attribution resolved from the registry; a source whose root is not a
  registered workspace stays unattributed rather than borrowing another's
  identity.

- **Fixed: imported memory no longer fades out of recall (2026-07-27).**
  Attention fade (`→ dormant`) is a working-set economy for memory Daecore
  owns. It was being applied to every record, including imported ones, whose
  truth is owned by an external source and whose liveness therefore follows
  that source rather than elapsed time. Both producers — the decay sweep and
  budget compaction — now act only on owned records. Separately, a re-sync that
  found an unchanged source file skipped the record on content-hash equality
  alone, so an already-dormant record could never recover: nothing else clears
  dormancy, and an unchanged file never takes the rebuild path that re-stamps
  attention. Seeing a chunk again is positive evidence its source is present,
  so a re-sync now re-establishes such a record. Installs that imported native
  memory before this release can restore affected records with `daecore memory
  sync-native`; unchanged, non-dormant records are still skipped.

- **Fixed: the reranker's documented default matched the code (2026-07-27).**
  The README described cross-encoder rerank as opt-in. It has shipped default-on
  (`DAECORE_RERANK_MODE=replace`) since the reranker default changed; runtime
  recall matches the evaluation pipeline the reported recall@10 came from.
  Disable it with `DAECORE_RERANK_MODE=off`. Documentation only — no behavior
  change.

- **Changed: a recall ranks corpus and generated memory in one pass, against
  one budget (2026-07-27; window corrected 2026-07-30).** The facet recalls (`recall_decisions`,
  `recall_constraints`, `recall_mechanism`, `recall_procedure`,
  `recall_risks`) previously ran the full retrieval stack twice — once for
  corpus and once for generated memory — and returned up to `max_results` from
  each, scored on two independent scales that were never comparable. Both
  channels are now scored together by a single cross-encoder pass, so
  `max_results` is one budget across them and results are selected on shared
  relevance rather than a fixed quota per channel. Facet recalls and `brief`
  now form one candidate union across corpus and generated memory, and the
  reranker scores at most the first 50 rows of that combined relevance order.
  Channel identity reserves neither scoring nor delivery slots; either channel
  may receive zero when the other is more relevant. Workspace scoping,
  coordinate ranking, lifecycle gating, candidate visibility, and explicit
  memory degradation reporting are unchanged.

- **Added: explicit cold global refresh (2026-07-25).** `daecore refresh
  --all --cold` starts a fresh generation for every registered workspace,
  retires any resumable candidate, and recomputes classifier facets, corpus
  vectors, and generated-memory vectors without inference-cache reuse. The
  serving generation remains available for structural safety checks and live
  reads until the verified replacement is atomically published. Ordinary
  `refresh` and `refresh --all` retain warm reuse.

- **Changed: reactive recall includes candidate memories by default
  (2026-07-24).** `recall_memory`, facet recalls, timeline, history, and
  composed briefs now expose relevance-ranked candidate memories with their
  attention label. Pass `include_candidates=false` for an established-only
  result. Candidate attention and overload no longer act as hidden filters or
  ranking coefficients. Scanner, dormant, retired, and temporal gates remain
  unchanged, and the separate Salience establishment floor still prevents
  ordinary candidates from proactive output.

- **Changed: the permanent coordinate schema is now the only supported
  runtime shape (2026-07-24).** The index now uses schema 14 and generated
  memory uses schema 5, with stable source/revision/atom identities,
  structurally derived origin and standing, explicit attention and hold
  state, corpus sealing, and classifier facet confidence. The live
  installation was rebuilt and activated through the encrypted generation
  publisher; subsequent reads and writes use the new schema directly.

- **Changed: canonical memory and retrieval storage is encrypted-only
  (2026-07-24).** Fresh installs, refreshes, backup/restore, portable import,
  and projection recovery all use the encrypted store/index path. Plaintext
  store selection, automatic fallback, migration commands, and the one-time
  cutover/target-shadow implementation have been removed after the sole
  installation completed and verified the forward transition.

- **Fixed: the memory recall channel carries the retrieval stack's own order (2026-07-21).**
  Generated-memory results were re-sorted by a legacy authority+lifecycle
  composite after retrieval, discarding the hybrid stack's fused/reranked
  order, and the hybrid call silently inherited corpus authority/recency
  ranking coefficients. The channel now preserves the primary retrieval order
  end to end, disables policy coefficients on the memory path, and exposes the
  carried score with an explicit identity (`score_kind`) plus pipeline and
  degradation labels — a lexical fallback can no longer present as the hybrid
  score. Cross-channel precedence (canonical corpus before generated memory)
  is now structural rather than a numeric score ceiling. Delivery-time
  activation covers exactly the delivered set, and result-window truncation
  can no longer starve an acknowledged write awaiting index projection —
  pending rows keep a delivered slot, newest first when they alone overflow
  the window.

- **Removed: the experimental spreading-activation expansion (2026-07-21).**
  The opt-in 1-hop co-activation graph expansion
  (`DAECORE_SPREADING_ACTIVATION`) could return more results than the
  caller's cap and activate neighbors the composed context never delivered,
  and it was dormant in practice: off by default, with co-activation edges
  written only by explicit CLI activation paths. The module, environment
  flag, and `spread_neighbor` score kind are removed; graph traversal over
  generated memory is future typed-relation work, not co-activation cliques.

- **Fixed: salience inference no longer activates memories it never delivers (2026-07-21).**
  Proactive salience retrieval recorded a recall event for every candidate it
  merely considered — before the attention gate decided anything — inflating
  recall counts and candidate promotion evidence. Inference is now
  activation-free, and the salience backend runs the same shared
  rank-preserving hybrid retrieval as reactive recall, labeling any forced
  lexical fallback instead of silently changing score meaning.

- **Changed: generated-memory proactive salience is monitor-only pending score calibration (2026-07-21).**
  The fixed relevance threshold was never calibrated for the scores the
  memory channel now carries, so generated-memory candidates are computed and
  recorded in the salience audit log with their score identity but are not
  rendered, budgeted, or activated. Reactive memory recall and corpus
  salience are unchanged. No configuration re-enables proactive memory
  delivery before calibration.

- **Added: query-log memory rows carry rank and disposition (2026-07-21).**
  Memory-channel rows in `queries.jsonl` now record the memory id, final
  rank, retrieval pipeline, score kind, degradation reason, and shown state,
  plus one computed-only row per lifecycle-dropped candidate — a log read can
  reconstruct why a memory did or did not surface without re-running
  retrieval. The training export additionally stamps every row with
  `ranking_truth: false` / `query_origin: self_content` (schema v2) so those
  rows can never be mistaken for retrieval ground truth.

- **Fixed: daemon adoption survives an unresolvable target install (2026-07-21).**
  When a separate target install existed but its identity could not be read
  (an interrupted update, unreadable metadata), the launcher compared the
  daemon against its own environment's fingerprint and killed a healthy
  daemon on every relay connection. An unresolvable target now reads as
  unknown, adoption proceeds, and health checks still enforce wire
  compatibility.

- **Fixed: failed workspace admission releases its discovery snapshot (2026-07-21).**
  In the shared-index build, a workspace whose identity check, admission
  snapshot, or source-plan freeze raised was never registered for cleanup, so
  its discovery content snapshot leaked transient on-disk copies on every
  retried build. The workspace is now registered for release before those
  checks run.

- **Fixed: the context-nudge opt-out guarantees hook silence (2026-07-21).**
  The Stop hook emitted a recorder-unavailable notice before consulting
  `DAECORE_CONTEXT_NUDGE=0`, so suppressed sessions could still see stderr
  output. The opt-out is now consulted first; recording itself still runs.
  The SessionStart banner honors `DAECORE_FIRST_BANNER=0` again alongside
  `DAECORE_BANNER=0`, so configurations from before the rename keep their
  suppression.

- **Changed: installation machinery stays out of command discovery (2026-07-20).**
  Maintenance status/recovery remains callable when Doctor or a structured
  refusal supplies the exact action, but it no longer appears in normal or
  developer help. Host-only adoption bridges remain hidden under the same
  internal visibility class.

- **Changed: agent guidance now follows one evidence-first policy (2026-07-20).**
  Server instructions and managed Claude, Codex, Cursor, Copilot, and AGENTS
  surfaces now render the same versioned rules for history orientation,
  natural-language evidence questions, intent routing, bounded query repair,
  and memory lifecycle choices. Subagents retain targeted recall and return
  durable findings to the parent; the parent remains writer of record. Claude
  Code cannot enforce per-child MCP grants, so that boundary is described as
  advisory rather than server-enforced.

- **Fixed: local adoption evidence counts logical sessions instead of Stop callbacks (2026-07-20).**
  Claude's Stop hook now sends bounded content-free counters over stdin to a
  hidden Daecore recorder. The recorder derives a keyed session fingerprint,
  validates and upserts one row per host session under an OS lock, atomically
  retains the newest 200 sessions, and converts the legacy append-only ledger
  while preserving one encrypted recovery copy. Raw session identifiers,
  prompts, queries, retrieved content, memory content, transcript bodies, and
  source paths do not enter the ledger. Doctor and the SessionStart banner use
  the same schema owner and report context/preflight coverage, not write volume.

- **Fixed: refresh handles junction aliases and search recognizes generation pointers (2026-07-20).**
  Discovery now identifies files and directories by their resolved physical
  path, so two junction aliases to the same source tree cannot collide in the
  frozen admission snapshot. An incomplete snapshot is refused before model
  inference instead of after a long build. The search command also tests the
  generation-aware index identity rather than requiring the retired logical
  base file to exist beside its pointer.

- **Fixed: source-invoked daemon replacement preserves managed-runtime isolation (2026-07-20).**
  When a command runs from a source checkout but `runtime/current` names a
  managed installation, the launcher now removes the importing checkout from
  the child `PYTHONPATH` and validates the fingerprint of the runtime it will
  actually spawn. A successful managed daemon is no longer misreported as an
  unhealthy source daemon after refresh or restart.

- **Added: index builds fit themselves to available memory before any model loads (2026-07-19).**
  A build that needs both the embedder and the classifier now probes free
  VRAM and host RAM first and picks one of four execution shapes: both models resident
  together, one model at a time, classifier on CPU, or — when no live shape fits — an
  exclusive offline rebuild. The posture is internal and automatic; there is no new
  refresh flag. A whole-index `daecore refresh --all` that cannot
  fit a live build enters offline maintenance automatically, stopping the daemon for the
  window and restarting it on reopen; a scoped per-workspace refresh never escalates.
  The daemon never fences itself: an automatic background rebuild that would need the
  offline path is deferred with a durable skip record that `daecore doctor` and
  `daecore status` surface until an operator `daecore refresh --all` performs it.
  `daecore absorb` on such a host keeps the workspace registration it completed and
  defers only the index build. `DAECORE_RESIDENCY` forces a mode, and
  `DAECORE_RESIDENCY_PROBE`, `DAECORE_VRAM_RESERVE_MB`, and `DAECORE_RAM_RESERVE_MB`
  tune the probe and the fit-check reserves.

- **Fixed: index publication proves the published corpus matches the sources on disk (2026-07-19).**
  A build parses from a snapshot frozen at admission, so files can change while it runs.
  Publication now re-hashes a complete source inventory and converges the candidate onto
  the current bytes before the pointer flip, then converges the served generation once
  more after the flip — all under the same generation lease — and the refresh reports
  success only after that post-flip convergence. A crash between the flip and completion
  is detected from publication state recorded inside the served generation itself; the
  next `daecore refresh --all` finishes the publication in place instead of rebuilding,
  and the fresher generation keeps serving throughout. A missing or unreadable workspace
  root or declared source anchor now fails the inventory capture closed instead of being
  read as a mass deletion.

- **Fixed: the generation-pointer commit is durable and never deletes a possibly-served index (2026-07-19).**
  The pointer that selects the served index generation is now flushed mandatorily on
  every commit; on Windows the replacement uses write-through, retries transient sharing
  violations within a bound, and re-reads the installed pointer to confirm the exact
  bytes landed. A failure at or after the replacement is ambiguous by nature — the
  pointer may already name the new generation — so cleanup no longer discards the built
  generation in that window: a verification failure after the flip can no longer destroy
  the index readers are being pointed at.

- **Added: doctor, `/health`, and `daecore status` report residency and generation state (2026-07-19).**
  Six new doctor checks: `residency-skip` (a daemon-deferred rebuild is pending),
  `residency-decision` (the mode the served index was built under, warning on recorded
  mid-build memory pressure), `generation-pointer`, `generation-artifacts`,
  `generation-integrity`, and `generation-publication` (an incomplete publication on the
  served generation fails loudly with the completing command). The daemon `/health`
  payload adds per-model residency booleans plus the served `generation` and
  `last_flip`. `daecore status` gains a generation row and a model-residency line, and
  `status --json` gains top-level `residency` and `generation` objects — additive fields
  with the envelope `schema_version` unchanged, so consumers feature-detect by key
  presence. A test-only crash-injection boundary (`DAECORE_CRASHPOINT`) backs recovery
  drills and is inert unless a drill arms it.

- **Fixed: interrupted home relocation can restart without blind overwrite (2026-07-18).**
  `daecore store relocate` now prepares a sealed inert staging directory beside the target,
  verifies the complete payload, and atomically promotes it before activation. Same-filesystem
  moves rename the source into staging instead of allocating a third full payload copy;
  cross-filesystem moves retain the verified copy path. A rerun refuses a missing source and
  discards only an exact Daecore-owned residual or an empty pre-marker staging shell. Recovery
  compares every target-side payload with the journal-bound backup: exact subsets can be
  removed, while extra, divergent, corrupt, or unreadable state is moved intact to a
  journal-bound preserved path before the source is restored. Persistent profile changes occur
  only after the relocated identity passes reopen verification.

- **Added: dangerous operations now share an installation-wide control plane (2026-07-18).**
  Mutating CLI commands declare their authority and availability posture in one validated
  registry. Operations that replace or remove canonical state enter offline maintenance,
  drain admitted work, stop background mutation, and publish a durable barrier before the
  destructive window. Store restore, portable import, content-id rekey, index-encryption
  migration, store relocation, classifier restamping, forget-snapshot recovery, and full
  uninstall now use operation-specific rollback or continuation evidence. A crash leaves the
  installation refused rather than silently reopening uncertain state; `daecore maintenance
  status` reports the barrier and `daecore maintenance recover` previews the evidence-bound
  disposition before `--apply`. Operation start, completion, failure, refusal, and maintenance
  recovery outcomes are recorded as content-free lifecycle events.

- **Fixed: runtime-conformance evidence is stable and independently grounded (2026-07-16).**
  Expected-red hashing now normalizes absolute Windows and POSIX paths that contain spaces,
  so private scratch-directory names cannot make an approved finding change identity between
  runs. Index-identity conformance now compares the four public reporting surfaces with a
  fifth identity read directly from the cloned pointer and database; unanimous adapter output
  can no longer certify the wrong generation or metadata. Full schema-version tokens remain
  load-bearing, including minor versions such as `13.1`.

- **Changed: destructive confirmations remain explicit operator acknowledgements (2026-07-16).**
  Forget, decrypted export, and portable import once again require first-person confirmation
  sentences. Neutral project narration does not apply to text an operator types to acknowledge
  personal authority and irreversible consequences.

- **Fixed: disabling daecore is durable across every spawn surface (2026-07-16).**
  `daecore disable` now also stops a running daemon, and every spawn surface — the MCP
  launcher, the relay, and the session-start hook — honors the disable sentinel instead of
  respawning past it. Re-running `disable` or `enable` when the sentinels already match no
  longer skips the daemon: a no-op invocation reconciles daemon state (stopping a stray
  daemon after a failed disable, starting one after enable), so retrying the command repairs
  drift instead of reporting success while the daemon runs on.

- **Fixed: the first registered workspace becomes the active workspace (2026-07-16).**
  `daecore absorb` into an empty registry now writes the active-workspace pointer, so
  corpus recall resolves immediately after first setup instead of failing closed until a
  manual `daecore use`. Registering into a non-empty registry never touches the pointer —
  an explicit operator choice is never overwritten, and a pointer-write failure warns
  without failing the registration.

- **Fixed: setup no longer mistakes stale ownership metadata for operator edits (2026-07-16).**
  When managed settings entries still match what the current template declares but the
  recorded ownership hash drifted, the settings merger now quietly refreshes the metadata
  instead of reporting the entries as operator-customized and prompting for a resolution
  that had nothing to resolve. Only genuinely edited entries prompt.

- **Fixed: long index builds survive concurrent edits, key hiccups, and plaintext-store writes project live (2026-07-16).**
  A build now publishes when files changed on disk while it ran: the built generation contains
  only admitted-snapshot content, so pure census drift is reported as a note and the changed
  files belong to the next sync — previously one edit in any registered workspace during the
  build window discarded every workspace's work. Snapshot integrity failures still discard.
  Index verification no longer wraps a keystore/key-resolution failure as corruption, so the
  daemon keeps (rather than deletes) a freshly built generation when the OS keychain is
  transiently unavailable. Plaintext (JSONL) stores gained live write→index projection through
  the same drainer as encrypted stores via an in-memory, notify-driven queue — `remember` no
  longer needs a manual refresh to become recallable. The projection drainer stops retrying an
  obligation at the attempts cap instead of every 0.3s forever; doctor and the `health` tool
  still see capped rows and now derive backlog staleness from one shared summarizer. CLI
  commands interrupted by a held generation lease or an unusable generation pointer render
  actionable guidance instead of a crash frame; the maintenance report and web console degrade
  with a structured status when the index key cannot be resolved. Duplicate-content edge
  rewrites on activation, ignored facet-search parameters, and an unretried Windows marker
  replace were also fixed.

- **Fixed: backup and destructive maintenance now have coherent ownership (2026-07-15).**
  Encrypted backup uses SQLCipher's online snapshot API from a pinned read transaction,
  requires destination checkpoint completion, and compares full user-table digests before
  atomic publication; it no longer assembles independently raced database/WAL copies. Full
  restore, portable import, and index-encryption cutover hold both the external maintenance
  lease and installation daemon lock. Portable import replaces all five memory table families
  in one SQLCipher transaction, validates exact manifest/member agreement, and treats an empty
  archive as an empty replacement rather than a no-op. Restore and import recover their exact
  destination snapshot after ordinary failure or Ctrl-C; if automatic rollback itself fails,
  they preserve the sole recovery snapshot and report its path. Duplicate reinforcement commits
  its record, lifecycle event, edge changes, and projection obligation atomically. Pending projection records are
  query-ranked centrally for every composed memory recall surface, without an oldest-first cap.

- **Changed: workspace scope is corpus-only and content at rest is closed (2026-07-15).**
  Free-text memory `scope`, `[scope]`, and per-call memory workspace selectors are removed.
  Corpus recall now defaults to the request workspace and fails closed when none resolves;
  generated and imported memory remains installation-global, with `workspace_id` retained only
  as provenance. Global corpus reclassification resolves each registered workspace's own
  ingestion/classifier policy instead of applying the invoking workspace's overrides to every
  row. Fresh indexes are SQLCipher-encrypted; existing plaintext indexes cross over
  only through the one-time `store encrypt-index` migration. `remember` now commits the
  canonical record and a payload-free projection outbox obligation in one FULL-durable
  transaction, replacing the plaintext application WAL. Forget recovery snapshots and served
  index backups preserve encryption. Missing or wrong keys start a locked diagnostic plane that
  refuses content-bearing tools and resources.

- **Fixed: content-scanner-flagged memories are withheld from all recall (2026-07-14).**
  A generated memory whose body the content-safety scanner matched (`metadata.scanner_flagged`)
  is now excluded from every agent-facing recall surface — the memory context composer that backs
  recall_memory / brief / facet recalls, the pending-projection overlay, the timeline and history
  browses, historical (as-of) reads, and coactivation spreading — and is skipped during index
  projection so it never enters the served index. Flagged content previously flowed back into
  agent context. Operators see flagged counts via `daecore doctor`, list the records with
  `daecore memory map --flagged`, and clear a false-positive flag with
  `daecore memory clear-flag <id>` (the record returns to direct-read recall immediately and to
  index-backed recall after the next `daecore refresh --all`).

- **Fixed: portable-archive imports are scanned for unsafe content and fail closed (2026-07-14).**
  Both the plaintext and encrypted portable-import paths now run the content-safety scanner over
  every imported record and stamp `scanner_flagged` (preserving any existing flag) before the
  store write, so archived content cannot bypass the recall exclusion above. When the scanner
  itself is unavailable the import refuses outright — cross-machine content is never admitted
  unscanned by default; the explicit `--allow-unscanned` override admits it stamped
  `scanner_unavailable` (doctor-visible). Every project in an encrypted archive is scanned before
  any is written. Flagged and unscanned counts are reported; record bodies are never echoed.

- **Fixed: portable-archive import replaces the store as one crash-safe unit (2026-07-14).**
  The plaintext import now commits records, events, and edges through the backend's journaled
  multi-table replacement (one transaction on an encrypted store) instead of three independent
  writes, so a crash mid-import can no longer leave new records beside stale events and edges —
  a leftover journal is surfaced by `daecore doctor` and replayed by the next import or rekey.
  The import also refuses to run while a live daemon holds the lifecycle lock because a
  whole-store replacement cannot be coordinated with concurrent canonical writes.

- **Fixed: same-host backup preserves encrypted index generations (2026-07-14).**
  `daecore store backup` snapshots the currently served generation with an
  encryption-preserving SQLite/SQLCipher copy. Restore installs it as a verified generation and
  rolls back pointer, activation markers, index, and memory state on failure. Backup schema 2
  intentionally refuses pre-cutover schema-1 backups rather than retaining the retired
  application-WAL format.

- **Fixed: refresh no longer auto-merges colliding memory records (2026-07-14).**
  The content-id reconciliation that runs inside `daecore refresh` re-keys stranded singleton
  records only. Multi-record content collisions — where a merge can bury a live record under a
  dead sibling's state or fold one origin's metadata into another's view — are reported and
  deferred to the explicit `daecore store rekey` preview and `--apply`, so the judgment happens
  before mutation instead of as a post-facto warning.

- **Fixed: the plaintext-at-rest doctor check verifies before reporting OK (2026-07-14).**
  An unreadable serving index or a failed probe previously counted as "no exposure" and could
  yield a clean OK on an encrypted installation; the check now reports WARN naming exactly what
  it could not verify, and OK requires every probe to affirmatively pass. The residue inventory
  also checks both historical application-WAL locations so the one-time migration cannot leave a
  plaintext body behind.

- **Fixed: import re-sync keeps annotations bound to the text they judged (2026-07-14).**
  When a source edit rebuilds an imported memory with new content, operator annotations
  (`confirmed`, `rejected`, ...) no longer re-attach live to the rewritten body; they move to a
  stale archive on the record (auditable, excluded from recall surfaces) while the authorship
  chain — bound to the record, not the body — still carries forward. A rebuild that keeps the
  body unchanged preserves annotations live, as before.

- **Fixed: the encryption and event-schema reconcilers observe live evidence (2026-07-14).**
  The daemon now wires the encrypted-store check battery into the encryption reconciler and the
  event-log verifier into the event-schema reconciler at startup (probes are rate-limited), so
  both report real states instead of permanently self-reporting as not observing. Doctor treats
  a not-observing report from either as a loud finding again — with the wiring in place it can
  only mean the evidence feed regressed.

- **Changed: `runtime hosts` renames its host-config flag to `--host-config` (2026-07-14).**
  The leaf flag previously owned the `--config` spelling, which shadowed the global `--config`
  (daecore.toml path) in the postfix position — `daecore runtime hosts --config <path> --apply`
  could rewrite host files while loading the default configuration. The global `--config` now
  works in any position on `runtime hosts`, and host-config targets are passed with
  `--host-config <path>` (repeatable).

- **Added: `daecore memory map` reports generated-memory inventory (2026-07-14).**
  A new read-only verb summarizes the memory store — counts by type, tier, lifecycle, class, and
  origin workspace, plus flagged/unscanned counts, temporal span, and store size — with
  `--type/--tier/--lifecycle/--workspace/--flagged/--limit/--all` drill-downs and `--json`. It
  complements `memory budget` (size/cap) and `memory graph` (coactivation) rather than duplicating
  them.

- **Changed: automatic updates treat a 0.x minor bump as breaking (2026-07-14).**
  The version-compatibility pin now compares both major and minor while either
  version is on the 0.x line, so an automatic 0.1 → 0.2 update is refused the
  same way a cross-major update is; the explicit
  `daecore update --source daecore==X` lane stays open for a reviewed override.
  Update and doctor messages now describe the refusal as crossing a
  breaking-version boundary rather than a major one.

- **Changed: imported memories can now be annotated (2026-07-14).**
  `annotate_memory` previously refused every source-anchored record; it now refuses
  only the corpus-anchored classes (`canonical` / `expertise_canonical`), whose
  bodies re-sync from a source document. Imported memories are annotatable, and an
  operator annotation is preserved across a native re-sync of the record.

- **Removed: the `forget --by` date-field selector (2026-07-14).**
  `daecore store forget --before` now always compares a record's creation time;
  the `valid_at` / `observed_at` selectors are gone. Supersession and adaptive
  decay already retire expired knowledge, and comparing a validity-start time
  could bulk-delete still-true facts in a destructive operation.

- **Fixed: global `--config` and `--traceback` flags work in any position (2026-07-14).**
  `--config <daecore.toml>` is now accepted after the subcommand
  (`daecore doctor --config X`), not only before it. The crash-diagnostics flag
  gains the self-documenting name `--traceback` (with `--debug` kept as an
  alias) and clearer help: it prints the full traceback on an unexpected error
  and does not enable verbose logging.

- **Fixed: doctor's salience-relay check is stable and `--fix` can wire it (2026-07-14).**
  The `salience-relay` check now reads the doctor-resolved project root instead
  of the process working directory, so its verdict no longer flips between runs
  from different directories. `daecore doctor --fix --yes` now re-renders the
  owned host setup to wire the UserPromptSubmit relay and to clear stale owned
  template drift (`salience-relay` and `setup-template-drift` moved from
  advisory-only to a prompted, applicable remediation); CUSTOMIZED host files
  stay operator-owned and are left untouched.

- **Changed: doctor's update-available finding explains the version-vs-code axis (2026-07-14).**
  The `update-available` message now states that it compares published version
  numbers only and that `daecore update` may report you are already current when
  your installed code already matches the release — so the two surfaces no
  longer read as contradictory on a source-promoted runtime.

- **Added: doctor flags plaintext generated-memory bodies at rest (2026-07-14).**
  When the canonical store is encrypted but the serving index or application
  WAL/dead-letter still hold generated-memory bodies in plaintext, `daecore
  doctor` now raises a loud release-blocking finding that names the exact
  residual artifacts (paths only — record content is never read). The
  encrypted-index migration remains pending; until it lands the build must not
  be described as fully encrypted at rest.

- **Changed: reconcilers report NOT_OBSERVING instead of a dishonest IN_SYNC (2026-07-14).**
  A registered reconciler with no observation supplier or current evidence — the
  encryption and event-schema reconcilers without a wired supplier, and the two
  not-yet-implemented stubs — now reports a new `NOT_OBSERVING` state rather than
  `IN_SYNC`. `daecore doctor` no longer reads such a reconciler as green: an
  applicable monitor that is not observing surfaces as a loud release-blocking
  finding, while an unavailable native capability is skipped.

- **Fixed: `daecore refresh` heals stranded memory ids so repeats reinforce (2026-07-14).**
  A memory written before identity became content-only kept a legacy
  scope-qualified id, so re-remembering the same content inserted a duplicate
  instead of reinforcing the original. An operator `daecore refresh` now folds
  any such records onto their content-only id as a debt-gated step before it
  rebuilds the index (a clean store is untouched; a recovery backup is taken
  first), so the normal refresh cadence self-heals the store. `daecore store
  rekey --apply` remains the explicit manual path, and `daecore doctor` still
  flags a store that has not been reconciled.

- **Changed: the recommended pipx bootstrap is repeatable and update-aware
  (2026-07-13).** Public install examples now use
  `pipx upgrade --install daecore`, followed by `daecore update` and
  `daecore install --host detected --yes`. The pipx command installs or updates the seed;
  the managed updater performs the one-time side-by-side migration or converges
  seed drift. A bare published update now exits without acquiring mutation
  locks, stopping the daemon, or reinstalling when the active managed runtime
  already matches the current published version. Re-running the workspace
  install independently verifies the frozen plan, skips an index refresh only
  when the serving generation, exact source set, and build-persisted discovery
  candidate paths and content hashes are current, and preserves
  byte-identical native-import and filesystem acknowledgement receipts. An
  index build now streams every discovery candidate once into a short-lived,
  disk-backed snapshot. Admission, parsing (including declared files rejected
  by the discovery lane), and frontmatter facet planning consume those exact
  bytes. Each source also carries its exact resolved path membership, so a file
  cannot enter through a live glob after approval and disappear before the
  final check. The copy remains private through final pre-publication
  revalidation, then is released immediately after commit or refusal; daemon
  and watcher resolves never retain it. The build discards its candidate generation if
  the content-addressed inventory changes before publication, and `absorb`
  carries the same frozen plan through approval instead of rebuilding from a
  receipt-free config. Consumed build configs fail closed on reuse. An
  in-place wheel or pipx seed refresh is also safe: install replaces an
  ownership-proven stale serving daemon before readiness checks, while a
  byte-identical rerun leaves the daemon and durable install state untouched.
  Runtime updates now distinguish an adopted existing side-by-side build from
  a fresh install, include the restart step in reported elapsed time, and show
  deferred rollback restarts instead of implying that the daemon relaunched.
  Runtime history also renders an unchanged target/current version only once.

- **Changed: destructive approval and `--yes` now share one resolved-plan
  contract (2026-07-13).** `--yes` is only the unattended affirmative answer
  to a binary prompt; it no longer changes template-refresh merge behavior or
  selects among native-memory sources or setup hosts. Install uses
  `--confirm-detected` for the explicit all-source selection, setup requires an
  explicit host/plan in unattended runs, template refresh treats `--yes` like
  interactive **all**, and doctor keeps AUTO, PROMPT, and manual remediation
  tiers distinct. Major mutating verbs now render a connected lifecycle rail
  across resolution, preflight, approval, apply, and verification while pipes
  remain append-only and machine-readable output remains chrome-free. Routine
  stages and success notices reuse one live row instead of accumulating in
  scrollback; indeterminate work keeps a loader in that row and measurable work
  temporarily replaces it with a progress bar. Warnings, failures, skips,
  approval receipts, and final outcomes remain durable. Composed child commands
  use the same transient-row contract without opening a second lifecycle rail.
  Rich live renderers no longer replace process-wide stdout or stderr, so a
  nested Windows progress bar keeps the original UTF-8 console stream and its
  carriage-return frames remain one live row instead of becoming scrollback.
  Setup
  host selection and install's native-memory picker now share a background-free
  checklist with symbol-based selection, aligned semantic columns, compact
  group dividers, and explicit keyboard hints, avoiding low-contrast reverse
  video across terminal themes. Install and update receipts now use the
  tracked `D A E C ◉ R E` name in accent cyan, with no separate logo;
  non-UTF-8 terminals replace `◉` with `O`. Lifecycle verdicts use natural outcome language
  (`Success!`, `Ready`, `Memory ready`, `Needs attention`, `Cancelled`, and
  `Failed`) while preserving the existing readiness states and exit codes.
  Granted approvals, host-activation receipts, undo commands, and required
  recovery guidance are explicitly durable even when routine events share the
  live row. Persisted approval receipts now describe the accepted evidence
  (`typed confirmation matched`, interactive approval, or recorded unattended
  flags) instead of repeating the prospective prompt requirement. Long-lived daemon and console processes report startup as streaming
  state and no longer claim a synthetic timed completion while still serving.

- **Changed: command output now distinguishes plans, drift, and completed
  mutations (2026-07-13).** Pending setup, update, reconcile, and host-alignment
  work renders as a warning instead of a completed action. Dry-run receipts use
  prospective wording such as `would_write`, `would remove`, and `would fix`,
  and close by stating that no changes were applied. Setup check refusals now
  use the normal designed error frame even when the source/editable-runtime
  safety gate rejects the plan. Archon and verification Markdown reports use
  consistent semantic headings and status fields, zero-result memory reads end
  with timed verdicts, and source-tree `report info` resolves the packaged
  version fallback instead of displaying `unknown`.

- **Changed: purge requires intent-specific confirmation and excludes daemon
  respawn during uninstall (2026-07-13).** Interactive
  `daecore uninstall --purge` requires the exact typed token `PURGE`;
  unattended purge requires both `--yes` and `--confirm-purge PURGE`. Dry-run
  remains write-free without destructive confirmation. Full uninstall holds a
  recoverable process-external maintenance lease from before daemon shutdown
  through host unwiring, keychain/home work, and final verification; launcher,
  relay, hook, and client spawn paths return a structured maintenance refusal
  during that window. A non-secret external transaction journal rolls
  interrupted pre-commit staging back and resumes committed removal
  idempotently; a completed full removal remains tombstoned until install
  rebuilds the home and proves live readiness. Install may restore its exact
  approved host-wiring subplan behind that tombstone, but no standalone setup
  or spawn path may bypass it. Launcher spawn coordination lives in a
  dedicated sibling user-control namespace outside `DAECORE_HOME`, avoiding
  a collision with the documented Windows `%LOCALAPPDATA%\daecore` home.
  The approved system/store directory identities and destructive ownership
  proofs are revalidated under both leases before the journal is committed or
  any daemon/host mutation begins. Peer daemon startup ownership now remains a
  bounded launcher wait state; destructive maintenance remains terminal.
  Both automatic and explicitly in-process MCP modes therefore refuse a
  completed purge without recreating the home.
  A closed interactive input stream now becomes the same
  no-mutation approval refusal as non-interactive input instead of escaping to
  the crash logger.

- **Changed: one-shot install reports evidence-backed readiness
  (2026-07-13).** The install plan freezes source selection, host/scope
  ceilings, workspace intake, automatic drift targets, and postconditions
  before approval. Completion now starts a guarded daemon and proves a real
  MCP initialize, tools list, and health call before reporting `ready` or
  `memory-ready`; explicit operator-selected skips report `partial`, while a
  required-stage or readiness failure reports `failed`. Recovered-memory
  manifests remain in place until the live proof succeeds, and cleanup failure
  downgrades the final state instead of overstating readiness. An already-ready
  repeat install revalidates readiness without rebuilding a current workspace
  index or rewriting unchanged consent and safety receipts; any source or
  registry drift detected after approval fails closed instead of widening the
  approved plan. Existing encrypted stores are recognized and preserved during
  repeat install, and successful MCP transport probes no longer leak dependency
  request logs into normal command output. Doctor template-drift checks now
  assess only hosts with Daecore ownership evidence, matching `setup --check`.

- **Fixed: uninstall recovery, install refresh, and workspace registration now
  preserve their approved state across crashes and concurrency (2026-07-13).**
  Purge journals retain every resolved physical store target, including the
  target behind a removed symlink or junction, and cannot report `purged` until
  each frozen target is absent. Recovery remains armed while residue survives
  and converges after that exact target is removed. Daemon shutdown is
  checkpointed only after the singleton is stopped or its absence is proven;
  an unverifiable live owner aborts before host, keychain, home, or store
  mutation. Install resolves exact source membership and immutable private
  copies before approval, validates config and source preimages again before
  index construction, consumes only those copies, and revalidates immediately
  before generation publication. Workspace registry compare-and-swap now holds
  a user-wide cross-process writer lock across read, comparison, merge, fsync,
  and atomic replacement; unique same-directory temporary files prevent
  publication collisions.

- **Fixed: doctor no longer promotes recovered MCP lifecycle history into a
  permanent warning (2026-07-13).** `mcp_connection_closed` remains available
  in raw telemetry and `status --live` but is not an actionable
  `event-log-errors` finding. Self-recovering
  `mcp_tool_timeout_hard_exit` events use the existing recent-transient window,
  while current failures and unresolved latching faults remain visible.

- **Fixed: drift and machine-output recovery paths fail conservatively without
  disabling service (2026-07-13).** Corrupt or non-UTF-8 drift/retry state is
  treated as absent state, legacy timezone-naive retry deadlines are accepted
  as UTC, and an early convergence configuration failure releases its mutex.
  Searchers clear stale in-memory drift when an index disappears and continue
  serving available results while returning exit `3` with a `daecore
  reconcile` hint. Dotted schema versions are compared component-by-component
  instead of as floats. Repeated JSON-report exception handling now uses one
  envelope guard, unstable JSON help shares one grammatical notice, and the
  unused doctor `--fix` JSON path was removed because `--fix --json` remains a
  usage error.

- **Changed: `daecore update` force-converges Daecore-owned host-config blocks
  (2026-07-10).** The update flow now refreshes every Daecore-owned block to the
  shipped template even when it has drifted or been edited, instead of skipping it
  and asking the operator to run `setup --refresh-templates`. Owned blocks are
  Daecore's operational surface; the merge is block-scoped, so surrounding user
  content — and any file carrying no Daecore marker — is never touched. Manual
  `daecore setup` / `setup --refresh-templates` surfaces customized owned
  replacements for approval: a decline preserves the current block, while
  interactive **all** and `--yes` apply the same displayed replacements. This
  ends the recurring "host configs stale" signal that a plain update could not
  clear.

- **Changed: platform keychain entries are namespaced per Daecore home
  (2026-07-10).** Each install's master, recovery, and audit-vault keys are
  stored under an account tagged with that home's immutable UUID identity, so
  relocating a home does not change its key address and two Daecore homes on
  one machine never share a namespaced account. An existing store keyed under
  the older un-namespaced account is read without promotion, validated against
  the encrypted store, and only then copied into the namespaced account. A
  purge deletes only this home's namespaced accounts and retains any legacy
  shared account with an explicit receipt notice.

- **Changed: `daecore doctor` no longer polls for updates unless auto-update is
  enabled (2026-07-10).** The `update-available` check is gated on the same
  opt-in the daemon's background updater uses; with update polling off (the
  default), the check skips without making any network call, so a plain
  `daecore doctor` stays fully local.

- **Changed: the CLI command surface is regrouped under noun groups
  (2026-07-09).** A small operator core stays top-level; the long tail nests
  under `store`, `report`, `runtime`, `memory`, `verify`, and `archon`. This
  is a breaking rename with no aliases — old spellings no longer parse, and
  no compatibility shims are provided. Full mapping:

  | Before | Now |
  |---|---|
  | `daecore backup` / `restore` / `export` / `import` / `forget` / `recover` / `prune` | `daecore store <same>` |
  | `daecore relocate-home` | `daecore store relocate` |
  | `daecore migrate-to-encrypted` | `daecore store encrypt` |
  | `daecore migrate content-rekey` | `daecore store rekey` |
  | `daecore stats` | `daecore report stats` |
  | `daecore oci-report` | `daecore report oci` |
  | `daecore routing-report` | `daecore report routing` |
  | `daecore observability ...` | `daecore report observability ...` |
  | `daecore explain` | `daecore report explain` |
  | `daecore inspect ...` | `daecore report inspect ...` |
  | `daecore info` | `daecore report info` |
  | `daecore warm` | `daecore runtime warm` |
  | `daecore hosts align` | `daecore runtime hosts` |
  | `daecore reclassify` | `daecore memory reclassify` |
  | `daecore correction revert` | `daecore memory revert-correction` |
  | `daecore maintain` | `daecore memory maintain` |
  | `daecore verify-events` / `verify-chain` / `verify-inclusion` / `verify-checkpoint` | `daecore verify events` / `chain` / `inclusion` / `checkpoint` |
  | `daecore anchor export` | `daecore verify anchor` |
  | `daecore breach status` | `daecore archon breach` |
  | `daecore breach acknowledge` | `daecore archon acknowledge` |
  | `daecore feedback submit` / `list` | `daecore archon feedback submit` / `list` |
  | `daecore ui` | `daecore console` |
  | `daecore update --enable` / `--disable` | `daecore update --auto on` / `--auto off` |

  Removed outright: `daecore migrate schema-v2`, `daecore migrate
  epistemic-backfill`, `daecore migrate drop-procedural-firing`, and the
  `migrate` group container (its one remaining member is now
  `daecore store rekey`).

- **Changed: the corpus index is served from side-by-side generation files
  installed by an atomic pointer flip (2026-07-08).** A build writes
  `index.db.gen-NNNN` and installs it by rewriting `index.db.pointer.json`;
  every reader resolves the pointer before opening, so a rebuilt database can no
  longer be paired with a previous run's `-wal`/`-shm` sidecars — the
  "database disk image is malformed" class that could surface behind an exit-0
  refresh. A `PRAGMA quick_check` gates every install; the bare `index.db` is
  retired once a pointer exists; the daemon reopens on an out-of-process flip,
  keyed on a token that includes the generation number; and the pointer install
  retries on transient Windows sharing violations. Live `remember`/`forget`,
  incremental-refresh freshness, warmup first-build detection, the result-cache
  staleness guard, and `refresh_archive` chunk counts all resolve the pointer.

- **Added: a system-wide artifact-hygiene sweep (2026-07-08).** Every temporary
  or backup artifact is reusable or auto-pruned; telemetry is retained
  indefinitely. A `daecore prune` command (dry-run unless `--apply`) and a daily
  daemon task reclaim superseded index generations, stale rebuild temps, and
  expired snapshots, both honoring `DAECORE_ARTIFACT_PRUNE_DISABLED`.

- **Changed: package layout — root subsystems became packages; import paths
  moved (2026-07-07).** Pure-move restructuring with the layering now
  enforced by an executable contract (`tests/core/test_architecture_layering.py`;
  see ARCHITECTURE.md "Package layering"). Import-path changes:
  `daecore.admission_prototypes` → `daecore.admission.prototypes`
  (`daecore.admission`'s public surface is unchanged);
  `daecore.recall_policy` → `daecore.retrieval.recall_policy`;
  `daecore.humanize` removed — `format_duration_ms_with_seconds` now lives in
  `daecore.term`; the six one-shot migration modules moved under
  `daecore.memory.migrations.*`; `utc_now`/`format_time` moved to the new
  root leaf `daecore.time_utils` (`daecore.memory.schema` still exposes them
  for its own types); `daecore.backup` is now a package (public names
  unchanged);
  `daecore.server.daemon` → `daecore.server.transport`;
  `daecore.cli.retrieval` → `daecore.cli.retrieval_commands`;
  `daecore.retrieval.clustering` → `daecore.ui.clustering` (Console
  clustering is a presentation concern, not retrieval); and
  `daecore.memory` no longer re-exports the eval helpers — import them
  from `daecore.eval.memory`. All are breaking import-path changes; no
  compatibility shims are provided.

- **Fixed: a memory record with a retired taxonomy value made the whole store
  unreadable (2026-07-02).** `MemoryRecord.from_dict` runs on every stored row,
  so one record carrying a value a schema migration removed — the pre-5-facet
  content_type `'design'` or epistemic_class `'refuted'` — raised through the
  strict validator and crashed recall, reclassify, forget, and every list.
  The read boundary now repairs anything the validator would reject on a legacy
  row — retired enum values (`content_type`→observation, `epistemic_class`→
  lowest-trust) AND a malformed `invalid_at < valid_at` interval (dropped to an
  open interval) — before validation, and logs a de-duplicated telemetry line so
  the auto-migration is visible; `reclassify --all` re-stamps coerced facets. The
  write path is unchanged — `validate_record` still enforces on writes.

- **Fixed: `daecore update` re-ran the full install every time after a failed
  reconcile (2026-07-02).** The install-currency marker was only written when
  the post-install reconcile also succeeded, so a failing reconcile left the
  marker stale and every subsequent `update` reinstalled identical code to
  re-attempt it. The marker is now written once the install (+ host-config
  refresh) succeeds, decoupled from reconcile. A failed reconcile no longer
  reinstalls identical code to retry; instead, when the code is already current
  but a reconcile is still pending, `update` runs just the reconcile directly —
  self-healing without the reinstall loop. Applies to both the in-process and
  detached-updater paths.

- **5-facet classifier ships (2026-07-02).** The classifier bundle pin
  moves to `mb5-v0-interim` — a ModernBERT-based model stamping the five-facet surface
  {trap, decision, constraint, mechanism, procedure} with per-facet calibrated
  write/read thresholds — replacing the 4-class `crossenc4_ship_v2` DeBERTa bundle.
  Staging re-verifies the pinned revision and every file's sha256, so existing staged
  copies re-stage automatically. Records and chunks stamped by the previous model
  re-stamp via `daecore reclassify --all` (run once after updating; future classifier
  changes reconcile automatically via `daecore update`).

- **Fixed: idle daemon could hold multiple CPU cores (2026-07-02).** Long-lived
  `daecore serve` processes were observed pinning ~12 of 20 logical cores while idle —
  resident ONNX sessions were built with default `SessionOptions` (one intra-op worker
  per core, spin-waiting enabled). All resident sessions (classifier,
  LoRA embedder, LoRA reranker) now build through a shared factory that caps the
  thread pools (`min(4, cpu_count)`; `DAECORE_ORT_INTRA_OP_THREADS` overrides) and
  disables both ORT spinning flags; the fastembed path gets the same thread cap
  (fastembed exposes no session-options seam, so the cap bounds its worst case).
  Dispatch-latency cost is microseconds at these batch sizes. On a CPU-only box
  with many cores this also caps bulk-ingest embed to 4 threads — raise
  `DAECORE_ORT_INTRA_OP_THREADS` there; GPU boxes are unaffected (their CPU
  pool only runs fallback nodes).

- **`daecore update` self-reconciles; new `daecore reconcile` verb (2026-07-02).**
  `update` now derives the follow-up reconciliations a code change requires from
  stored-vs-package fingerprints (schema version, embedder model, classifier
  version) and runs them in dependency order, instead of hinting. The new
  `daecore reconcile` verb owns the plan (`--check` previews without running;
  `--no-reconcile` on `update` defers); both the in-process and detached-updater
  paths invoke this one executor. `reclassify` now re-stamps corpus chunks as
  well as memory records (a facet re-stamp via the ingest-time planner — no
  re-embed) and anchors the classifier version on `--all` runs, in index meta
  and in store meta on both backends: the encrypted `daecore_meta` table inside
  `store.enc` for the default encrypted store, `meta.json` for JSONL. A
  memory-only workspace (no corpus index) trusts the store anchor alone, so a
  no-change update always plans zero reconciliations.

- **Per-source `recall_<source>` MCP tools and the `recall_tool` config
  field are removed (2026-06-22).** The recall surface is now fixed and
  hand-built. Adding a `[[sources]]` entry feeds ingestion only; its
  content reaches agents through the fixed facet and recency tools —
  never a dynamically generated `recall_<name>` tool. The fixed surface
  is: `recall_decisions`, `recall_rules`, `recall_design`,
  `recall_learnings`, `recall_timeline`, `recall_history`, and
  `recall_memory`, plus `remember`, `brief`, `health`, and the guarded
  maintenance tools. `recall_history` is new: a parameter-less recency
  browse returning the most-recently-modified items across corpus and
  written + imported memory (derived excluded), newest first.

- **`auto` is the sole parser; per-source `parser` selection is retired
  (2026-06-19).** Every source is chunked by the universal `auto` parser, which
  detects each file's shape and dispatches to the matching extractor internally.
  The four named markdown parsers (`bullet_lessons`, `bullet_errors`,
  `markdown_section`, `markdown_h1_h2`) and the JSONL / plain-text parsers are no
  longer registry-selectable — they survive only as `auto`'s internal per-shape
  extractors. `parser =` is no longer a `daecore.toml` field: it is fixed to
  `auto` internally, and a stray `parser =` key is ignored with a one-line notice
  (it can no longer break indexing by pinning a removed name). The detected
  shapes (`dated_entries`, `dated_incidents`, `sections`, `titled_sections`,
  `jsonl_records`, `plaintext_blocks`) surface in diagnostics, not in config.
  Chunk output is unchanged — a committed chunk-equivalence gate
  (`eval/parser/scripts/equivalence_corpus.py`) pins that `auto` reproduces each shape
  extractor's output before the named parsers were removed.
- **Retire legacy `risk_domains` keyword prompt-injector.**
  Removes the `[setup.risk_domains]` taxonomy, derived
  `.claude/hooks/lib/daecore-risk-domains.json`, `daecore setup
  --refresh-config`, the legacy `prompt-daecore-intent-hint.js` hook, and
  `daecore salience seed` (keyword-seeding arm). Fresh installs stay day-0
  quiet until salience activation supplies procedural rules — no thin
  cold-start replacement.
- **`daecore update` is incremental by default (2026-06-14).** Instead of a
  `pipx install --force` that force-reinstalls every dependency on each run,
  the update now reinstalls only daecore's own code and lets the resolver skip
  unchanged dependencies — `uv pip install` when `uv` is on PATH (hardlink
  install from the shared cache), otherwise pip via `pipx runpip` (a shared pip
  that is never reinstalled into the venv). `--full` restores the old
  force-reinstall-everything path (also the way to resync `pipx`'s recorded
  metadata). The incremental path no longer clobbers an installed GPU ONNX
  Runtime flavor, so the capture/restore step is a no-op outside `--full`. The
  update output is also condensed to one status line per step. A schema-migration
  error deferred by `--no-refresh` makes `daecore update` exit nonzero on POSIX;
  on Windows the install runs in a detached updater that the parent must spawn and
  exit, so that failure is shown in the updater's console (a red summary) rather
  than the parent's exit code — scripts on Windows should re-check `daecore status`.
- **In-place corpus-schema migrations skip the re-embed on minor bumps
  (2026-06-14).** A MINOR (decimal) `SCHEMA_VERSION` bump that only renames or
  relabels within the same table shape now migrates the existing index in place
  (ALTER / UPDATE / index swap, transactional) instead of dropping the corpus
  and re-embedding it. The new `daecore migrate-schema` verb applies a
  registered path (exit 0) or reports that a full `daecore refresh` rebuild is
  required (exit 3); `daecore update` calls it automatically and only re-embeds
  when no in-place path exists. Structural (integer) bumps still rebuild. See
  `docs/schema-versioning.md`.
- **MCP recall no longer destructively rebuilds the active index (2026-06-04).**
  Stale or drifted read-path access now serves the last usable snapshot and
  does not start rebuild work unless the operator explicitly enables
  `DAECORE_AUTO_REFRESH_ON_STALE=1`; explicit MCP `refresh_archive` uses a
  temp-file rebuild plus atomic swap instead of running `build_index(config)`
  against `index.db`. If a legacy timeout left `index.db` as a valid 0-chunk
  database while `index.db.bak` is populated, startup/searcher access restores
  the backup before opening recall.
- **Claude hook daemon autostart is opt-in (2026-06-04).** The
  `SessionStart` and `UserPromptSubmit` hooks no longer create a second daemon
  spawn owner by default. The MCP launcher remains responsible for daemon
  autostart; operators who intentionally want the legacy Claude SessionStart
  spawn path can set `DAECORE_DAEMON_AUTOSTART=1`. This prevents Windows hosts
  from looping through visible console/`pythonw.exe` daemon starts when health
  checks or prompt-time salience calls are slow.
- **Timed-out MCP workers are hard-contained (2026-06-04).** Native MCP tool
  deadlines still return a structured timeout error to the caller, but a worker
  that keeps running after timeout now gets a short hard-exit grace
  (`DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC`, default 5s). If it does not finish, the
  daemon exits with code 124 and the launcher respawns a clean process. This
  prevents timed-out retrieval/embedding calls from leaving a Python worker
  burning CPU/RAM until an operator kills it.

### Salience — efferent proactive-output engine (2026-05-30)

Daecore can now *fire* relevant durable memory at host events instead of only
answering recall queries. On a prompt the daemon builds a situation, infers
candidates from both the canonical corpus and generated memory, runs a
fail-closed attention gate, and returns a pedigree-tagged `<system-reminder>` —
all without invoking a model on the hot path.

- **Firing pipeline + `/salience/evaluate` daemon route.** Observe → Infer →
  attention gate → compose. The gate is fail-closed: only provenance-bound
  classes (`canonical` / `user_confirmed`, plus evidence-promoted
  `observed_runtime`) fire by default; `[salience] fire_unverified` is the sole
  loosening and raises a persistent `daecore doctor` signal. Relevance, per-rule
  cooldown / session cap, content-hash dedup, context-pressure, corroboration,
  and a per-session advisory token budget all bound output.
- **Warm-only firing.** Salience fires on every host event, so the route returns
  a `daemon_cold` skip and starts a single background warmup rather than block a
  prompt on a cold first recall; the host falls back to its legacy reflex until
  the daemon is warm.
- **OCI coordinate-bias ranking.** Inferred candidates are ordered by a
  six-axis spatial/anchor/temporal/causal scorer over already-stamped record
  coordinates; canonical recall with no situation is unchanged (null-axis → 0).
- **Project isolation.** Cross-project candidates are refused at fire time; the
  `SalienceReconciler` (HYBRID) watches for cross-project fires (breach) and
  registered-but-never-fired rules (under-fire drift).
- **Host relay cutover.** The `UserPromptSubmit` hook relays to the daemon and
  prints the rendered reminder; the previous keyword-classifier reflex is
  retained behind `DAECORE_SALIENCE_ENABLED=0` for one minor release. A
  `PreCompact` hook resets the per-session budget on a fresh context window.
- **Operator rules.** `daecore salience seed` ingests the risk-domain taxonomy
  into global, operator-pedigree procedural rules (one per keyword; idempotent);
  `daecore inspect salience` shows rules, lifetime fire stats, and reconciler
  state. Procedural rules are seed/operator-authored only — no MCP tool can
  create one.
- **Config + observability.** New `[salience]` config (`enabled`,
  `fire_unverified`, `relevance_threshold`, `advisory_token_budget`) with
  `DAECORE_SALIENCE_ENABLED` / `DAECORE_ADVISORY_TOKEN_BUDGET` env overrides; a
  `salience.fired` audit event; a fault-injection corpus gating fire-grounded
  (≥0.60) and false-positive (≤0.10) rates.

### Harden recovery-marker, daemon liveness, and epistemic backfill (2026-05-29)

Follow-up fixes from an independent review of the changes below:

- **Latching doctor errors no longer scroll out of the tail window.** The
  `event-log-errors` check tailed each log to the last 500 lines *before*
  resolving latch state, so a `watcher_failed` / `upgrade.install_failed` buried
  under newer rows with no recovery was silently dropped — a false OK while the
  subsystem was still down. Latching faults are now resolved against the full log
  (a substring pre-filter keeps the scan cheap); transient/unknown errors still
  use the tail window.
- **SessionStart spawn-suppression verifies the endpoint, not just a live pid.**
  `daemonAlive()` (pid-only) could be a reused pid from a stale pidfile or a
  daemon left on a since-changed `DAECORE_DAEMON_PORT`, wrongly skipping the
  spawn the configured endpoint needs. `run()` now gates on a short-timeout
  `GET /health` probe (`daemonServing()`); pid-liveness stays for the cheaper
  prompt-hook gating.
- **Epistemic backfill never downgrades an explicit high-trust class.** The
  re-stamp predicate matched any stamped record that was not `agent_authored`,
  keying on the post-deserialisation value — which cannot distinguish a legacy
  null (read back as the fallback) from an explicitly-classified record. It now
  matches only the fallback classes (`derived_synthesis`, `imported`), so a
  stamped `user_confirmed` / `canonical` record keeps its pedigree. No live
  record could trigger the old hazard (the `remember` tool has no class
  parameter, so stamped writes are always `agent_authored` or legacy-null), so
  no data was corrupted; this hardens the migration as a durable artifact.

### Doctor event-log errors clear by recovery, not by age (2026-05-29)

`daecore doctor` event diagnostics now match the suppression mechanism to each
fault's emission pattern. `mcp-rate-limit` and `read-audit-rate`, plus transient
`event-log-errors` (mcp tool timeout/config/busy, `mcp_connection_failed`,
per-file reindex `error`), surface only fresh records — they re-fire while the
condition persists, so recency captures live problems. Latching faults that fire
once and never re-emit (`watcher_failed`, `upgrade.install_failed`) instead stay
visible until a matching recovery event appears later in the same log
(`watcher_started` — newly emitted on a successful watcher start — or the existing
`upgrade.installed`); the prior age cutoff would have silently cleared a watcher
that is still down. Recovery is matched by append order, so a re-failure after a
recovery stays visible, and unrecognised error kinds always surface (fail toward
over-surfacing). Raw JSONL logs retain full history for manual audit.

### Liveness-gate the prompt hint when the daemon is unreachable (2026-05-29)

The UserPromptSubmit hint hooks pointed the agent at `mcp__daecore__recall_*`
even when the daemon was unreachable: `prompt-salience-relay.js` (then named `prompt-lessons-injector.js`) fell back to
the static `[DAECORE HINT]` lessons-recall string on `daemon_down` /
`timeout` / `transport_error` (and re-emitted it ungated when the reflex was
disabled), and the legacy `prompt-daecore-intent-hint.js` emitted it with no
liveness check at all. Pointing the agent at an unreachable tool trains the
agent to ignore hints. Both hooks now suppress the hint when the daemon is
unreachable — keyed on the reflex fetch's own transport result, or on
`daemonAlive()` (cheap PID-file probe) for the no-fetch paths. `parse_error`
still emits, since the daemon responded and the tools are live.

### Claude SessionStart daemon hook skips already-live daemon (2026-05-29)

The rendered Claude SessionStart daemon auto-spawn hook now reliably skips the
spawn when a daemon is already serving. Two bugs compounded: `run()` ignored
`daemonAlive()` (so every session start attempted a spawn), and `daemonAlive()`
itself only recognised a long-obsolete `{pid, port}` pidfile shape — the daemon
writes a bare integer string (serving) or `{"state":"draining","pid":N}` — so it
returned false even for a healthy daemon. `run()` now gates on `daemonAlive()`,
which parses both real pidfile forms (treating `draining` as not-serving). The
port lock had prevented a second durable daemon, but the redundant spawns created
avoidable launcher-process churn. `tests/server/test_lifecycle.py` pins the
alive-pidfile skip path.

### Stamp agent-authored epistemic class on `daecore_remember` writes + backfill (2026-05-29)

The MCP write path never set `epistemic_class`, so every `daecore_remember` write
persisted a null class and read back as `imported` (3rd-highest trust) via the
provenance catch-all — mislabeling all agent memories. The wal_record now stamps
`agent_authored` (`server/tools/memory.py`) and `WriteQueue.flush` forwards it on both
branches to the store. A one-shot, idempotent `daecore migrate epistemic-backfill`
(dry-run by default; `--apply` to write; `daecore restore`-reversible) re-stamps existing
mislabeled records — discriminator `source_origin=='stamped'` + reads-`imported` + no
`_daecore_provenance`, so genuine imports (`source_origin=='imported'` + provenance) are
never touched. Each rewrite emits a `MemoryEventType.EPISTEMIC_RECLASSIFIED` audit event.
The re-stamp runs under the store lock via `patch_matching_under_lock`, re-reading
candidates inside the lock and mutating only `epistemic_class`/`updated_at`, so a
concurrent daemon update to a candidate (activation, state, metadata) is never clobbered.
Once the backfill has run, the provenance→class catch-all fail-closes to
`derived_synthesis` (the lowest-trust class) so unknown-origin records never inherit
unearned trust.

### Indefinite memory retention — decay demotes, never deletes (2026-05-29)

Adaptive decay no longer moves any record to the terminal `EXPIRED` state; every tier
demotes to `DECAYED` (still retrievable + reactivatable) once strength falls below its
floor, and only `forget` removes a record. Tier half-lives extended for gentler
rank-decay (WORKING 72→240h, SHORT 336→1080h, LONG 3600→8760h); `EXPIRE_THRESHOLDS`
renamed `DEMOTE_THRESHOLDS`. Raw native-import mirrors keep their separate privacy TTL.

### Rename ProceduralFireReconciler → SalienceReconciler (2026-05-29)

The Archon stub reconciler for procedural-memory signals is renamed to match the Salience
engine that supersedes Procedural Memory (file / class / `reconciler_id` /
`catalog_categories`→`salience` / registry / tests). Behavior unchanged — still emits
`IN_SYNC` until the Salience engine ships.

### Coverage gate — enforce per-package floors instead of one aggregate (2026-05-28)

The rebalancing safety net (`tools/test/check_baseline.py`) compared a single
cumulative line/branch rate across all gated packages, so a regression in one
package could clear the gate if another package gained coverage in the same
capture cycle. `check-coverage` now enforces a floor PER gated package — each
must stay at or above its prior line AND branch rate, and a breach names the
offending package. `coverage.json` stores per-package metrics (a legacy
single-aggregate baseline is detected and recaptured). File→package attribution
matches on a path boundary, so `store` no longer absorbs `storage` files.
Verified: a deliberately raised per-package floor is caught and named (exit 1);
`tests/tools/test_check_baseline.py` pins the boundary attribution and the
metric math.

### Simplify graph reference extraction — drop vestigial double-pass loop (2026-05-28)

`extract_references` wrapped its candidate-matching block in a `for _ in (False, True)`
loop whose iteration variable was never used, so the second pass only ever repeated the
first (a no-op once the first pass matched or exhausted the candidates). Removed the
wrapper and the now-redundant `break`; the candidate loop runs once, and its `for…else`
skips to the next match when nothing resolves. Behavior is unchanged — the graph
extraction property tests (closure, dedup, determinism, zero-pad and case-insensitive
lookup) and the indexer graph-reference delta tests all pass.

### Test consolidation — remove the subsumed doctor partition-contract class (2026-05-28)

Removes `tests/doctor/test_three_state.py::PartitionContractTests` (both methods). It is
fully superseded by `tests/doctor/test_partition_routing_contract.py`, whose exhaustive
routing test enumerates every `CHECK_REGISTRY` name, routes each through
`partition_findings`, and asserts the exact destination bucket plus emptiness of every
other bucket — strictly stronger than the removed class's tautological "lands in exactly
one bucket" check (which the upstream-patch catch-all satisfied regardless of routing
correctness) and its hand-picked 8-name subset. The cumulative coverage floor is
unchanged (line 0.7571, branch 0.6419), confirming the deletion drops no unique coverage.

### Test-tier rebalancing — defect-driven tiers for demo/launcher/graph + parser & naming contracts (2026-05-28)

Adds defect-driven higher tiers to the five remaining modules that carried a
real gap, each sized by its defect class rather than a uniform checklist:

- **`launcher`** (was untested) — property tests pin `SpawnBudget` arithmetic:
  `remaining`/`elapsed`/`cap_timeout` stay non-negative and clamped and
  `exceeded` agrees with `remaining() <= 0`, with the monotonic clock pinned so
  the invariants are exact rather than racing wall time.
- **`graph`** (extraction was untested) — property + unit tests pin
  reference-extraction closure (no destination outside the registry),
  deduplication, determinism, and the case-insensitive + zero-padded-numeric
  lookup contract; registry keys are lowercased and values are repo-relative
  POSIX paths.
- **`demo`** (was untested) — contract tests pin the scripted plan: exactly 30
  seed records (3 per content_type across all 10 types), unique well-formed
  ids, the fixed 7-step order, and plan-time purity (building a plan never
  creates the home directory).
- **`parsers`** — a cross-parser contract test asserts the universal chunk
  contract (source, repo-relative POSIX source_path, non-empty content) holds
  for every built-in parser at once, and fails if a new built-in is registered
  without a representative input.
- **`auto_init`** — a contract test pins that `assign_names` never silently
  drops or collapses a source on a name collision: one named source per input
  in order, globally unique final names, and every collision surfaced in the
  resolution map.

#### Changed

- The coverage safety net adds `graph`, `demo`, `launcher`. `parsers` and
  `auto_init` are intentionally not gated: their coverage lives in
  `tests/indexing`, which carries pre-existing cross-dir-order-fragile
  delta-update tests (they pass in isolation and in the full suite but fail
  inside the capture's specific dir subset), and both modules already have
  substantial dedicated coverage.

### CLI entry-point split + dispatch contract (2026-05-28)

Closes the `cli` parser→handler dispatch-parity gap that the test-tier pass
below deferred. `daecore.cli.parser.main()` is split into `build_parser()`
(the full argparse construction, returned for inspection) and a lazy
`_build_command_handlers()` factory; the four nested command dispatchers
(`anchor`, `archon`, `breach`, `feedback`) move from closures to module-level
functions. `main()` is now only the delegated `setup`/`install` short-circuit,
`build_parser()`, `parse_args()`, and a handler lookup. Behavior is unchanged —
the construction body is byte-identical and the short-circuit still runs before
`parse_args()`.

- A contract test (`tests/cli/test_cli_dispatch_contract.py`) pins the parser's
  registered subcommand choices to the handler map in both directions: a
  subcommand with no handler (a `KeyError` at dispatch) and a handler with no
  subcommand (dead code) each fail. It also pins that the choice set is
  invariant to `DAECORE_SHOW_DEV` (which gates help visibility, not
  registration) and that the nested dispatchers fail closed on an unknown
  sub-subcommand.

The handler map is built on call rather than as a module-level dict literal:
`cli/__init__.py` imports `parser` while the package is still initializing, so
resolving `daecore.cli` attributes at import time would read a partial module.
For the same reason `build_parser()` and every dispatcher import `daecore.cli`
lazily — the construction binds `cmd_memory_*` via `set_defaults`, and the
dispatchers resolve their targets, only at call time.

### Test-tier rebalancing — doctor, setup, eval higher tiers (2026-05-28)

Adds higher tiers to three of the four largest modules. `cli`'s handlers
and helpers are already well-covered across its test suite; its one
genuine gap (parser→handler dispatch parity) needs a small testability
refactor of the entry point and is deferred.

- **`doctor`** — a partition-routing contract test pins every
  `CHECK_REGISTRY` name to a hand-declared `EXPECTED_BUCKET`, exercised
  through `partition_findings`, plus a breach/hardware → `UNFIXABLE`
  remediation invariant. This replaces an existing classification test
  that was tautological (the FAIL catch-all guaranteed exactly-one-bucket
  regardless of routing correctness).
- **`setup`** — property tests pin merge-engine idempotency for the
  toml-block and json-patch engines (a second merge of the same owned
  block is a `NOOP`, never a duplicate or clobber), that the first merge
  actually changes the base (guards against an identity-function merge),
  sentinel-key round-trip closure, user-content preservation, and that a
  changed template hash yields a STALE plan rather than a NOOP.
- **`eval`** — property tests pin `compute_metrics` determinism, [0,1]
  bounds, rank-monotonicity, and all-correct→1.0 / all-miss→0.0, plus the
  shadow-replay scorers' return-shape and internal consistency
  (`memory_tool_calls <= tool_calls`).

#### Changed

- The coverage safety net adds `cli`, `setup`, `doctor`. `eval` is
  intentionally excluded from the `--cov` capture: `tests/eval` imports
  numpy/scipy C-extensions that trip coverage.py's "cannot load module
  more than once per process" under instrumentation; its tests still run
  in the full suite.

#### Notes

- Flagged (not a live bug): `eval.compute_metrics` does not dedupe
  `retrieved_ids`, so duplicate ids could push `recall@k` above 1.0.
  Production searchers return distinct rowids, so this never fires; a
  boundary `assert` would harden it.

### Test-tier rebalancing — memory + retrieval, and two bugs they caught (2026-05-28)

Adds higher tiers to the large `memory` and `retrieval` modules; `server`
was found already balanced (its tool-registration contract and a real
FastMCP composition smoke test already exist) and gained no redundant
tests. The memory property/contract pass surfaced two genuine production
defects, now fixed with regression tests.

- **`memory`** — contract tests enumerate `MemoryState` / `MemoryTier` and
  assert each round-trips through validate/serialize; property tests pin
  forget-delay clamps as deterministic and floored, and the forget state
  machine's "executed stays executed" monotonicity; schema-version
  stamping on records, edges, and events.
- **`retrieval`** — property tests pin fusion determinism, closure (the
  fused output is exactly the union of input ids — nothing invented or
  dropped), single-list identity, and rank/co-occurrence ordering for both
  `_rrf_fuse` and `_tm2c2_fuse`, plus the BM25 sign and `_to_result` row
  shape. Retrieval test count 90 → 112.

#### Fixed

- **`MemoryEvent.from_dict` rejects a future `schema_version`**
  (`src/daecore/memory/schema.py`). It silently accepted any version while
  its `MemoryRecord` / `MemoryEdge` siblings raised — a newer-format event
  read by an older runtime was accepted instead of refused. Now guarded
  symmetrically.
- **`forget --before --by valid_at|observed_at` now matches records**
  (`src/daecore/memory/forget.py`). `_record_time` read `record.metadata`
  for these selectors, but `valid_at` / `observed_at` are first-class
  record fields never present in metadata, so those two of the three
  documented `FORGET_BY_FIELDS` silently matched nothing. It now reads the
  first-class field first, keeping metadata as a fallback for custom names.

### Test-tier rebalancing — foundation modules + a fail-loud lifecycle fix (2026-05-28)

Extends the four-tier discipline to the foundation layer (`security`,
`storage`, `daemon`), which already had unit coverage but lacked the
higher tiers. Tiers chosen per defect class:

- **`security`** — property tests pin machine-key derivation determinism +
  sensitivity (a constant-key regression that passes the existing
  two-call test fails the arbitrary-host-id sensitivity test); contract
  tests pin the fail-closed `KeystoreUnavailableError` path (raises when
  no key is available unless `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK` opts
  into the machine-derived fallback) and OS-keychain backend dispatch /
  interface parity. (The derivation is `HMAC-SHA256(pepper, host_id)`.)
- **`storage`** — property tests pin SQLCipher encryption round-trip
  (text + binary) and that a wrong key raises `EncryptedDbUnavailable` at
  open rather than silently returning empty; contract tests pin idempotent
  open/migrate, the `SCHEMA_VERSION`-vs-migration-sequence invariant, and
  meta-store row-shape parity.
- **`daemon`** — a property test pins the scheduler fire/skip boundary
  (`replay_overdue` fires iff `now - last_run >= interval`, never
  double-fires at a fixed `now`) over arbitrary timings; lock parse and
  concurrency were already example-covered, so those tiers were skipped.

59 new tests across the three modules; the full suite stays green.

#### Fixed

- **Sentinel lifecycle `disable`/`enable` fail loud on a missing project
  root** (`src/daecore/sentinel/lifecycle.py`). `disable(scope='all')` (or
  `scope='project'`) with no `project_root` silently dropped the project
  leg — contradicting the function's own docstring and diverging from
  `sentinel_path()`, which raises. Both now raise `ValueError` via a shared
  `_require_project_root` guard. The CLI is unaffected (it always resolves
  `project_root` to the cwd); the change only hardens the programmatic API.

#### Changed

- The coverage safety net (`tools/test/check_baseline.py`) tracks the
  foundation packages too; its `--cov` capture instruction is now derived
  from `TARGET_PACKAGE_PREFIXES` so the operator-facing command can never
  drift from the aggregation scope.

### Test-tier rebalancing — contract, property, and integration coverage for unit-only modules (2026-05-28)

The four-tier test discipline (unit / contract / property / e2e) previously
covered only the `archon` package. Five modules that carried zero or
unit-only tests now gain the higher tiers, with each tier chosen for the
module's actual defect class rather than applied as a uniform checklist:

- **`sentinel`** (was zero tests; 17 importers) — unit + real-filesystem
  integration for disable/enable/status scope composition and idempotency,
  plus property tests for hash determinism, ownership/marker/owned-block
  round-trips, and lifecycle idempotency. Verification covers all seven
  breach-classification branches.
- **`store/write_queue`** — unit + property for crash-safe WAL replay
  (tombstone skip, corrupt-line tolerance), MemTable entry/byte caps
  including the dedup byte-delta path, and idempotent replay.
- **`agentic`** — unit for the evidence-contract and markdown-render
  helpers, a contract test pinning evidence producer/consumer key parity,
  and direct coverage of the eval-candidate hygiene file transform.
- **`config`** — unit for the `ConfigError` validation branches, a contract
  test proving every `VALID_FUSION_MODES` / `VALID_GRAPH_REF_TYPES` /
  `VALID_SCOPE_MODES` value parses, and property tests for env > toml >
  default override precedence and index-signature determinism/sensitivity.
- **`mcp/rate_limit`** — a property test asserting no sliding 60-second
  window ever exceeds the configured cap under arbitrary arrival schedules,
  with a unit floor for the boundary cases.

111 new tests (30 sub-cases) added across the five modules; the full suite
stays green.

#### Added

- Test-isolation conftests that redirect `DAECORE_HOME` to a per-test temp
  directory at the directory boundary and assert the redirect held, so a
  test can never touch the live install.

#### Changed

- The coverage safety net (`tools/test/check_baseline.py`) now locks one
  cumulative line/branch floor across every package under the four-tier
  discipline (`archon`, `sentinel`, `store`, `agentic`, `config`, `mcp`)
  instead of `archon` alone, so a future consolidation pass that drops an
  edge-case test anywhere in the set fails the gate.

### Archon hardening — integrity, recall-gate, and partition routing (2026-05-28)

Independent review of the live Archon implementation surfaced seven
composition / atomicity / fail-mode defects: a doctor partition routing
mismatch that silently misrouted every breach signal, a Bus that was
allocated but never drained in production, a non-atomic sentinel write,
a recall-gate that failed open on unexpected exceptions, a daemon home
resolution that bypassed `DAECORE_HOME`, an `acknowledge` flow that
wedged on mid-sequence crash, and a fault-injection corpus that exercised
unit primitives without ever composing them end-to-end. All patched.
Final source-tree sweep: **2585 passed, 10 skipped, 5 warnings, 26
subtests passed** (one Windows sub-ms perf-bound test isolated to
small-sample scheduler jitter; passes in isolation; not a regression);
`ruff check src tests` clean.

#### Fixed

- **[critical] Three-state doctor partition now routes production breach signals
  to the BREACH SIGNAL bucket** (`src/daecore/doctor/three_state.py`). The
  partition sets stored signal names in snake_case (`page_checksum_mismatch`,
  `fs_virtualization_detected`) while production checks emit them in kebab-case
  (`page-checksum-mismatch`, `fs-virtualization`). The result: every real
  breach signal landed in the catch-all "upstream patch required" bucket with
  the wrong operator-action prompt. The fix normalizes signal names to a
  canonical kebab-case routing key via a new `_canonical_signal_name` helper
  before partition lookup; the partition sets now store the production-emitted
  kebab forms; the YAML template lookup tolerates both delimiter styles. New
  contract test enumerates every `CHECK_REGISTRY` name and asserts each lands
  in exactly one partition bucket — the mutation test that would have caught
  the original divergence.
- **[critical] Archon Bus is allocated, attached to the registry, and drained
  by a daemon thread** (`src/daecore/cli/daemon_commands.py`). The reconciler
  loop was built via `build_default_registry()` with no bus, so
  reconciler-state events were never published in production;
  `subscribe_decision_audit` and `subscribe_reconciler_audit` had zero call
  sites under `src/`. The new wiring allocates an `ArchonBus`, passes it to
  `build_default_registry(bus=bus)`, subscribes the decision audit when the
  meta-store is reachable, attaches an in-process reconciler-state sink for
  live status, and spawns a `daecore-bus-drain` thread that calls
  `bus.drain()` every 1s. Subscribers now receive events; the uncapped
  critical lane no longer accumulates BREACH_SIGNAL / LAYER_CRASH events
  unboundedly.
- **[high] Breach sentinel write is atomic via temp + os.replace**
  (`src/daecore/archon/breach.py`). The previous `write_text` direct-write had
  a Windows concurrent-read window during which a half-written sentinel was
  treated as `kind=SCHEMA_VALIDATION` (per the unreadable-sentinel fallback
  in `current_state`), masking the real breach kind for the operator. The
  writer now goes through `tmp.write_text` + `os.replace(tmp, sentinel)`. The
  clear path tolerates Windows `PermissionError` on `unlink` (another reader
  holding the file open) by leaving the sentinel in place — the next
  `acknowledge` retry is idempotent (see below) and clears it.
- **[high] Recall-breach gate fails CLOSED on every exception path**
  (`src/daecore/server/tool_runtime.py`). Previously `ImportError` and
  `FileNotFoundError` returned silently (fail-open) and unknown exceptions
  bubbled as raw Python exceptions instead of structured `McpError`s. A
  corrupt venv or partial install would silently bypass the gate. The gate
  now raises `McpError` with `breach_gate_undecidable=True` on every
  exception path other than `BreachRefusedError`; the agent always sees a
  structured fail-closed signal when the gate cannot be evaluated.
- **[high] Reconciler-loop home resolution respects `DAECORE_HOME`**
  (`src/daecore/cli/daemon_commands.py`). The fallback at `cmd_serve` was a
  literal `Path.home() / '.daecore'` that bypassed the canonical
  `daecore.paths.home()` helper — meaning a test with `DAECORE_HOME=tmpdir`
  and a broken config could still write reconciler-state and the breach
  sentinel into the operator's real home. Fixed to fall back through
  `paths.home()` so the env-var override discipline holds for every code path
  in the daemon.
- **[medium] Breach `acknowledge` is idempotent across mid-sequence crash**
  (`src/daecore/archon/breach.py`). Previously `acknowledge()` wrote a fresh
  `uuid4()` decision_id and anchor_id per call; if `append_chain_anchor`
  raised after `decision_log.record` succeeded (e.g., disk full mid-step),
  re-running `acknowledge` would create a duplicate breach_acknowledge row
  and leave the chain in a wedged state. The fix derives `decision_id` and
  `anchor_id` deterministically (uuid5 over a namespace + the breach state +
  reason), passes `allow_idempotent=True` on the decision write, and swallows
  the sqlite `IntegrityError` on duplicate anchor_id — so re-running with the
  same reason converges to the cleared state.
- **[medium] Fault-injection corpus has an end-to-end recall-gate trace**
  (`src/daecore/eval/archon_corpus.py`, `tests/eval/corpus/archon_fault_injection/traces.jsonl`).
  The previous corpus exercised primitives in isolation — no trace walked the
  daemon-side composition that matters operationally (writer → sentinel →
  `mcp_tool_guard(breach_check=True)` → `McpError`). A new `recall_gate_e2e`
  category + trace asserts the composed path holds; the corpus replay rate
  remains 100% with the new trace included.

#### Changed

- **`_attach_chain_storage` now returns the opened meta-store** so the daemon
  can wire `subscribe_decision_audit(bus, DecisionLog(meta))` after the
  per-project attachments complete. Callers that previously ignored the
  return value are unaffected.
- **`partition_findings` looks up via canonical kebab-case routing keys** —
  `finding.name` is preserved unchanged in the rendered output; only the
  partition lookup key normalizes. Tests fabricating snake_case names continue
  to work; production kebab-case names now route correctly.

#### Tests

- 6 new tests across 3 files: `tests/doctor/test_three_state.py` (+2 —
  partition contract for production names + every-registered-name-classified),
  `tests/server/test_breach_gate.py` (+1 — fail-closed on unexpected
  exception), `tests/cli/test_daemon_reconciler_loop.py` (+3 — bus attached to
  registry, drain delivers events, audit sink fires).
- New trace + replayer for the `recall_gate_e2e` corpus category.

### Archon hardening — verify-inclusion trust rule, feedback list, packaged source comments (2026-05-27)

A follow-up review surfaced four residual issues: a tautological trust-rule
bug in `verify-inclusion`, a usability gap in `feedback list` (project-scoped
rows invisible), source comments that pointed at non-shipped planning material,
and a misleading wheel-support claim in the test-only fault-injection corpus
loader. All patched. Final sweep:
**2554 passed, 10 skipped** in 148.38s (one intermittent perf-bound test
isolated to small-sample p95 noise on Windows sub-ms timings; passes
cleanly in isolation; not a regression from these changes).
`ruff check src tests` clean.

#### Fixed

- **[high] `verify-inclusion` trust rule now requires an INDEPENDENT anchor match** (`src/daecore/cli/verify_commands.py`). The previous trust formula returned `ok=True` for proof self-consistency alone (tautological — the verifier built the tree from the rows it then verified against) AND had an `and`/`or` precedence bug that flipped to `ok=False` when only `--against` was provided. New rule: `ok=True` requires `proof_self_consistent AND (anchored_match OR against_match)`. Both-anchors-absent → `ok=False` with reason `no_anchor_available`. Either-anchor-mismatch → `ok=False` with reason `anchor_mismatch`. New `ok_reason` field surfaces the verdict reason structurally.
- **[high] `feedback list` enumerates per-project audit rows** (`src/daecore/cli/archon_commands.py` + `src/daecore/cli/parser.py`). The command previously read only `archon_global`; project-scoped feedback wrote to per-project stores and was invisible. Added `--project-id <id>` and `--all-projects` flags; default still global-only (preserves existing CLI behavior). Output shape changed to `{global: [...], projects: {<pid>: [...]}}`. CLI no longer short-circuits when `meta.enc` is absent if per-project stores exist.
- **[medium] Source comments now use inline behavior descriptions** (`transparency.py`, `reconcilers/_base.py`, `reconcilers/__init__.py`, `three_state.py`, `doctor/checks.py`, `encrypted_meta_schema.py`, `meta_store.py`, `sqlcipher_backend.py`, `cli/verify_commands.py`). Comments previously pointed at non-shipped planning material, which left readers of the installed source tree without the relevant context. References were replaced with inline behavior descriptions. Source-tree grep confirms zero remaining references.
- **[medium] `archon_corpus` loader is now honest about test-only scope** (`src/daecore/eval/archon_corpus.py`). The previous docstring claimed installed-wheel support but `pyproject.toml` excludes `tests/**` from distributions, so the default load path doesn't resolve post-install. Docstring rewritten to state TEST-ONLY scope. Loader now raises `FileNotFoundError` with a clear hint when the corpus is missing.

#### Tests

- 4 new tests across 2 files: `tests/cli/test_verify_commands.py` (+2 — no-anchor warning state, against-anchor-alone path), `tests/cli/test_archon_commands.py` (+3 — default global-only, `--project-id`, `--all-projects`).

### Archon hardening — recall gate, three-state surface, per-project audit (2026-05-27)

A second review surfaced eight composition / integration bugs (one of them
concealing a chain-hash mismatch). All patched. The breach gate now fires
on the recall hot path; `cmd_doctor` renders the three-state surface when
Archon is operational; per-project audit + transparency-log + forget-restart
+ feedback-audit composition gaps are closed.

#### Fixed

- **[critical] Breach gate enforced on the recall hot path** (`src/daecore/server/tool_runtime.py`). `BreachWatcher.assert_recall_allowed()` existed but was never called from `recall_*`, `recall_memory`, `prepare_agent_context`, or any other MCP recall tool. An active `~/.daecore/.breach_active` sentinel did NOT actually stop recall. `mcp_tool_guard` gained a `breach_check=True` flag; the six recall-class tools (recall_<source> family, recall_memory, recall_session_continuation, prepare_context, prepare_brief, prepare_agent_context) opt in. The gate now raises a structured `McpError` BEFORE any cache/search work. Non-recall tools (admin, session-token-budget, remember, flag_conflict) bypass the gate to keep operator surfaces usable during a breach.
- **[critical] `cmd_doctor` now renders the three-state Archon surface** (`src/daecore/cli/daemon_commands.py`). The pre-fix command always used the flat `run_all_checks + doctor_report` path even when Archon was operational. Three-state rendering now auto-enables when `meta.enc` is present; operator can also force it via `--three-state`. Operator-editable handoff templates loaded from `~/.daecore/handoff_templates.yaml` with a package-data fallback. Legacy/pre-Archon homes still see the flat output.
- **[high] Per-project DecisionLog idempotency enforced at storage layer** (`src/daecore/storage/encrypted_schema.py`). The per-project table previously had no UNIQUE constraint on `decision_id` (which lives inside the `_archon_meta` JSON payload), so duplicates wrote silently — diverging from the archon_global UNIQUE-column behavior. Added a partial UNIQUE expression index `idx_archon_per_project_decision_id` on `json_extract(payload, '$._archon_meta.decision_id')` with a `WHERE … IS NOT NULL` clause that preserves legacy rows.
- **[high] Forget audit routes to archon_global; project-scoped forgets survive restart** (`src/daecore/archon/forget.py`). `_record()` previously wrote with `project_id=req.project_id`, which routed project-scoped forgets to per-project storage where `rebuild_from_audit_log` (reads only `_global`) couldn't see them. Forget decisions now ALWAYS land in archon_global; `req.project_id` rides in the `target` dict for traceability. `rebuild_from_audit_log` reconstructs `req.project_id` from there on restart. New test covers project-scoped forget survival.
- **[high] Feedback CLI wires per-project factory; audit-write failures surface** (`src/daecore/cli/archon_commands.py` + `src/daecore/archon/feedback.py`). `cmd_feedback_submit` previously constructed `DecisionLog(meta)` with no project-backend factory; submitting feedback with a `project_id` raised internally but was swallowed by FeedbackIntake's broad except — the operator saw success while the audit row was lost. Two-part fix: (a) FeedbackIntake re-raises after the structured log line so failures propagate; (b) cmd_feedback_submit constructs a real per-project factory mirroring the one in `cmd_verify_chain`.
- **[high] Breach acknowledge refuses when `meta.enc` is absent** (`src/daecore/cli/archon_commands.py`). The CLI previously passed `None` for both `meta_store` and `decision_log` when `meta.enc` didn't exist, silently bypassing the durable-audit requirement. The CLI now refuses with a clear error so a tamper incident cannot be unlocked without a durable record.
- **[high] verify-inclusion compares against the anchored Merkle root + segment_id stable across checkpoints** (`src/daecore/cli/verify_commands.py` + `src/daecore/archon/transparency.py`). Two distinct bugs in the same surface:
  - The verifier built its own Merkle tree from live rows and verified the proof against its own generated root — uniform leaf tampering would pass. Now reads the anchored root from `meta.enc.merkle_roots` (configurable via `--segment`) and reports `anchored_match`; optional `--against <anchor.json>` cross-verifies against an offline anchor.
  - `merkle_roots.segment_id` has UNIQUE constraint and `write_checkpoint_over_streams` reused the same segment_id each checkpoint — second checkpoint hit UNIQUE constraint failure. New `_upsert_merkle_root` helper UPDATEs the existing row in place, preserving segment_id stability between anchor resets.
- **[medium] CHANGELOG entries now use inline behavior descriptions.** Earlier entries pointed at non-shipped planning material by relative path, leaving readers of the installed source tree without the relevant context. The pointers have been replaced with inline behavior descriptions.

#### Changed

- **`mcp_tool_guard` signature gained `breach_check: bool = False`** (`src/daecore/server/tool_runtime.py`). Default-false preserves backward compatibility for admin/non-recall tools.

#### Tests

- 12 new tests across 6 test files: `tests/server/test_breach_gate.py` (+3), `tests/cli/test_doctor_three_state.py` (+3), `tests/memory/test_sqlcipher_backend.py` (+2 per-project decision_id), `tests/archon/test_forget.py` (+1 project-scoped restart), `tests/archon/test_feedback.py` (+1 audit-write surface), `tests/cli/test_archon_commands.py` (+1 meta.enc-absent refusal), `tests/cli/test_verify_commands.py` (+3 anchored-root / uniform-tamper / segment-id stability).

### Archon hardening — chain auto-stamping, breach persistence, restart-replay (2026-05-27)

An independent review of the initial Archon ship surfaced six
tamper-evidence / fail-closed / durability blockers. All patched. Final
source-tree sweep: **2537 passed, 10 skipped, 5 warnings in 139.17s**;
`ruff check src tests` clean.

#### Fixed

- **[critical] DecisionLog now auto-chains every audit row** (`src/daecore/archon/decisions.py`). The previous implementation forwarded `decision.prev_hash` and `decision.row_hash` from the dataclass defaults (both `None`); storage wrote empty strings; `validate_chain` treated all-empty streams as pre-chain. Every Archon decision written through the public API was effectively non-tamper-evident. `DecisionLog.record()` now computes `prev_hash` from the latest row in the target stream and `row_hash` from `compute_row_hash(prev_hash, payload)` BEFORE the append; callers cannot opt out. New tamper-detection test (`test_tamper_through_public_api_detected_by_validate_chain`) records via the public API, mutates a payload via SQL, and asserts `validate_chain` raises `ChainBreakError`.
- **[critical] ChainIntegrityReconciler now persists breach state** (`src/daecore/archon/reconcilers/chain_integrity.py`). The reconciler caught `ChainBreakError` and returned `BREACH_SIGNAL` evaluations but never wrote the `BreachWatcher` sentinel; `assert_recall_allowed()` reads the sentinel, so the recall gate stayed open while the reconciler claimed a breach. The reconciler now routes through `BreachWatcher.check_global_chain` / `check_project_chain` whenever a watcher is attached; both methods persist the sentinel via `_persist_state`. Test (`test_chain_break_persists_breach_and_refuses_recall`) confirms the post-evaluation `assert_recall_allowed()` raises `BreachRefusedError` and the sentinel survives a fresh `BreachWatcher` instantiation (simulated restart).
- **[high] Breach acknowledge now writes a durable audit trail** (`src/daecore/archon/breach.py` + `src/daecore/cli/archon_commands.py`). `BreachWatcher.acknowledge()` accepts optional `meta_store=` + `decision_log=` kwargs; when supplied it writes a `breach_acknowledge` decision row (carrying the operator's reason) plus a `chain_anchor_reset` record BEFORE clearing the sentinel. The CLI verb passes both; the durable records are now part of the immutable Archon chain (and the breach_acknowledge decision composes with Fix 1, so its chain hash validates). Two new tests pin the contract.
- **[high] verify-checkpoint --against now performs deep verification** (`src/daecore/cli/verify_commands.py` + `src/daecore/archon/transparency.py`). The previous implementation only checked that the anchor's `checkpoint_id` matched a live row, then verified the anchor against the live signing seed — a forged anchor under a different master key could pass. Verify now (a) uses the anchor's exported `public_key_hex` (added `verify_checkpoint_signature_with_public_key`), (b) compares canonical-checkpoint-body digests between anchor and live via `canonical_checkpoint_digest`, (c) verifies every segment hash declared in the anchor exists with the same value in the live row. Two new tests cover segment-hash tampering under a stable id and a forged anchor signed under a different master.
- **[high] verify-chain now walks per-project audit streams** (`src/daecore/cli/verify_commands.py`). The command previously only opened `meta.enc` and validated `archon_global`; tampering inside any project's `store.enc.archon_per_project` was invisible to the operator-facing verification command. The verb now enumerates `<home>/projects/<id>/store.enc`, derives each project key, and validates the project chain. Output shape changed from per-stream-top-level to a `streams[]` array with `streams_checked` total. New test seeds a global stream + two project chains, tampers proj-a, and asserts the verb reports proj-a failed while proj-b passed.
- **[high] ForgetScheduler now rebuilds state from the audit log on restart** (`src/daecore/archon/forget.py`). `ForgetScheduler.__init__` started with an empty in-memory `_requests` dict; the audit log retained every `forget_scheduled` / `forget_cancelled` / `forget_executed` decision, but `tick` / `cancel` / `list_pending` only operated on `_requests`. After daemon restart, pending forgets were neither executable nor cancellable. New `ForgetScheduler.rebuild_from_audit_log()` replays the chronologically-ordered decision log to reconstruct request shapes + status transitions; idempotent across multiple calls. Four new tests cover pending / cancelled / executed survival across simulated restart + replay idempotence.

#### Changed

- **`read_project_chain` strips both `_archon_meta` and `kind`** from the read-side payload before reconstructing the canonical chain row (`src/daecore/archon/chain.py`). The per-project storage spread adds a `kind` column to the row dict that the original `decision.to_payload()` never contained; without stripping it, recomputed hashes diverge from stored ones. Documented in `_PROJECT_ROW_NON_PAYLOAD_KEYS` so future schema changes stay aligned.

#### Tests

- 13 new tests across 5 test files: `tests/archon/test_decisions.py` (+3 chain-hashing through public API), `tests/archon/test_reconcilers.py` (+1 chain-break-persists-breach), `tests/archon/test_breach.py` (+2 durable-anchor + chain validation post-ack), `tests/cli/test_verify_commands.py` (+3 segment tampering / forged-anchor / per-project enumeration), `tests/archon/test_forget.py` (+4 restart-replay coverage).

### Archon Layer — Central Nervous System (2026-05-27)

Initial Archon Layer implementation. Ships the integrated bundle: Archon
Bus, decision-log audit chain, layer crash repair, breach detection,
reconciler pattern with 9 reconcilers, feedback intake, forget
orchestration, autogenous performance tuning with six F-perf-*
remediations, three-state doctor, transparency-log Merkle proofs, and a
50-trace fault-injection corpus. Final source-tree sweep:
**2524 passed, 10 skipped, 5 warnings in 154.63s**; `ruff check src tests`
clean; `archon_repair_success_rate` corpus gate at 100% (≥ 95% required).

#### Added

- **Archon Bus** (`src/daecore/archon/bus.py`) — In-process event substrate. `LayerEvent` schema with `LayerId` + `EventType` + `Severity` enums; fire-and-forget `publish`; bounded routine deque with overflow counter + uncapped critical lane that NEVER drops `BREACH_SIGNAL` / `LAYER_CRASH` / severity=CRITICAL. Subscribe filters by layer / event_type / severity / reconciler_id; `snapshot()` for `daecore status --live`.
- **Decision audit log** (`src/daecore/archon/decisions.py`) — `ArchonDecision` dataclass + `DecisionLog` writer routing per-project events to `store.enc.archon_per_project` and cross-project events to new `meta.enc.archon_global`. Idempotent replay via UNIQUE `decision_id`; `subscribe_decision_audit(bus, log)` wires Bus DECISION events into the audit chain.
- **Daemon-global meta-store** (`src/daecore/storage/meta_store.py` + `encrypted_meta_schema.py`) — New SQLCipher meta-store at `~/.daecore/meta.enc`, master-key wrapped via HKDF (salt `meta-store`, info `daecore-archon-meta-key-v1`). Four tables: `archon_global`, `chain_anchors` (segment reset records that legitimize post-acknowledge chain anchors), `checkpoints` (signed transparency-log roots), `merkle_roots` (per-segment Merkle anchors).
- **SHA hash chain** (`src/daecore/archon/chain.py`) — Per-stream chain protocol: `compute_row_hash(prev_hash, payload)` sha256 over canonical JSON; `validate_chain(rows)` raises `ChainBreakError` on divergence; `chain_anchor_walk(rows, anchors)` partitions into legitimate post-reset segments. Per-stream chains for global + each project.
- **Breach detection + acknowledgement** (`src/daecore/archon/breach.py`) — `BreachWatcher` with four detectors (chain validation, mtime drift, page-checksum mismatch, schema validation); plaintext `~/.daecore/.breach_active` sentinel survives encrypted-store unreadability; `assert_recall_allowed()` refuses recall when active; `acknowledge(reason="...")` clears state. CLI gate (`daecore breach acknowledge`) requires TTY + confirmation sentence + `--acknowledge-breach --reason "..."` flag pair.
- **Transparency log** (`src/daecore/archon/transparency.py`) — Per-segment Merkle trees (RFC 6962-style odd-leaf duplication) with O(log N) inclusion proofs; ed25519 checkpoint signing using a derived signing seed (HKDF salt `checkpoint-signing-key`, info `daecore-checkpoint-ed25519-v1`); offline-anchor export to file / USB / GPG via `daecore anchor export`.
- **Layer crash repair** (`src/daecore/archon/repair.py`) — `RepairOrchestrator` with per-layer silence thresholds, exponential backoff (initial 1s → max 1h), no-retry-limit discipline, archon-blocked classification at 24h threshold. Heartbeat-staleness probe (`is_daemon_stale`, `revival_gap_seconds`) for launcher-spawn revival.
- **Reconciler framework + 9 reconcilers** (`src/daecore/archon/reconcilers/`):
  - Fully populated: `DoctorSignalReconciler` (meta-reconciler), `ChainIntegrityReconciler`.
  - Wrapper retrofits over pre-existing mechanisms: `EncryptionReconciler` (over encrypted-canonical-storage doctor signals), `EventSchemaReconciler` (over the SemConv event vocabulary).
  - Formalized from an earlier stub: `BiTemporalSkewReconciler` (returns REPAIR_BLOCKED_EXTERNAL; remediation deferred to multi-machine sync).
  - Stubs awaiting their owning subsystem: `PWIReconciler`, `AnchorFreshnessReconciler`, `FeedbackConsumptionReconciler`, `SalienceReconciler`.
  - `ReconcilerRegistry` cadence dispatch; six-state contract; reconciler-evaluation events publish to Bus; only `BREACH_SIGNAL` + `REPAIR_BLOCKED_EXTERNAL` surface in doctor.
- **Feedback intake** (`src/daecore/archon/feedback.py`) — `FeedbackIntake.submit(...)` with class-based routing (`contradiction` → contradiction_detector, `high_confidence`/`low_confidence`/`guessing` → meta_learner, `refutation` → refutation_manager, etc.). Per-source rate limit (default 10 / 5-minute window); audit-log integration.
- **Forget orchestration** (`src/daecore/archon/forget.py`) — `ForgetScheduler` layering orchestration over the underlying forget primitive: 24h delay scheduler (`tick(now)`); 30d recovery window with aging-snapshot detection; keychain re-auth gate for `--all` scope; `enqueue_autonomous(...)` for Archon-triggered forgets (cross-project leak detection).
- **Autogenous Performance Tuning** (`src/daecore/archon/tuning.py`) — `APTAnalyzer` with six initial F-perf-* remediations: `latency_p95_drift` / `recall_at_k_drift` / `storage_growth_drift` / `tier_transition_thrash` / `rfdp_signal_drop` / `cfgt_potential_deficit`. Per-axis bounded-adjustment caps (fence: 30%, hysteresis: 100%, threshold: 50%); 14 hard invariants enforced; cross-category cascading capped at ≤2 per cycle; `CfgtPotentialAccount` per-project balance accounting (amortized CFGT).
- **Three-state doctor surface** (`src/daecore/doctor/three_state.py`) — `partition_findings → ThreeStateView` partitions into BREACH SIGNAL / INTERNAL Archon handling / ESCALATION upstream-patch / ESCALATION operator-hardware; `render_three_state` honors healthy-silent invariant; operator-editable handoff-prompt templates at `setup/templates/handoff_templates.yaml`.
- **Verify CLI verbs** (`src/daecore/cli/verify_commands.py`) — `daecore verify-chain`, `daecore verify-inclusion --decision-id <id>`, `daecore verify-checkpoint [--against <anchor>]`, `daecore anchor export --to file|usb|gpg --output <path>`.
- **Archon CLI verbs** (`src/daecore/cli/archon_commands.py`) — `daecore archon log`, `daecore breach status`, `daecore breach acknowledge` (gated), `daecore feedback submit`, `daecore feedback list`.
- **Archon-fault-injection corpus** (`tests/eval/corpus/archon_fault_injection/traces.jsonl` + `src/daecore/eval/archon_corpus.py`) — 50 operator-labeled traces across 9 categories with a replay harness that walks each trace through the production primitives and asserts the terminal state.

#### Changed

- **`SqlcipherBackend.append_archon_per_project`** extended to accept chain-correlation kwargs (`decision_id`, `severity`, `correlation_id`, `causality_parent_event_id`, `trigger_event_ids`, `prev_hash`, `row_hash`); the new fields stamp under the `_archon_meta` namespace inside the payload — no schema migration required.

#### Tests

- 171 new tests across 14 test files: `tests/storage/test_meta_store.py` (9), `tests/archon/test_bus.py` (11), `tests/archon/test_decisions.py` (10), `tests/archon/test_chain.py` (10), `tests/archon/test_breach.py` (12), `tests/archon/test_transparency.py` (14), `tests/archon/test_repair.py` (17), `tests/archon/test_reconcilers.py` (25), `tests/archon/test_feedback.py` (8), `tests/archon/test_forget.py` (16), `tests/archon/test_tuning.py` (8), `tests/cli/test_verify_commands.py` (8), `tests/cli/test_archon_commands.py` (7), `tests/doctor/test_three_state.py` (9), `tests/eval/test_archon_fault_injection.py` (5); `tests/memory/test_sqlcipher_backend.py` (+1 for `_archon_meta` stamping).

### Encrypted storage reliability hardening (2026-05-27)

Follow-up review hardened the encrypted-storage operator contract, daemon replacement path, and diagnostic payloads. Final source-tree sweep: **2353 passed, 10 skipped, 5 warnings, 26 subtests passed**; `ruff check src tests` clean; `daecore doctor` exits 0 on a synthetic encrypted home with all six F-encstore-* signals OK.

#### Added

- **`DoctorFinding` frozen dataclass + `EncStoreFailure` structured payload** (`src/daecore/doctor/signals.py`). Replaces the historical `tuple[str, str, str]` return form across all 41 `_check_*` functions. The optional `payload` field carries structured data (`failure_mode`, `project_id`, `detail`, `affected_projects`) so automation can consume drift signals without parsing English messages. 22 test files migrated to attribute access; new `tests/doctor/test_finding_shape.py` pins the contract (immutability, tuple-iteration rejection, `dataclasses.asdict` round-trip, JSON-serializable `report()` output, payload omission when None).
- **`MemoryEventType.MIGRATION_TO_ENCRYPTED_SUCCEEDED` / `MIGRATION_TO_ENCRYPTED_FAILED`** enum members in `src/daecore/memory/schema.py`. First-class typed members for migration outcomes so diagnostics can match on `event_type` without inspecting `metadata['migration_kind']`. The legacy `migration_kind` metadata key is preserved as backward compatibility for any on-disk events written by the original 2026-05-27 build.
- **`SqlcipherBackend.append_archon_per_project` + `read_archon_per_project`** methods wire the previously orphaned `archon_per_project` table DDL. The table is reserved for future per-project audit supplements; v1 has no other writer.
- **Portable import sovereignty gate.** `daecore import --format portable` now requires a TTY plus the confirmation sentence `I understand this import will overwrite local memory and re-encrypt foreign content under my master key`, or an explicit `--non-interactive --confirm-decrypt-import` flag pair. Mirrors the export-side gate; closes a sovereignty hole where CI could silently re-encrypt foreign archive content under the local master key.

#### Changed

- **Multi-project auto-route now raises** instead of alphabetically picking the first `<home>/projects/<id>/store.enc`. `_resolve_project_dir_for_auto_route` resolves an explicit project id via `config.project_id` → `DAECORE_PROJECT_ID` env → exactly-one auto-detect; ambiguous routes raise `EcsRequiredButUnavailableError` with a clear remediation hint. This prevents encrypted-memory writes from binding silently to the wrong project.
- **Backup contract reframed as semantic equivalence, not byte identity.** `backup_encrypted_store` keeps the `wal_checkpoint(TRUNCATE)` + `shutil.copy2` flow but the docstring + tests now assert decrypt-equivalent row sets across `records`, `events`, `edges`, `bindings`, `conversations`. The race window between checkpoint and copy is documented: a concurrent writer can leave the encrypted byte sequences divergent while both stores still decrypt to valid SQLCipher contents. `_assert_decrypted_equivalent` test helper added; `test_backup_produces_encrypted_copy` renamed `test_backup_produces_decrypt_equivalent_copy`.
- **Doctor F-encstore-* check naming aligned with the failure-mode catalog.** `_check_project_key_corrupt` → `_check_project_key_decrypt_fail`; remediation registry key updated; tests updated. APT catalog-matching by name now resolves.
- **`daecore doctor --json` output may include an optional `payload` dict** on findings (e.g. `EncStoreFailure` on F-encstore-* checks); the key is omitted when `None`. Additive change — existing JSON consumers see the same fields they did before plus an optional new key. Schema-strict consumers should accept the unknown key.
- **`_check_setup_schema_version` is ECS-aware.** When `<home>/.daecore_ecs_enabled` is present, the check probes `encrypted_schema_version` from every project's `daecore_meta` table via keystore-resolved keys; drift surfaces as WARN with structured `EncStoreFailure(failure_mode='ecs_schema_version_drift', affected_projects=...)` payload. SKIP on weaker-tier keystore verdict preserves the healthy-silent invariant.
- **`_check_setup_schema_version`'s JSONL branch still fires on mixed-state homes** where ECS markers and `records.jsonl` both exist.
- **Migration events stamp `metadata['project_id']`** directly so doctor's `_check_migration_verify_fail` derives the real project from the event payload, not from filesystem path inference (the prior code reported `"memory"` for every plaintext-events-jsonl failure regardless of which project failed).

#### Fixed

- **`_check_page_checksum_mismatch` no longer false-BREACHes on transient keystore weakness.** A Touch ID lockout or libsecret hiccup previously fell through to MACHINE_DERIVED → wrong-tier project key → `open_encrypted_db` raise → FAIL "BREACH". The check now returns SKIP on weaker-tier verdicts and distinguishes `page_checksum_probe_failed_transient` (database locked, file moved out from under the daemon, generic SQLite error) from `page_checksum_mismatch` (HMAC / cipher_integrity_check / file-is-not-a-database) via message-text classification on the wrapped `EncryptedDbUnavailable` exception. Automated remediation no longer triggers on a healthy store after a benign keychain hiccup.
- **SQLCipher SELECT overhead test methodology** (`tests/storage/test_sqlcipher_overhead.py`). Root cause was small-sample p95 instability on sub-millisecond Windows timings; the same workload swings 0.78x-1.62x run-to-run due to OS scheduler quantum (~0.5-1 ms). Median-of-3 paired runs (mirrors the existing INSERT test methodology) stabilizes the measurement; bound stays at 1.15x.
- **`_check_project_key_decrypt_fail` accepts optional `config`** so the check resolves `home_root` from `config.memory_root.parent` when available, matching the abstraction `_load_ecs_marker_and_resolve_key` uses in `store.py`. Test fixtures pass synthetic `SimpleNamespace(memory_root=...)` configs without touching the operator's live `~/.daecore`.
- **`_safe_extract` lexically rejects backslash + `..` traversal in tar member names** before `Path.resolve()`. Substring scan on raw `member.name` (cross-platform — backslash is a literal filename character on POSIX, so a `Path.parts`-only check would miss the vector on Linux/macOS).
- **`_recent_events` honors `max_bytes` parity arg in the SQLCipher backend.** Previous code silently ignored the intake-pressure heuristic that JsonlBackend honors. It now walks rows newest-first, accumulates `LENGTH(payload)`, stops at threshold, and falls back to row-count limit when `max_bytes=None`.
- **`encrypted_schema.py` writes the schema-version stamp via `INSERT OR IGNORE`** instead of `ON CONFLICT DO UPDATE`. The previous form silently downgraded an existing higher-version stamp when an older runtime opened the store. Forward-compat detection now preserved.
- **WAL-scan failure in `recall_memory` logs at DEBUG** instead of bare `except Exception: pass`. Failures now surface in `mcp_events.jsonl` for operator audit review. The audit-log silent-swallow in `recall.py:213` is unchanged by design: audit emission must never break recall.

#### Tests

- **+37 net tests across 7 test files**, plus 22 doctor test files migrated to attribute access. 41 `_check_*` functions migrated; 163 tuple returns rewritten. Final sweep: **2353 passed / 0 failed / 10 skipped / 26 subtests passed in 197.80s**.

### Changed

- **SQLCipher driver promoted to a base runtime dependency.** The
  `[sqlcipher]` extra is retired; `sqlcipher3>=0.6.2` now ships with
  every default install so the migrate verb, backup, and portable
  export/import paths are always reachable without an extras dance.
  README's at-rest-encryption section was tightened to match shipped
  reality: encryption is bundled in the default install and fresh loaded
  configs default to encrypted storage; existing plaintext homes migrate
  explicitly via `daecore migrate-to-encrypted`.

### Fixed

- **`doctor --fix` now replaces stale daemon listeners instead of masking
  them with a host-align marker.** `daemon-health` remains WARN while a
  live daemon's `/health.runtime_fingerprint` differs from the current
  runtime, even when a fresh host-align marker exists. The auto
  remediation now resolves the owning localhost port PID, terminates the
  stale listener, then refreshes host alignment state so the next MCP
  attach starts against the current install. If the listener cannot be
  mapped to a PID, remediation returns `prompt-required` instead of
  reporting a false fix.
- **`doctor` memory-store counts now support SQLCipher-backed stores.**
  After `migrate-to-encrypted`, doctor reads records, events, and edges
  through the active `MemoryStore` backend instead of counting absent
  JSONL compatibility stubs, so encrypted homes no longer report
  `0 records, 0 events, 0 edges`.
- **Migration rollback restores moved plaintext on a late failure.**
  When `_encrypt_archon` or `_emit_migration_event` raised AFTER the
  verify-pass branch had already moved plaintext into
  `.migrated_plaintext/`, the previous code unlinked `store.enc`
  without restoring the moved files or writing the marker — the next
  bare `MemoryStore(config)` opened an empty JSONL backend and the
  operator saw their memory as lost. The `except` branch now invokes
  `_restore_plaintext_after_failure(memory_dir, home)`, which moves
  every entry in `.migrated_plaintext/` back into `memory_dir`,
  restores `archon.jsonl` from the rollback subdir if
  `_encrypt_archon` reached the move step, unlinks `archon.jsonl.enc`
  if it was written, and tears down the rollback subdir when empty.
  Surfaces the rollback scope in the error message so operators know
  which files were restored. If the rollback itself fails, both errors
  are surfaced together with a pointer to `.migrated_plaintext/` for
  manual restoration.

### Tests

- **Sovereignty and rollback contract regression tests added.** Four
  new tests in `tests/cli/test_migrate_export_roundtrip.py` pin the
  invariants the fixes above restore: migrate rollback on a fallible
  step, import marker write, export discriminator on marker presence,
  and `_safe_extract` link rejection.

### Security

- **Portable import now writes the ECS marker.** `_cmd_import_encrypted`
  invokes `_write_marker(daecore_home)` after `_restore_projects`
  succeeds. Without this step the imported `store.enc` files existed
  but were invisible to subsequent bare `MemoryStore(config)` calls —
  auto-routing only consults the marker, so new writes would land in
  plaintext `records.jsonl` beside an orphaned encrypted store
  (split-state).
- **Export and import discriminate on home state, not just the config
  flag.** `cmd_export` and `cmd_import` now branch through
  `_ecs_active(daecore_home, config)`, which returns True when the
  marker is present, when any `<home>/projects/<id>/store.enc` exists,
  or when `encryption_enabled(config)` reports explicit opt-in.
  Previously a migrated home with the default config (the migrate verb
  writes the marker but never flips the config flag) took the plaintext
  export branch, which then called `MemoryStore(config)` and
  auto-routed to SQLCipher under the marker — the sovereignty gate
  (TTY check, keychain re-auth, confirmation sentence) was bypassed
  and decrypted records were written into the archive.
- **`_safe_extract` rejects link, device, and fifo tar members in
  addition to path traversal.** A symlink whose name was inside the
  staging directory could still point at an absolute path outside it;
  a subsequent member could then be extracted through the link before
  checksum validation. Two defense layers: (1) the pre-walk now refuses
  `member.islnk() / issym() / isdev() / ischr() / isblk() / isfifo()`
  with a clear `PortableImportError`; (2) `tar.extraction_filter` is
  set to `tarfile.data_filter` (Python 3.12+) so the tar library
  itself rejects the same surface.

### Added

- **Encrypted Canonical Storage — shipped (2026-05-27).**
  Per-project SQLCipher `store.enc` becomes the at-rest default for memory
  content; plaintext-JSONL stops being the canonical substrate. Master key
  resolves via OS keychain (Windows DPAPI shipped; Linux TPM2 + macOS
  Secure Enclave scaffolds present, real hardware backends deferred until
  demand surfaces); per-project keys derived deterministically via
  HKDF-SHA256 with `info='daecore-ecs-project-key-v1'`; cached in process
  memory only, never written to disk. New surfaces:
  `storage/encrypted.py` (`open_encrypted_db`, `verify_page_integrity`,
  `rekey`, `EncryptedDbUnavailable`); `storage/encrypted_schema.py`
  (canonical table DDL); `memory/sqlcipher_backend.py` (peer to the
  existing JSONL backend with identical public API); master-key bootstrap
  at daemon start; `forget.py` manifest reports backend-of-origin so
  recovery tooling can route correctly.
  Operator-facing verbs: `daecore migrate-to-encrypted` runs dry-run by
  default; `--no-dry-run` mutates and preserves plaintext under
  `.migrated_plaintext/` for seven days; `--confirm-cleanup` is a
  separate invocation that refuses inside the preservation window;
  `--force-virtualized-fs` overrides the virtualized-filesystem refusal.
  Successful migration writes a `.daecore_ecs_enabled` marker; the marker
  is what tells `MemoryStore.__init__` to auto-route subsequent
  constructions through the SQLCipher backend without modifying any of
  the 25+ existing bare `MemoryStore(config)` call sites.
  `daecore export --format portable <path>` produces a decrypted
  inspectable archive (tar.gz with per-project JSONL + manifest +
  CHECKSUMS.sha256); requires a TTY or the
  `--non-interactive --confirm-decrypt-export` flag-pair; always
  re-authenticates via a fresh keychain `resolve_key` call instead of
  reusing the daemon's in-memory key; prompts for an explicit confirmation
  sentence; `--exclude-conversations` omits conversational records;
  sanitization audit vault and recovery snapshots never appear in the
  archive. `daecore import --format portable <path>` validates the
  manifest and checksums, refuses non-empty destinations without
  `--force`, and re-encrypts every record under the destination home's
  master key.
  `backup_encrypted_store` and `restore_encrypted_store` produce
  binary-equivalent same-host encrypted copies via `shutil.copy2` after
  `PRAGMA wal_checkpoint(TRUNCATE)`. (The intended SQLCipher
  `sqlcipher_export()` API rotates the page-1 initialization vector on
  every backup, so byte-for-byte equivalence is impossible through that
  path; file copy after WAL checkpoint preserves the encrypted bytes and
  WAL safety.) Atomic via `.partial` → `os.replace`; post-copy
  integrity probed with `verify_page_integrity`.
  Six new doctor signals surface encrypted-storage health:
  `keychain-unreachable-at-startup`, `project-key-corrupt`,
  `page-checksum-mismatch`, `tpm-unavailable-after-opt-in`,
  `machine-derived-tier-refused`, `migration-verify-fail`. The failure
  mode catalog gains nine `F-encstore-*` entries covering the surfaces
  above plus operator-error refusals (export without TTY, import into
  non-empty without force, backup during active write).
  **Cross-component integration patches.** Review of the encrypted-storage
  contracts surfaced three integration gaps that narrower tests had not
  exercised; all three are patched and re-verified:
  the HKDF salt convention for per-project key derivation converges on
  the bare project directory name across every call site (migration verb,
  auto-route gate, export, import, doctor) — previously some sites used
  the absolute memory directory path and others the project id, so an
  end-to-end migrate-then-export failed with a SQLCipher HMAC check
  error; the auto-route helper in `memory/store.py` now raises a
  dedicated `EcsRequiredButUnavailableError` when the per-home marker
  is present but the keychain is unreachable (instead of silently
  falling back to the plaintext JSONL backend, which would have split
  writes across encrypted and plaintext stores); the archon-log Fernet
  derivation in the migrate verb now uses the same HKDF-based scheme as
  the export-side decrypt (`salt='daecore-archon-fernet-salt-v1'`,
  `info='daecore-archon-fernet-key-v1'`), restoring cross-side
  symmetry. Migration also moves the encrypted store layout to
  `<home>/projects/<id>/store.enc` (multi-project canonical) from the
  prior `<home>/memory/store.enc` single-store form. Five new
  integration tests at `tests/cli/test_migrate_export_roundtrip.py`
  exercise the CLI migrate → export → import round-trip end-to-end,
  cross-key re-encryption (K_A export → K_B import → only K_B opens),
  archon encrypt/decrypt symmetry, and the auto-route fail-closed
  branches.
  The auto-route helper now requires an explicit `project_id` when more
  than one encrypted project store exists under `<home>/projects/`, avoiding
  accidental writes to the wrong store.
  **Early prerelease installs at `<home>/memory/store.enc` are no longer
  auto-surfaced** by the export-enumeration helper; operators with such
  homes rerun `daecore migrate-to-encrypted` to land their store at the
  multi-project layout. This one-way break is limited to prerelease
  encrypted-store layouts.

- **Stabilization closeout (2026-05-26).**
  Post-implementation review after the initial stabilization pass surfaced
  gaps across six themed remediation areas; this pass closes them.
  Operational verbs: the real `daecore relocate-home` verb now executes
  daemon-stop, backup, env-hint output, and daemon-restart (previously
  was a CLI skeleton); `hosts align` gained a daemon-restart probe;
  daemon-health auto-clear remediation tier wired; `tests/doctor/test_split_scope.py`
  added for dispatcher-resolution refinement.
  Crypto pre-requisites: Windows DPAPI TPM wire-up fully implemented;
  Linux/macOS TPM backends ship as stable-contract scaffolds with
  OS-keychain real-bytes round-trip tests via `fake-keyring` fixture
  (underlying kernel calls — macOS Secure Enclave, Linux `tpm2-pytss`
  — deferred until operator demand surfaces on non-Windows hardware;
  contract stable); `keyring>=24.0` added to required dependencies;
  encrypted-storage retrofit decided as operator-controlled migration
  via `daecore migrate-to-encrypted`, with no automatic retrofit of
  existing plaintext stores.
  Adaptive retrieval: `AdaptiveTopKPolicy` wired end-to-end into
  `searcher.py`; spreading-activation 1-hop cap enforced via
  `original_sources` frozenset; `daecore demo` runs a substantive
  30-record exercise across 7 subsystems.
  Methodology: counterfactual randomization fixed (arm-assignment flip,
  not label-swap); paired-bootstrap CI hook wired; `methodology.md`
  expanded with Pearl/do-calculus heritage note.
  Observability: `archon` and `adoption_ledger` LogSchemas declare
  `correlation_id` and `causality_parent_event_id`; persistent-MCP-session
  limitation noted in the shadow-replay planning notes;
  refuted-no-silent-emission test now exercises the actual loader path.

- **Operational debt-clearance foundations (2026-05-26).**
  Added launcher overall spawn budgets, MCP host alignment checks,
  `daecore relocate-home`, sandboxed `daecore demo` scaffolding, memory
  provenance explain payloads, adaptive top-k policy primitives, opt-in
  generated-memory spreading activation, session token-budget and session
  continuation MCP stubs, counterfactual eval scaffolds, LoCoMo /
  LongMemEval harness loaders, SemConv correlation fields, and the
  bi-temporal skew reconciler stub. Encrypt-at-rest key resolution now
  refuses the machine-derived fallback by default when encryption is
  enabled unless `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1` is set for local
  development.

- **Security crypto closeout (encrypted-storage pre-requisites).**
  Windows DPAPI-backed sealed-storage backend (`tpm_windows.py`) now
  resolves a 32-byte sealed master key via `CryptProtectData` /
  `CryptUnprotectData`, persisted to
  `~/.daecore/.keystore/tpm-windows.sealed` with atomic-replace writes
  and 0600 mode bits. `KeystoreBackend.TPM` is operational on Windows
  hosts where `pywin32` is present. Linux TPM2 (`tpm2-pytss`) and
  macOS Secure Enclave (`Security.framework`) backends remain stable-
  contract scaffolds; real impl deferred to the encrypted-canonical-storage
  release. Keychain + sqlcipher_keystore exception narrowing replaces
  bare `except Exception:` with `(ImportError, OSError, ValueError,
  RuntimeError)` and emits WARN-level logs on each fall-through so
  operators can see which keystore tier was skipped. Test surface
  upgraded from `hasattr` smoke checks to real round-trip coverage
  against an in-memory fake keyring and a DPAPI sealed-file fixture
  redirected under `tmp_path`.

- **Encrypted-storage retrofit decision recorded.**
  Encrypted canonical storage ships its own `daecore migrate-to-encrypted`
  flow for pre-encryption multi-axis-schema plaintext records; no automatic
  retrofit is performed. Operators retain agency over when the migration
  happens; pre-encryption records persist as readable plaintext until the
  operator invokes the migration verb. The migration flow consolidates
  schema-upgrade + encryption-enable into one operator surface.

- **Event semantic conventions (2026-05-26).**
  Daecore now has a central event-name registry and lightweight payload
  schemas for `mcp_events.jsonl`, `daemon_events.jsonl`,
  `reindex_events.jsonl`, `queries.jsonl`, `archon.jsonl`, and
  `adoption-ledger.jsonl`. Runtime writers validate known Daecore logs
  before appending and drop unknown event names. The new
  `daecore verify-events [--home PATH] [--format markdown|json]` command
  scans existing local logs and exits non-zero on unknown names, malformed
  JSON, or missing required fields; CI now runs it against a checked valid
  fixture.

- **Multi-axis record schema upgrade (2026-05-26).**
  Records now carry a composite epistemic axis (`content_type`,
  `epistemic_class`, `lifecycle_state`, `validation_status`,
  `action_vector`), spatial anchors (`zone`, `code_anchors`), bi-temporal
  validity (`valid_at`, `invalid_at`, `observed_at`, `superseded_at`), and
  a `memory_kind` axis (episodic / semantic / procedural).
  `MEMORY_SCHEMA_VERSION` is bumped 1 -> 2 with backwards-compatible
  flat-field extension to `MemoryRecord`. `MemoryRecord.from_dict`
  backfills schema-v2 defaults for legacy v1 records via the provenance
  -> epistemic_class derivation cascade; reads remain back-compatible.
  Writes always emit v2. `Engine.remember()` populates `content_type` /
  `action_vector` / `memory_kind` defaults from coordinate maps at write
  time, enforces monotonic `observed_at` per daemon install, and calls
  `validate_record` before persistence. The `ContentType` enum includes
  `synthesis` (preserves the existing `TYPE_TO_TIER_DEFAULT['synthesis']`
  contract for synthesis records).
  A new `daecore migrate schema-v2` one-shot idempotent backfill verb
  rewrites an existing `records.jsonl` atomically through a `.v2tmp`
  sidecar; re-running on a v2 corpus reports `migrated=0 already_v2=N`
  while still normalizing each row through the v2 schema reader/writer,
  and failure paths leave the original untouched. Future schema versions
  are rejected instead of being silently passed through. Record identity is
  preserved because `memory_id(content, tier, scope)` is content-derived
  and version-independent. Legacy records carrying the removed
  `epistemic_class = refuted` value re-route to
  `lifecycle_state = refuted` + `epistemic_class = imported` (fallback
  when the prior class is not recoverable from the evidence_refs chain).
  A new `bi_temporal_skew_detected` doctor signal surfaces when a
  record's source-provided `valid_at` predates the local `observed_at`,
  indicating cross-machine restore; operator review is recommended.
  `derive_zone(code_anchors)` auto-derives a hierarchical dotted zone
  string from code-anchor file paths, and `validate_record(rec)` performs
  cross-field schema validation with `RecordValidationError`.

  Migration notes: run `daecore migrate schema-v2 --home <path>` to
  upgrade an existing v1 `records.jsonl` in place. The migrate verb is
  idempotent and atomic via the `.v2tmp` sidecar.

- **Shadow-replay corpus and local real-session measurement (2026-05-26).**
  Shadow replay now has a 200-trace operator-labeled authored corpus, v0 trace
  schema, label taxonomy, in-process replay harness, real-daemon smoke path,
  scale coverage profile, corpus stats, markdown/JSON reports, and the
  `curator_dup` / `advisory_arr` no-op baseline metrics with CI-aware gate
  status. Local-session import is available through `capture`; rolling
  seven-day local measurement is available through `capture-rolling`; and
  `compare-real` validates local captured sets, ranks review candidates,
  and emits metric deltas only after operator labels make the local set
  metric-grade. Real-session traces and reports stay gitignored.

- **Operational verification fixes (2026-05-24).**
  Installed-runtime verification surfaced three hardening fixes. Parallel
  MCP launchers that lose the spawn lock now wait for the winning launcher
  to bind the daemon before failing, preserving the no in-process fallback
  invariant without making concurrent starts flaky. Windows venv daemons now
  launch the base `pythonw.exe` with `__PYVENV_LAUNCHER__`, avoiding the
  venv redirector stub so process/listener checks see exactly one daemon.
  `recall_memory` and `prepare_agent_context` now honor strict generated
  memory scope by default, while explicit `scope=` remains available for
  intentional cross-workspace recall. Pending App-WAL memory rows now render
  their content in immediate `recall_memory` results instead of showing empty
  excerpts before the drainer persists them. Windows setup now renders
  `pythonw.exe` for MCP stdio host commands when available, preventing
  Claude/Codex/Cursor from opening a visible console window for the
  long-lived bridge process.

- **Native memory import + sync (2026-05-23).**
  `daecore install` now discovers dedicated Claude Code and Codex native
  memory directories, shows the detected sources, and imports consented
  files into Daecore generated memory with unified
  `_daecore_provenance` metadata. Claude imports are consented per project;
  Codex imports are user-wide. The importer skips `MEMORY.md`,
  rollout summaries, skills, extensions, binary files, unknown filenames,
  and files over 200 KB. Imported files are normalized through the universal
  parser into generated-memory chunks with parser/chunk metadata; records use
  the native-import type mapping, carry source-path/content-hash metadata, are
  constrained to generated-memory tier budgets before storage, pass through
  the Layer 4 scanner, and are flagged rather than quarantined when scanner
  patterns match. Claude imports
  discovered during install use the current project root as their exact
  Daecore scope and repair prior lossy decoded-scope imports by source path
  instead of duplicating them. Native imports land in the generated-memory
  store; they are not embedded into the SQLite corpus index during import.
  `daecore memory sync-native` resynchronizes consented sources, archives
  records for deleted native files/chunks, hard-prunes those archives after
  three days, and can consent newly detected sources with `--confirm-detected`.
  If the native file/chunk reappears before pruning, the generated-memory
  record is restored to active state instead of staying archived. When live
  reindex is enabled, the daemon watches consented native-memory directories
  and runs the same sync at startup, on file changes, and daily for retention
  pruning. `--confirm-detected` is available for
  non-interactive install acceptance; CI `--yes` runs do not accept newly
  detected external memory without it. Import tombstones at
  `~/.daecore/import_tombstones.jsonl` are now consulted so decayed/dropped
  identical content is not resurrected.

- **Trigger-noise reduction (2026-05-23).**
  The Claude prompt reflex hook now separates `research` from `planning`
  and suppresses research-only prompts unless at least two risk domains
  match. Actionable prompts and planning prompts still fire; single-domain
  research prompts such as high-level schema explanations stay quiet.

- **SQLCipher compatibility spike (2026-05-23).**
  Added `scripts/sqlcipher_spike.py`, which produces a structured JSON
  result for the `sqlite-vec + WAL + SQLCipher` stack. The first local
  run surfaced a missing SQLCipher DB-API driver; after installing
  `sqlcipher3==0.6.2`, the spike passed with WAL mode, `sqlite-vec`,
  encrypted reopen, concurrent read, vector match, and backup reopen/read
  verification all green. The `sqlcipher` optional extra now declares this
  driver path for the encrypted-storage implementation slice.

- **Rich-install parity (2026-05-23).**
  Claude Code setup now installs the daemon-backed prompt reflex hook,
  per-session dedup cache, local reflex telemetry, and SessionStart daemon
  auto-spawn hook from the Daecore package template. Fresh
  `daecore install --host detected --yes` runs now get rich prompt-time context injection
  instead of only the lightweight hint path, and Claude setup is enabled
  even in projects with no pre-existing `.claude/` directory. The install
  plan also merges the Daecore primer into `~/.claude/CLAUDE.md` so the
  Claude instruction layer lands with the hook layer. `DAECORE_REFLEX`
  and `DAECORE_OUTBOX` are independent: operators can silence prompt
  injection without disabling failed-write outbox recovery. User-scope
  daemon auto-spawn resolves the active workspace's `daecore.toml` at
  runtime instead of pinning the first project that installed the global
  hook.

- **Hook operability (2026-05-23).**
  Claude Code SessionStart banners honor `DAECORE_BANNER=0` as the
  public opt-out. Reflex chunk rendering now returns no output for
  zero-hit/empty filtered results, preventing noisy `0 hits` banners.

- **Consumer auto-repair hardening (2026-05-23).**
  The project-scope auto-repair path now removes legacy unowned
  Claude settings entries that point at just-deleted project-scope
  Daecore hooks, not only entries carrying `_daecore_owned`. The
  auto-repair matcher compares resolved project hook paths instead of
  broad filename substrings, so unrelated adopter hooks with the same
  basename are preserved. The auto-repair dry-run path now reports planned
  removals without deleting files or scrubbing settings.

- **CLI visibility policy (2026-05-23).**
  `daecore maintain` is formally retained as a hidden dev-only
  diagnostics verb for v1, callable by name and visible with
  `DAECORE_SHOW_DEV=1`. The `daecore memory` subcommand cluster now has
  explicit visibility classes: operator verbs remain in default help,
  while eval/curation/training verbs are hidden from default memory help
  and revealed by `DAECORE_SHOW_DEV=1`.

- **Onboarding guardrails (2026-05-22).**
  Default top-level help now shows the public command surface while
  keeping developer/diagnostic verbs callable by name behind
  `DAECORE_SHOW_DEV=1`. The package now declares Rich as a base
  dependency for human-facing CLI screens, and `scripts/doc_lint.py`
  catches retired decision labels, stale brand/model names, leaked
  template placeholders, and code-token punctuation drift in active
  source/docs. The canonical source-path allowlist now ships as
  package data (`daecore.setup/canonical_source_paths.json`) and the
  onboarding sparse/adopt heuristic reads it through the package
  resource loader. `daecore install` now also refuses `DAECORE_HOME`
  paths under known virtualized filesystems (OneDrive, Dropbox, Google
  Drive) unless `--force-virtualized-fs` is passed; forced installs
  write a persistent `fs_virtualization_acknowledged` doctor warning.

- **Release-distribution checks (2026-05-22).**
  `scripts/build_release.py` now verifies the built wheel contains the
  Console SPA, setup templates, canonical source-path JSON, and packaged
  MCP launcher before declaring the release artifact ready. The release
  builder also runs the wheel artifact-residue scanner so stale
  pre-rebrand identifiers cannot be pulled into a distribution unnoticed.
  README, `LIMITATIONS.md`, and the `daecore install` banner now disclose
  that v1 defaults to English-focused embedding/reranking models.

- **Portable generated-memory export/import (2026-05-22).**
  `daecore export --format portable <archive>` now writes record-only
  generated-memory JSONL with local absolute paths tokenized for
  cross-machine restore. `daecore import <archive>` restores records,
  refuses to replace non-empty memory or a pending App-WAL write queue
  without `--force`, clears stale events/edges/App-WAL files on forced
  replacement, and runs a full `daecore refresh`.

- **Full same-host backup/restore (2026-05-22).**
  `daecore backup <path>` now creates a WAL-safe backup directory using
  SQLite's online backup API for the index, a memory-store lock for
  generated-memory JSONL, and app-WAL/tombstone snapshots for
  acknowledged writes not yet drained to JSONL. `daecore restore <path>`
  restores the index, memory store, and app-WAL with rollback to the
  original destination files if any restore step fails, refuses to replace
  non-empty memory without `--force`, clears stale sidecars on forced
  replacement, and requires explicit key-migration confirmation for a full
  backup created on another machine.

- **Operator memory inspection (2026-05-22).**
  `daecore inspect record <memory_id>` now displays a generated-memory
  record, metadata, linked records, coactivation edges, and lifecycle
  events, with `--format json` for machine-readable output. The shortcut
  `daecore inspect <memory_id>` is accepted. Every inspection appends an
  `inspect_invoked` audit event under the Daecore home; the command
  remains CLI-only and is not exposed through MCP.

- **Recoverable generated-memory forget (2026-05-22).**
  `daecore forget --scope <scope>`, `daecore forget --before <date>`,
  and `daecore forget --all` now schedule generated-memory deletion
  after exact typed confirmation and a 24-hour delay. `daecore forget
  --status` lists pending operations, `--cancel <forget_id>` aborts
  during the delay window, and `daecore recover --from <snapshot>`
  restores an executed pre-forget snapshot within the recovery window.
  Executed forgets journal an `executing` state before deletion, create
  snapshots under `~/.daecore/quarantine/`, remove selected records and
  related graph edges, resume interrupted executions idempotently, and
  write `forget_*` audit events under the Daecore home.

- **Incremental CLI refresh (2026-05-22).**
  `daecore refresh --incremental` now applies source-file deltas against
  the existing SQLite index. It reuses the live delta indexer for changed
  and newly discovered source files, removes rows for deleted source files,
  records `last_index_duration_ms`, and falls back to a normal full
  rebuild when the index is missing, unreadable, schema-stale, embedder-
  mismatched, or built under a different config hash. Default
  `daecore refresh` remains the correctness-first full rebuild with
  content-hash embedding reuse.

- **Runtime wiring hardening (2026-05-22).**
  Auto-update checks are now scheduler-driven only when explicitly
  enabled, MCP tool handlers enforce the per-client per-tool rate
  limiter, and doctor surfaces sustained rate-limit anomalies. The MCP
  launcher now treats `runtime/current` as the expected daemon runtime
  after side-by-side upgrades, so older daemons are not trusted after a
  runtime flip. Daemon pidfiles and `/health` also carry an installed
  package runtime fingerprint, letting launchers and `doctor` detect a
  same-version reinstall and replace the stale daemon on the next MCP
  attach.

- **Native MCP tool timeouts and connection telemetry (2026-05-22).**
  MCP tool handlers now enforce a Daecore-owned per-call timeout
  (`[mcp].tool_timeout_sec` / `DAECORE_MCP_TOOL_TIMEOUT_SEC`, default
  25s) so hosts without native tool deadlines receive a structured MCP
  error instead of hanging indefinitely. Launcher proxy sessions now
  record connection open/close/failure events in
  `~/.daecore/mcp_events.jsonl` and best-effort active/recent state in
  `~/.daecore/mcp_connections.json`.

- **Accelerator diagnostics and remediation (2026-05-22).**
  `doctor`, `install`, and `refresh` now detect GPU-capable machines
  running a CPU-only ONNX Runtime and surface the exact remediation
  before a cold rebuild silently falls back to CPU. `daecore install`
  now prompts before the refresh step (or auto-applies under `--yes`),
  installs the metadata-safe accelerated runtime layout, and restarts
  itself before indexing so the fresh ONNX provider is loaded. `doctor
  --fix --yes` exposes the same remediation for existing installs.

- **MCP setup no longer shadows project model config (2026-05-22).**
  Generated Codex, Claude Code, and Cursor MCP configs now pass only
  `DAECORE_CONFIG`, `DAECORE_DAEMON_PORT`, and spawn-timeout wiring by
  default. They no longer bake `DAECORE_EMBED_MODEL` or reranker env
  overrides, so `daecore.toml` remains the source of truth for model
  selection and shared indexes are not rebuilt under a stale model.

- **Index-duration telemetry in health (2026-05-22).**
  Successful full index builds now persist `last_index_duration_ms` in
  the SQLite metadata table. MCP `health`, CLI `stats`, and the
  read-only `daecore://index/stats` resource surface that value so slow
  rebuilds are visible after the fact.

- **Live status observability parity (2026-05-22).**
  `daecore status --live` now consumes daemon `/health`,
  `mcp_connections.json`, and recent MCP/daemon/reindex event summaries.
  The live view includes runtime fingerprint, in-flight request count,
  drain state, connected MCP clients, last index duration, and the last
  auto-update/check signal while still falling back to disk snapshots
  when the daemon is unreachable.

### Changed

- **Human-readable duration labels (2026-05-22).**
  CLI, MCP, live-status, and Console duration displays now show both
  milliseconds and a two-decimal seconds equivalent, for example
  `1234 ms (1.23s)`.

- **Auto-update is pre-release opt-in (2026-05-22).**
  `DAECORE_AUTO_UPDATE` and `[update].auto` now default to disabled.
  Daecore performs no PyPI polling or side-by-side install work unless
  the operator explicitly opts in with a truthy env var or config value.

- **Doctor remediation contract is explicit for every check (2026-05-22).**
  Every registered doctor row now has either a concrete `doctor --fix`
  remediation or an explicit unfixable/operator-action rationale. Tests
  fail if a future doctor check is added without that contract, and
  fixable setup remediations are pinned to sentinel-scoped setup engines.

### Fixed

- **MCP runtime isolation hardening (2026-05-21).**
  Setup-generated Codex, Claude Code, and Cursor MCP configs now call
  the installed launcher module (`python -m daecore.scripts.mcp_launcher`)
  instead of baking a source-checkout script path into host config.
  `daecore setup` refuses to wire global MCP hosts from an editable or
  source-backed Daecore runtime unless explicitly opted in with
  `--allow-editable-runtime` or `DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME=1`.
  `daecore install` exposes the same opt-in and passes it through to
  setup.
  Doctor now reports editable/source-backed runtimes and probes daemon
  `/health`, so a listening-but-unresponsive daemon is visible instead
  of being mistaken for a healthy process.

- **MCP tool-call startup hardening (2026-05-21).**
  Auto-mode launchers now require a responsive Daecore `/health`
  response before trusting an existing pidfile daemon, recover
  trusted-but-unhealthy daemons, retry transient Windows spawn-lock
  permission races, and exit non-zero when the daemon path cannot be
  made safe. In-process stdio is now limited to explicit
  `DAECORE_DAEMON_MODE=off`. Stale read-only indexes now serve the existing
  snapshot instead of failing recall, and `prepare_agent_context`
  degrades to canonical-only context when generated-memory storage is
  unavailable. The real MCP smoke test now calls `health` and
  `prepare_agent_context`, not just `list_tools`.

- **MCP daemon replacement recovery (2026-05-21).**
  Auto-mode launchers now recover when a live Daecore daemon on the
  shared port belongs to a different Python environment or config:
  they verify the listener through `/health`, require a matching
  pidfile, request replacement drain, terminate that proven daemon, and
  spawn a daemon for the current launcher instead of returning exit
  code 2 to every MCP client. `/admin/replace` now excludes its own
  admin request from the drain wait predicate so replacement requests do
  not hang on themselves. Added launcher recovery regression coverage
  and a real MCP smoke test that auto-starts the daemon and runs
  `initialize` + `list_tools`.

- **Doctor sentinel-orphan remediation (2026-05-21).**
  `doctor --fix` now repairs `setup-sentinel-orphans` safely: known
  Daecore hook targets with no parseable ownership line are backed up
  before setup is rerun, partial sentinel files are refreshed through
  setup, and files owned by a different sentinel key or carrying
  content-hash drift are left for operator review instead of being
  overwritten. Direct setup reruns now apply the same ownership check
  before replacing whole-file hook targets, and the doctor check reports
  concrete sentinel issue details from the shared setup-drift inspection.

- **Sentinel ownership consolidation (2026-05-21).**
  Added typed sentinel keys, breach reports, a canonical registry,
  ownership-line parsing/rendering, and high-level verification helpers
  under `daecore.sentinel`. Setup merge engines now consume sentinel
  hashing/marker primitives directly, `setup/merge/version_marker.py`
  is a real compatibility shim, and doctor's hook-orphan check now
  treats malformed ownership lines as orphaned rather than accepted.

- **CLI delegation and scheduler read-lock closeout (2026-05-21).**
  `daecore --config X setup ...` and `daecore --config X install ...`
  now forward the top-level config path into the delegated subcommand
  parsers, while subcommand-local `--config` continues to take
  precedence. `Scheduler.last_run()` now reads the durable scheduler
  state under the same lock used by `mark_run()` and replay writes.
  Added regression coverage in `tests/test_cli_memory.py` and
  `tests/test_daemon_scheduler.py`.

- **Remember WAL and warmup-thread validation closeout (2026-05-21).**
  The MCP `remember` write queue now locates its app-WAL beside the
  active `MemoryStore` home instead of falling back to the process
  default `DAECORE_HOME`, preserving temp-store isolation and custom
  memory roots. Warmup startup tests now assert the threaded warmup
  contract deterministically instead of racing the background thread.
  Added regression coverage in `tests/test_server.py` and
  `tests/test_cli_warmup.py`.

- **Doctor remediation coverage closeout (2026-05-21).**
  `doctor --fix` setup-drift and reranker remediation paths now have
  direct regression coverage, and `status --live` now has loop-level
  coverage for refresh/update/KeyboardInterrupt handling. The reranker
  remediation path now shares the new `daecore.inference.warm` helper module with
  `daecore warm`, fixing the previous import of a non-existent
  `daecore.inference.warm.warm_models` module.

- **Install delegate Namespace validation (2026-05-21).**
  `daecore install` now validates the argparse namespace shape before
  delegating to `cmd_init`, `cmd_warm`, `cmd_refresh`, or `cmd_doctor`.
  Missing required attributes fail the step before side effects run, and
  unexpected `AttributeError` from a delegated command is reported as a
  namespace-shape failure instead of bubbling as an unstructured crash.

- **Searcher hot-path helper extraction (2026-05-21).**
  The hybrid search paraphrase router and opt-in rerank branch now live
  in `_apply_paraphrase_router()` and `_apply_rerank_path()`, keeping
  `hybrid_search()` focused on lane collection and fusion while
  preserving existing thresholds, profiles, and result ordering.

- **Claude hook setup legacy duplicate adoption (2026-05-19).**
  Sentinel-aware JSON setup now adopts a single pre-sentinel hook group
  when its matcher and command payload exactly match the Daecore-owned
  template, instead of appending a duplicate on re-install. If a
  sentinel-owned entry already exists, exact legacy peers and duplicate
  entries with the same sentinel are removed; ambiguous multiple legacy
  matches are preserved. Added regression coverage in
  `tests/test_setup_merge.py`.

- **MCP launcher/setup connectivity hardening (2026-05-19).**
  Source-checkout MCP launchers now prepend their `src` root to
  `PYTHONPATH` before spawning detached daemons, so the daemon subprocess
  imports the same checkout as the launcher. `daecore setup` now writes
  explicit `DAECORE_CONFIG` and daemon port env into Codex and Claude MCP
  wiring, and the launcher waits for trusted pidfile ownership instead of
  mere pidfile existence after auto-spawn. Added regression coverage in
  `tests/test_mcp_launcher.py`, `tests/test_setup_render.py`, and
  `tests/test_setup_cli.py`.

- **Claude Reflex noise and write-recovery hardening (2026-05-17).**
  The Claude prompt reflex path now suppresses legacy boilerplate when
  richer Reflex injection is installed, treats empty-after-dedup as a
  no-op instead of a reminder, emits only one compact availability
  diagnostic per session, and recovers explicit failed
  `daecore_remember` tool inputs through a local write outbox with
  `daecore-write-recovery` producer attribution. `prepare_agent_context`
  gained `source_profile` for automatic injectors:
  `reflex_actionable` searches lessons/errors only, while
  `reflex_planning` prefers decisions/rules/docs plus a small trap
  budget, preventing stale handoffs from dominating automatic context.

- **`prepare_agent_context` global-search latency fix (2026-05-17).**
  The MCP context packet now honours `max_corpus` as a global corpus
  budget with one unfiltered hybrid search, instead of running one
  full-corpus search per configured source and trimming afterward. This
  removes the multiplicative dense/BM25/rerank cost that could push cold
  or rerank-enabled calls past Codex's 30s `tools/call` timeout. Added
  regression coverage in `tests/test_server.py`.

- **`daecore_remember` write contract hardening (2026-05-16).**
  Generated-memory writes now use bounded non-blocking acquisition of
  `.store.lock` instead of an indefinite blocking lock. `records.jsonl`
  atomic replacement and `events.jsonl` append are flushed with `fsync`
  before the MCP tool reports success, and lock/write failures now return
  `ERROR: memory write was not persisted: ...` instead of hanging or
  implying a stored memory. Updated the concurrency canon to remove the
  unsafe fire-and-forget/drop-on-failure contract. Added regression
  coverage in `tests/test_memory.py` and `tests/test_server.py`.

- **MCP daemon ownership verification (2026-05-15).**
  The stdio launcher no longer treats a live TCP listener on the
  configured daemon port as sufficient proof that it is the right Daecore
  daemon. It now verifies the pidfile claim, process liveness, Python
  environment, and config path when available before proxying. If a
  stale daemon from another Python environment owns the port, the
  launcher falls back to in-process stdio instead of forwarding agent
  traffic to the wrong runtime. `daecore serve` pidfiles now include
  `python_executable` and `config` fields for this check. Spawn-lock
  permission failures now fall back to in-process stdio instead of
  crashing the MCP initialize handshake. Added regression coverage in
  `tests/test_mcp_launcher.py`. On Windows, detached HTTP daemons are
  spawned with `pythonw.exe` when available, preserving `python.exe`
  for the stdio launcher process.

### Added

- **Memory-store auto-detect on `daecore install` (2026-05-14).**
  Before the install orchestrator walks its five steps, `run_install`
  probes `$DAECORE_HOME/memory/records.jsonl` and branches by schema
  version vs. the package's `MEMORY_SCHEMA_VERSION`:
    - **same** → continue install, emit `[daecore install] memory store
      detected — N records, schema vK, continuing.`
    - **older** → continue install, flag forward-migration in the banner.
    - **newer** → refuse install before any state mutation, with
      `Refusing install. ... downgrade not supported.`
    - **no-store** → continue install; a fresh store will be created on
      first write.
  Operational consequence: `daecore uninstall && daecore install` is
  lossless because uninstall preserves `~/.daecore/` by default and
  install recognises the survivor here. Implementation in
  `src/daecore/memory/store_detect.py`: `detect_existing_store()`
  returns a `DetectedStore` dataclass with `install_should_refuse` +
  `needs_forward_migration` properties so the orchestrator branches
  on intent rather than parsing strings. Robust to BOM, blank lines,
  malformed leading lines, missing `schema_version` (pre-versioning →
  v1), and non-integer `schema_version` (→ `unreadable` verdict).
  Honors explicit `daecore_home=` arg, then `$DAECORE_HOME`, then
  `~/.daecore/`. Detector failures fail-open: log + continue rather
  than block install on an internal probe failure. 15 new tests in
  `tests/test_store_detect.py` covering all four verdicts, env override,
  argument-over-env precedence, missing/non-integer/blank schema
  edge cases, record-count blank-line skipping, `render_install_notice`
  per-verdict branches, and 3 `run_install` integration tests
  verifying short-circuit on newer-schema + clean pass-through on
  same-schema + clean pass-through on no-store. Sweep: 871/2 canonical
  (was 856/1, +15 plus 1 conditional skip).

- **`daecore disable` / `daecore enable` / `daecore status` verbs (2026-05-14).**
  Durable, reversible lifecycle toggle for Daecore hooks + MCP server
  without touching the memory store. Mechanism: a sentinel file at
  `$DAECORE_HOME/disabled` (user scope) or `<project_root>/.daecore/disabled`
  (project scope). Survives shell reboot, new sessions, and toolchain
  restarts — env vars don't. Composition: hooks/MCP stay quiet when
  EITHER user-scope OR project-scope sentinel exists.
    - `daecore disable [--scope {user,project,all}] [--project-root PATH] [--reason TEXT] [--dry-run]`
    - `daecore enable [--scope {user,project,all}] [--project-root PATH] [--dry-run]`
    - `daecore status [--project-root PATH] [--json]` — per-scope state +
      memory-store presence + actionable notes
  All 4 Daecore hook templates (`session-daecore-first-banner.js`,
  `stop-daecore-write-nudge.js`, `prompt-daecore-intent-hint.js`,
  `pre-daecore-subagent-reminder.js`) check the sentinel at startup and
  exit 0 silently when present. The MCP stdio server (`daecore-mcp`)
  emits one stderr line and exits 0 cleanly so MCP clients surface
  the disconnect rather than block on a half-warm server. Memory
  store reads/writes are unchanged — disable is a host-integration
  toggle, not a memory wipe; reverse with `daecore enable`. Implementation
  in `src/daecore/lifecycle.py` (sentinel helpers + composition rule
  `is_disabled_any`). 17 new tests in `tests/test_lifecycle.py`:
  user/project round-trips, idempotent disable + enable, dry-run
  preserves disk, scope-all composition, status snapshots (both
  scopes + memory-store presence + actionable notes), DAECORE_HOME
  override honoured, sentinel records reason + timestamp, plus 2
  Node-driven hook-integration tests verifying user-scope-only and
  project-scope-only sentinel both silence the SessionStart hook
  end-to-end. Sweep: 856/1 canonical (was 839/1).

- **`daecore uninstall` verb (2026-05-14).**
  Symmetric undo for `daecore setup` that removes every Daecore-owned
  setup artifact across both user and project scope while leaving the
  memory store, `daecore.toml`, and consumer-owned files untouched. Flags:
    - `--scope {user,project,all}` (default `all`)
    - `--purge-memory` (opt-in; also removes `~/.daecore/` runtime data dir
      — memory store, queries log, adoption ledger, eval candidates)
    - `--dry-run` (report what would be removed without touching disk)
    - `--yes` (CI-friendly confirmation skip)
  Implementation lives in `src/daecore/uninstall.py` (`build_uninstall_plan`
  + `apply_uninstall`). Strategy by target type: whole-file delete with
  sentinel verification for hook scripts + Cursor MDC + risk-domains
  JSON; `JsonPatchEngine` remove-by-sentinel/key for settings.json +
  `.mcp.json`; new `MarkdownSectionEngine.remove()` for AGENTS.md +
  copilot; new `TomlBlockEngine.remove()` for Codex config.toml.
  Conservative: refuses to delete a sentinel-missing file at an install
  target; `daecore doctor --fix` handles that remediation path. Idempotent —
  re-running on partial state is a no-op for what's missing. Consumer
  chain dispatchers (`.claude/hooks/chains/*`) are NEVER touched;
  dangling refs surface via `daecore doctor`. 11 new tests in
  `tests/test_uninstall.py` + 5 new engine-remove tests in
  `EngineRemoveTests` covering preserve-memory, preserve-daecore.toml,
  preserve-consumer-dispatcher, dry-run, idempotency, --purge-memory,
  sentinel-missing-refusal, mcp-sibling-preservation, AGENTS.md prose
  preservation, --scope variants. Sweep: 839/1 canonical (was 823/1).

- **`daecore doctor` extended with 4 read-only setup-drift checks (2026-05-14).**
  Surfaces the exact failure classes that produced the 2026-05-12 →
  2026-05-14 adoption-ledger silent-fail and the split-scope mismatch
  Codex flagged. All four are read-only; remediation is handled by
  `daecore doctor --fix`. Checks:
    - **`setup-split-scope`** — WARN when daecore hooks are installed
      user-scope AND the project has a `.claude/hooks/chains/*`
      dispatcher referencing project-scope paths. Suggests
      `daecore setup --scope project` for the workspace.
    - **`setup-sentinel-orphans`** — WARN per Daecore-owned hook target
      file that lacks the `_daecore_owned` sentinel. Scans both user-
      scope and project-scope, both pre- and post-rename naming.
    - **`setup-ledger-writer`** — SKIP when no Stop hook; WARN when
      hook is pre-2026-05-12 (no `appendLedger` reference) OR when
      hook is current but `~/.daecore/adoption-ledger.jsonl` has not
      been created; OK when ledger has entries.
    - **`setup-schema-version`** — FAIL when memory-store
      `schema_version` is newer than this runtime's
      `MEMORY_SCHEMA_VERSION`; WARN when missing; SKIP when store
      absent or empty; OK otherwise. Read-only counterpart to the
      install-time newer-schema refusal.
  13 new tests in `tests/test_doctor_setup_checks.py` covering each
  check across OK / WARN / FAIL / SKIP paths. Sweep: 823/1 canonical
  (was 810/1).

- **MCP server auto-registration for Claude Code on `daecore setup` (2026-05-14).**
  `daecore setup --host claude` now writes the Daecore MCP server entry into
  `<project>/.mcp.json` (project-scope, like the derived risk-domains
  JSON — Claude Code reads `.mcp.json` per-project). Closes the
  packaging gap where the previous setup wired hooks but never wired
  the MCP transport, leaving fresh installs with prompts referencing
  recall tools the host couldn't actually reach. Invocation uses the
  `daecore-mcp` console script (entry point `daecore.scripts.daecore_mcp_launcher:main`,
  declared in `pyproject.toml`), so the registration is portable across
  machines without hardcoded interpreter paths.
- **`JsonPatchEngine` extended with `upsert-by-key` + `remove-by-key`
  operations (2026-05-14).** The existing array-upsert ops (`upsert-by-
  sentinel` / `remove-by-sentinel`) handle Claude's `settings.json`
  hook arrays, but `.mcp.json`'s `mcpServers` field is an object keyed
  by server name, not an array. The new key ops support that shape:
  `upsert-by-key` sets `/mcpServers/<name>` directly, with the sentinel
  carried inside the value's `_daecore_owned` field. `remove-by-key`
  only drops the leaf when its value carries the expected sentinel —
  peer entries (user-authored or third-party plugin) are never
  touched. New template: `claude-code/mcp.json.patch`. 4 new tests in
  `JsonPatchKeyOpsTests` (CREATE on absent file; preserve sibling
  servers; refuse to overwrite foreign sentinel; remove-by-key
  preserves peer entries). Plus 3 new assertions in
  `test_user_scope_default_places_hooks_in_home` confirming `.mcp.json`
  lands with the right structure on a fresh install. Sweep: 810/1
  (was 806/1).

### Changed

- **Hook templates renamed to `<event>-daecore-<name>.js` convention (2026-05-14).**
  The four Claude Code hook templates now lead with their event prefix so
  the event each hook handles is readable from the filename alone, without
  reading the parent directory or the script's contents. This matches the
  de facto convention used by chain-dispatcher orchestrators in the wild —
  those orchestrators reference hooks by name, and
  the pre-rename names elided the event tag, which left consumers
  reconstructing the binding by hand.
    - `session/session-daecore-first-banner.js` → `session/session-daecore-first-banner.js`
    - `prompt/prompt-daecore-intent-hint.js`   → `prompt/prompt-daecore-intent-hint.js`
    - `stop/stop-daecore-write-nudge.js`     → `stop/stop-daecore-write-nudge.js`
    - `pre/pre-daecore-subagent-reminder.js` → `pre/pre-daecore-subagent-reminder.js`
  `plan.py` `_plan_claude` hook target paths and `settings.json.patch`
  command paths updated. `detection.py` legacy-artefact scanner keeps
  BOTH the new and pre-rename names so the hidden auto-repair path covers
  installs done under either convention. Docs (`docs/setup.md`,
  `docs/integration/claude.md`) refreshed. Pre-existing test assertions
  on the install paths updated; the legacy auto-repair test deliberately
  retains the old name to keep verifying that escape hatch.
  Sweep: 806/1 canonical, 808/3 public — unchanged from the previous
  setup path release (no new tests in this step; existing coverage adapts
  to the new paths).

### Added

- **`WholeFileSentinelEngine` for code/config setup targets (2026-05-14).** New merge engine at
  `src/daecore/setup/merge/whole_file_sentinel.py` for files that are
  entirely Daecore-owned (hook scripts, generated helpers). Sentinel is a
  line-comment line near the top of the file using the comment style
  matching the suffix (`//` for `.js`/`.mjs`/`.cjs`/`.ts`; `#` for
  `.py`/`.toml`). Implements the full plan/apply protocol with the
  five action paths: `CREATE`, `NOOP`, `STALE_REFRESH`, `CUSTOMIZED`,
  and a new `ORPHAN_FILE_NO_MARKER` action that refuses to overwrite
  a sentinel-missing target so sibling hooks still install. Closes the
  `MarkdownSectionEngine.MERGE_SECTION` corruption path that would
  otherwise inject HTML comment markers into JS files at sentinel-
  missing target paths — the failure mode that silenced the adoption
  ledger between 2026-05-12 and 2026-05-14. Wired into `_plan_claude`
  for the four Claude hook templates (`session/session-daecore-first-banner.js`,
  `prompt/prompt-daecore-intent-hint.js`, `stop/stop-daecore-write-nudge.js`,
  `pre/pre-daecore-subagent-reminder.js`); replaces the markdown-section
  whole-file piggyback. 7 new tests in `WholeFileSentinelJsTests`
  (CREATE, NOOP, STALE_REFRESH, CUSTOMIZED, ORPHAN_FILE_NO_MARKER,
  unsupported-suffix construction guard, Python-suffix comment style).
  Sweep: 806/1 (was 799/1).

- **Adoption ledger + stronger Stop FINDING (2026-05-12).** The Stop hook now writes one
  JSONL line per session to `~/.daecore/adoption-ledger.jsonl` with
  `(session_id, ts, total_tool_calls, edits, recall_calls,
  daecore_remember_calls, prepare_context_calls)`. The session-start
  banner reads the last 5 entries and shows a rolling adoption rate
  at the top of every session. The Stop FINDING line is rewritten with
  explicit counts and references the ledger so the framing is
  evidence-based. MCP `instructions=` block now
  leads with a WRITE CONTRACT section that treats `daecore_remember`
  as a peer of `Edit`/`Write`, not an optional extra.

### Fixed

- **Five `daecore setup` defects from a 2026-05-12 post-implementation review.**
  (1) User-scope install no longer writes Claude settings.json with
  ${CLAUDE_PROJECT_DIR} paths pointing at nonexistent project hook
  files; a new {{claude_hooks_root}} render placeholder resolves to
  the absolute user-home path under user-scope and to
  ${CLAUDE_PROJECT_DIR} under --scope project. (2) daecore setup
  --host X --refresh-templates no longer silently overwrites customized files
  in non-interactive mode; non-TTY runs without --yes/--force abort
  with exit 2 listing the customized targets. (3) --plan setup.yaml
  honors per-host scope: from the plan file (was previously parsed
  and discarded). (4) daecore_mcp_launcher.py ships inside the wheel
  as daecore.scripts.daecore_mcp_launcher so daecore setup --host codex
  resolves an absolute path that exists after pip install daecore.
  (5) daecore setup --refresh-config actually executes — previously
  parsed but never branched on. daecore setup --check also surfaces
  a stale risk-domains JSON when daecore.toml is newer than the
  cached JSON.

- **User-scope default for universal agent discipline (2026-05-12).**
  Claude hooks, `.claude/settings.json` patches, and the Cursor MDC
  rule now install under `~/.claude/` and `~/.cursor/rules/` by
  default. Rationale: agent discipline (intent->tool table, write
  nudge, subagent reminder) is identical across every workspace, so
  installing once per machine means a fresh `git clone` inherits Daecore
  framing without re-running setup. Project-scope artefacts that are
  per-project by nature stay project-scoped: AGENTS.md,
  copilot-instructions.md, and the derived
  `.claude/hooks/lib/daecore-risk-domains.json` (regenerated from each
  project's `daecore.toml`). New `DAECORE_DISABLE=1` env silences
  user-scope hooks in a specific workspace. Pass `--scope project` to
  revert to the legacy in-repo install.

### Added

- **`daecore install` — one-shot bootstrap (2026-05-12).** Single command
  that orchestrates `init` → `warm` → `setup` → `refresh` → `doctor` so
  a fresh adopter goes from `pip install daecore` to a working,
  agent-wired, indexed workspace in one step. Idempotent — re-running
  re-checks each step. `--skip <step>` (repeatable) selectively skips;
  `--yes` for CI; `--refresh-templates` runs setup template-refresh semantics.
  Individual verbs stay callable for power users + scripting.

### Added

- **`daecore setup` — wire Daecore into agent hosts (2026-05-12).** New
  third top-level verb alongside `daecore init` and `daecore serve`.
  Detects Claude Code, Codex CLI, Cursor, GitHub Copilot, and
  AGENT(s).md (case-insensitive, singular/plural-aware) on the current
  workspace and writes per-host adapter files so Daecore framing reaches
  the agent on every turn, not only at MCP handshake. Per-host engines
  upsert by an ownership sentinel (`_daecore_owned: ...`) rather than
  filename/array index, so user-authored content adjacent to Daecore
  artefacts is never reordered, and template renames across versions
  don't duplicate entries. Includes:
  - Interactive `questionary` TUI plus non-interactive
    `--host`, `--plan setup.yaml`, `--dry-run`, `--yes`, `--force`.
  - Update flow: `--check` (CI-friendly exit 0/1) and `--refresh-templates`
    (per-file `[y/n/a/q]` prompt with diff preview).
  - `--refresh-config` re-derives the Claude risk-domain JSON from
    `daecore.toml [setup.risk_domains]`.
  - `--emit-plan` writes a sample plan YAML to stdout for CI editing.
  - Customisation detection via `content_hash:` markers — `--refresh-templates`
    never silently clobbers Daecore-owned sections you've edited.
  Adds runtime deps `tomlkit`, `pyyaml`, `questionary`. Bundles
  template assets under `daecore.setup.templates` (wheel package data).
  Implementation notes live in source; user docs: `docs/setup.md` and
  `docs/integration/{claude,codex,cursor,copilot}.md`.

### Changed

- **`daecore setup` is now host-wiring, not model pre-download
  (2026-05-12).** The previous `daecore setup` (pre-download embedder +
  reranker models) is renamed `daecore warm`. The `setup` verb is
  repurposed for the new host-wiring command. (`daecore pull` already
  existed for fetching a specific LoRA bundle by ref; `warm` describes
  the goal of pre-filling the local model cache before first MCP call.)
  Adopters who scripted the old behaviour should update to `daecore warm`.

### Changed

- **Daecore is now advertised as an active, agent-agnostic memory layer
  (2026-05-12).** MCP init instructions now publish a default agent
  loop: call `prepare_agent_context` / targeted `recall_<source>` before
  non-trivial work, call `daecore_remember` for durable traps, patterns,
  decisions, constraints, observations, and handoff state, and use the
  conflict sidecars when generated memory disagrees with canonical
  corpus evidence. README, quickstart, architecture docs, workflow
  prompts, and repo adapters were updated away from Claude-only framing
  so Codex, Cursor, Copilot, Claude Code, and other MCP-aware clients get
  the same usage contract. A generic source-checkout MCP launcher
  (`scripts/daecore_mcp_launcher.py` plus the Windows
  `scripts/daecore_mcp_dev.cmd` resolver) now backs repo-local adapters;
  the old Codex-named launcher remains as a compatibility alias.

- **MCP warmup skips obsolete per-repo memory migration when no source
  store exists (2026-05-11).** Generated memories already live in the
  portable user-home store (`~/.daecore/memory`); the old
  `<repo>/.daecore/memory` migration path is now bypassed before scope
  detection when that source directory is absent. Scope detection also
  reads `.git/config` directly instead of spawning `git`, removing a
  Windows/OneDrive startup stall surface while preserving migrated-record
  scope attribution when a real legacy store exists.

- **`daecore health` now reports generated-memory store stats
  (2026-05-11).** Health keeps SQLite corpus chunks and generated
  memories separate: it prints the portable memory path, record count,
  active-record count, event count, edge count, state breakdown, and tier
  breakdown so agents can see whether `daecore_remember` / `recall_memory`
  are actually populating the user-home store.

- **`daecore doctor` now includes generated-memory diagnostics and
  `--json` output (2026-05-11).** Doctor reports the portable memory
  path, record/event/edge counts, active-record count, state/tier
  breakdowns, and basic JSONL corruption/read errors. `daecore doctor
  --json` emits a machine-readable report with summary counts, per-check
  rows, and the same memory diagnostics for agents and support tooling.

- **Weak-recall eval candidates are now mined automatically
  (2026-05-11).** Every query-log append can emit lower-trust
  `~/.daecore/eval_candidates.jsonl` rows when Daecore sees self-observable
  weak signals: zero results, low top score, underfilled result sets, or
  close-score ambiguity. Candidate rows keep the query, tool, producer
  attribution, returned chunks, scores, reason signals, and a review-only
  promotion marker; they do not mutate trusted golden sets. Disable with
  `DAECORE_EVAL_CANDIDATES=0` or override the path with
  `DAECORE_EVAL_CANDIDATES_PATH`.

- **`daecore maintain` now manages weak-recall candidate hygiene
  (2026-05-11).** Maintenance reports generated eval-candidate counts by
  state, reason, and tool, detects duplicate fingerprints, stale
  low-confidence rows, noisy low-signal rows, and high-confidence repeated
  failures, and `--apply-safe` marks generated candidate rows as
  `duplicate` or `expired` without deleting data or promoting anything to
  trusted golden sets. Repeated weak-recall signals now update
  `occurrence_count` / `last_seen` on the existing candidate row instead
  of creating unbounded duplicates.

- **MCP now exposes read-only inventory resources (2026-05-12).**
  Agents can inspect `daecore://sources`, `daecore://index/stats`,
  `daecore://memory/stats`, and `daecore://eval/candidates` without calling
  recall tools as status probes. The resources summarize configured
  sources, SQLite index health, generated-memory counts, and weak-recall
  candidate hygiene state; they do not mutate stores or promote
  candidates into trusted golden sets.

- **Canonical and OSS memory lifecycle implementations reconciled
  (2026-05-11).** The canonical tree now carries the public-only
  hardening for generated-memory policy helpers, multi-signal conflict
  detection, atomic/locked memory-store writes, reusable error-entry
  reconstitution, and filtered memory-eval suppression metrics while
  preserving the newer ADR-backed MCP write surface, producer
  attribution, portable memory home, scoped recall, and distinct-query
  candidate promotion gate. The public sync boundary was tightened so
  rejected eval archives, generated results, workspaces, and internal
  cleanup notes remain excluded from public source.

- **`eval/analyze_query_log.py` now separates organic adoption telemetry
  from harness fixtures (2026-05-11).** The analyzer filters known test
  probes by default, reports the nonzero-result proxy at requested K,
  producer-attribution coverage, per-tool/per-runtime breakdowns, and
  optional baseline/post windows. This keeps adoption measurements
  from being dominated by repeated synthetic fixture queries and avoids
  calling unlabeled telemetry true hit@K.

### Rejected experiments

- **HyDE v3 — REJECTED 2026-05-08.** Query-side retry of the previous
  HyDE technique on the n=309 v3 paraphrase set under the patched
  run_eval (production LoRA stack), generating 333 hypothetical formal
  answers via a 14-way parallel generated-answer batch (~25 queries each;
  2 batches required JSON-escape-discipline retries for unescaped
  embedded quotes / invalid `\%` `\_` escapes). HyDE applied to dense
  lane only; original query for BM25 + reranker (standard recipe).
  Merger keyed by question text (not id) to handle 20 v3 paraphrase-pair
  IDs (g600-g619) that share id but have distinct questions. Pre-
  registered primary endpoint: **decision_rationale MRR@10**, where
  HyDE had paired-real lift on n=208 under base bge (+5.84pp REAL
  [+1.85, +15.97]). Paired bootstrap CIs (n_resamples=10000, BCa, 95%):
    - **decision_rationale MRR@10 (PRIMARY): Δ +0.31pp [-0.74, +1.58]  null**  (lower bound <= 0 fires reject)
    - Overall MRR@10  : Δ -1.24pp [-3.15, +0.44]  null
    - Overall recall@5: Δ -2.35pp [-5.41, +0.59]  null
    - multi_hop MRR@10 : Δ -2.63pp [-7.03, -0.54] REAL regression
    - multi_hop nDCG@10: Δ -2.74pp [-6.36, -0.21] REAL regression
    - paraphrase MRR@10: Δ -3.86pp [-11.80, +1.72] null
  PRIMARY null at +0.31pp; pre-registered termination clause fires.
  **Methodology insight:** the n=208 prior signal vanished under LoRA.
  Prior point estimate was +5.84pp; current is +0.31pp. The point
  estimate dropped from "real" to "essentially zero" despite a tighter
  CI from larger n. Most consistent explanation: the LoRA fine-tune
  already absorbs the casual-query / formal-chunk vocabulary alignment
  HyDE was designed to provide; under base bge the gap was wide enough
  for HyDE to lift, under LoRA the embedder has already learned to
  bridge it. Multi_hop regression (HyDE adds noise from imperfect
  hypotheticals) dominates with no compensating decision-stratum lift.
  This generalizes: techniques that worked under base bge may be
  redundant under LoRA. Future Daecore retrieval levers should validate
  under the production LoRA stack, not against base-bge-era priors.
  Per pre-registration, HyDE retired across pooling/expansion variants.
  **Cumulative state on n=309: graph-1hop null + HQE REJECTED + late-
  chunking REJECTED + HyDE REJECTED. Both corpus-side and query-side
  embedding-vocabulary buckets now closed.** Plan + scripts + result
  MDs + merged hypotheticals archived under
  `eval/_archive/phase8k_hyde_v3_rejected/`. Workspace deleted.
  Production unchanged.

- **Late chunking CLS-pool v3 — REJECTED 2026-05-08.** Re-attempt of the
  late-chunking technique (CLS-pool variant, the principled
  one for bge-base) on the n=309 v3 expanded golden set with paraphrase
  stratum. Sandbox `index_phase8j_clspool.db` rebuilt over all 11
  configured sources (2998 chunks, 4 dedup-dropped from 3002 raw) using
  windowed late chunking — for each chunk, [CLS] + neighbor-left + chunk
  + neighbor-right + [SEP] padded to 512 tokens, [CLS] hidden state as
  the chunk embedding. Pre-registered primary endpoint: **multi_hop
  recall@10**, the stratum the technique's mechanism (cross-section
  context for ADR-style reasoning) targets. Paired bootstrap CIs
  (n_resamples=10000, BCa, 95%) on treatment vs production-baseline:
    - **multi_hop recall@10 (PRIMARY): Δ −3.38pp [−7.43, −1.35]  REAL regression**
    - Overall   recall@5 : Δ −2.56pp [−5.15, −0.49]  REAL regression
    - Overall   recall@10: Δ −4.40pp [−7.51, −1.82]  REAL regression
    - Overall   nDCG@10  : Δ −2.85pp [−4.85, −1.45]  REAL regression
    - Paraphrase recall@10: Δ −12.87pp [−23.55, −4.76] REAL regression
  Primary CI lies entirely below 0; pre-registered termination clause
  fires hard. Mechanism diagnosis: late chunking actively *hurts* the
  paraphrase stratum (biggest stratum-level regression in the table)
  because cross-chunk neighbor context dilutes the chunk's lexical
  signal — the opposite of what paraphrase queries (vocabulary drift,
  not cross-section reasoning) need preserved. Corroborates the n=208
  prior result (multi_hop −33pp recall@5) and explains *why* it
  generalized to n=309: the failure mode is structural, not noise.
  Per pre-registration, late chunking is retired across both pooling
  variants — no third pooling variant, no sweep. **Three corpus-side
  embedding levers (graph 1-hop / HQE / late chunking) are now
  rejected on n=309. That bucket is closed.** Plan + scripts + result
  MDs archived under `eval/_archive/phase8j_late_chunking_v3_rejected/`.
  Sandbox index + embedding cache deleted. Production unchanged.

- **HQE multi-vector v6 — REJECTED 2026-05-08.** Re-attempt of the
  hypothetical-question multi-vector lane on the augmented
  golden set (`golden_set_v3_expanded_with_paraphrase.jsonl`, n=333
  with 63-entry paraphrase stratum). Generated K=5 hypothetical
  questions per chunk via a 15-way parallel generated-question batch
  (~14.9k variants embedded into a sandbox `index_hqe_v6.db`),
  max-pool retrieval over `vec_chunks` + `vec_variants` and over
  `chunks_fts` + `chunk_variants_fts`. Pre-registered primary endpoint
  was paraphrase hit@20 with a +5pp threshold (HQE_V6_PLAN.md baseline).
  Paired bootstrap CIs (n_resamples=10000, BCa, 95%) on B (HQE+router)
  vs A (current production):
    - Overall hit@5 :  Δ −7.77pp [−13.27, −2.59]  REAL regression
    - Overall hit@10:  Δ −4.85pp  [−9.71,  0.00]  directional negative
    - Overall hit@20:  Δ −4.21pp  [−8.09, −0.65]  REAL regression
    - Paraphrase hit@20 (PRIMARY): Δ −11.11pp [−23.81, +1.59] (point
      ≤ 0 fires the pre-registered reject rule).
  Config C (HQE without router) regresses identically with the router
  off — confirming the variant lane itself is noise, not a router-
  interaction artifact. The review-flagged "rerank-dominance
  constraint" framing held: variants surface NEW chunks but not
  BETTER chunks; rerank cannot distinguish them and variant text
  dilutes top-K. Per the pre-registered termination clause, the
  multi-vector retry sequence is retired. The paraphrase router
  remains the durable answer for paraphrase. Future paraphrase work
  goes to query-side levers (HyDE) or LoRA-rerun, not multi-vector.
  Plan + scripts + per-config result MDs archived under
  `eval/_archive/phase8h_hqe_v6_rejected/`. Source code reverted —
  production schema unchanged, `chunk_variants` / `vec_variants` /
  `chunk_variants_fts` stay in `_ORPHAN_TABLES` (cleaned on
  `init_schema`). No public-repo port (sandbox-only experiment).

### Fixed

- **`run_eval.py` now threads `config.embedder_model` through to the
  searcher and embedder (2026-05-08).** Previously
  `get_searcher_and_embedder` constructed `SemanticSearcher(index_path)`
  and `make_embedder(providers=...)` without the embedder-model arg,
  so both fell back to `storage.EMBED_MODEL = BAAI/bge-base-en-v1.5`
  — the BASE bge identifier, NOT the production LoRA model
  (`daecore/bge-base-lora`). Effect: any LoRA-built index loaded by
  `run_eval` either failed `verify_schema` outright (current behavior),
  or — worse — had its dense path produce garbage when the bypass env
  var was set. The patched function now calls
  `load_config(repo_root=Path(__file__).resolve().parents[3])` and
  passes `config.embedder_model` to both, mirroring the production
  CLI surface (`cli.py:161-172`). **Methodology consequence:** prior
  `eval/results/v3_fresh*.md` and `eval/results/*orig209.md` baselines
  may not be apples-to-apples comparable to runs produced after this
  fix — they predate the LoRA-as-default production decision and ran
  on the base bge embedder. Treat older baselines as historical, not
  reference, until re-measured under the patched runner. Discovered
  while running the late-chunking-v3 retry; surfaced because both
  baseline and treatment hit `EmbedderMismatchError` on the production
  index.

### Added

- **`recall_memory(query, max_results=20)` MCP tool (2026-05-08).** New
  per-source recall tool that exposes the generated adaptive memory
  channel as a peer of the canonical `recall_<source>` family. Reuses
  `retrieve_memory_context` so lifecycle gates (overload, unvalidated
  candidates) apply by default; recall is itself an activation event
  so the tool bypasses the result cache. Authority is signalled in
  every rendered item (`tier`, `state`, `authority=generated_memory`,
  `lifecycle_score`, `authority_score`) so callers can weigh memory
  against canonical evidence. Implements the recorded per-call retrieval-budget
  and authority contract.
- **INTENT-TO-TOOL TABLE updated** to include `recall_memory` and
  `prepare_agent_context` rows with their distinct intents and the
  authority-precedence framing the ADR pins.
- **`docs/ARCHITECTURE.md` § MCP tool surface (2026-05-08)** — full
  enumeration of every MCP tool with its K-budget contract and a new
  "K-contract and authority" subsection that pins per-call K
  semantics and the two authority-signaling layers (per-source vs
  composer).
- **`docs/quickstart.md` § Wire to your MCP host (2026-05-08)** — agent
  now sees the full tool list (recall_memory + prepare_brief +
  prepare_context + prepare_agent_context + refresh_archive + health)
  with default budgets and the per-call K rule called out explicitly.
- **Context-budget regression tests (2026-05-08)** —
  `test_context_composer.py::test_new_default_budget_caps_each_channel_independently`
  pins the 10+10 cap on representative inputs (15 corpus + 12 memory →
  10 + 10 = 20 total, canonical authority floor > memory ceiling).
  `test_new_default_budget_no_regression_on_existing_baseline_cases`
  recomposes the 4-fixture context-composition golden set under the new
  budget and asserts `canonical_precedence_rate=1.0` and
  `canonical_expected_rate=1.0` — confirms no precedence regression on
  the existing baseline. Full suites green: 393 in-tree, 443 public.

### Changed

- **`prepare_agent_context` budget is now 10 corpus + 10 memory = 20
  total (2026-05-08).** Was per-source quota (`max_per_source=4` ×
  N sources, ~16-40 chunks total) plus `max_memory=6`. New shape is
  a global cap across all corpus sources (top-K-by-composite, no
  per-source quota inside the corpus channel). Legacy
  `max_per_source` parameter kept as a back-compat alias — emits a
  `DeprecationWarning` and maps to `max_corpus = max_per_source ×
  len(sources)` to preserve pre-2026-05-08 behavior. Implements the
  recorded global context-budget contract.

- **`max_results` field on `~/.daecore/queries.jsonl` entries (2026-05-08).**
  Captures the `K` parameter the caller requested, separate from
  `chunk_count` (results returned). Closes a telemetry gap that left
  the K=20 vs K=5 framing un-validatable: pre-existing entries record
  only what came back, so "asked for 5, got 5" and "asked for 20, got
  5 (corpus under-recalled)" looked identical. Wired through every
  MCP entry point (`recall_*`, `prepare_context`, `prepare_brief`,
  `prepare_agent_context`). Field is optional — older log entries pass
  through unchanged for back-compat.
- **`eval/analyze_query_log.py`** — operator script that
  reports `max_results` distribution, result-pool saturation
  (chunk_count == max_results), tool mix, latency percentiles, cache
  hit rate, and zero-result rate against the live query log. Run
  monthly to validate retrieval-tuning assumptions against real
  agent behavior. First analysis 2026-05-08 (n=28 pre-instrumentation
  entries) showed 64% zero-result rate and chunk_count never above 5
  — surfacing both that the K=20 framing assumed defaults rather than
  observed K AND that the threshold + corpus under-recall need a
  separate look.

- **`Daecore` public alias for `MemoryStore` (2026-05-08).** Top-level
  `from daecore import Daecore` re-exports the orchestrator class so agent-facing
  documentation can use the shorter, brand-aligned name on the public surface
  (`Daecore.remember(...)`, `Daecore.activate(...)`, etc.). Internal modules
  continue to import `MemoryStore` directly — no internal rename. Surfaced
  via `__all__ = ["Daecore", "__version__"]`. Module docstring expanded to
  describe the public-vs-internal split. Zero call-site changes; 437-test
  sweep green.

- **Memory-write policy: schema + producer attribution
  (2026-05-09).** Implements the recall-side schema and attribution
  contract; write-side activation through MCP tools followed separately.
  Changes:
  - `MemoryRecord.kind` → `MemoryRecord.type`. `from_dict`
    accepts both `"kind"` and `"type"` keys for one-release back-compat;
    `to_dict` emits `"type"` only.
  - `MemoryRecord.source_origin` field added with values
    `'stamped' | 'override' | 'unknown'`. Locks the trust-state of the
    `source` attribution so telemetry can filter by `source_origin =
    'stamped'` for trustworthy cross-agent aggregation.
  - `Daecore.remember()` accepts a `_stamped_source` internal channel
    (server stamps from MCP `clientInfo.name`) and the public `source=`
    override; the attribution rules set `source_origin`
    accordingly. Soft-deprecated `kind=` kwarg accepted as alias for
    `type=` with `DeprecationWarning`.
  - `query_log.append_recall()` accepts new `agent_runtime` and
    `agent_session` parameters; entries optionally carry both fields.
    Older entries on disk read as missing-field, which the writer
    tolerates for backward compatibility.
  - `server.py` adds `_extract_agent_attribution(ctx)` reading
    `ctx.session.client_params.clientInfo.name` from the MCP handshake;
    normalises (`name.lower().strip()`, whitespace → `-`); stamps a
    UUID-fallback session id on `ServerSession._daecore_session_id` once
    per connection so the original "distinct sessions" promotion gate
    has stable input. Wired through every existing `@mcp.tool()`
    write-of-queries.jsonl call site (recall_X factory + `recall_memory`
    + `prepare_brief` + `prepare_context` + `prepare_agent_context`).
  - `tests/test_server.py:_stub_deps` extended with a `_FakeContext`
    stub on the test-side `mcp.server.fastmcp` module so `from
    mcp.server.fastmcp import Context, FastMCP` resolves under pytest.
  - 13 new tests across `test_memory.py` (source-origin trust-state
    branches, kind-kwarg deprecation alias,
    schema dual-key from_dict, type-only to_dict), `test_query_log.py`
    (agent_runtime/agent_session round-trip + back-compat absence), and
    `test_server.py` (clientInfo.name normalization, session-id stickiness,
    distinct-session distinctness,
    fallback on missing clientInfo). Sweep: 450 passed / 1 skipped (was
    437/1).
  - **Second pass (2026-05-09, review) — two real bugs + ADR
    amendment.** Promotion gate simplified from "distinct sessions" to
    "distinct queries (normalised: lowercase + whitespace-collapsed)" —
    distinct-sessions overweighted the wrong signal and was fragile to
    session-id misattribution. Two implementation bugs fixed: (1)
    `Daecore.remember()` collision branch now appends new producer to
    `metadata['producer_history']` (`{source, source_origin, ts}`) so
    cross-agent attribution survives dedup; `source` itself remains
    first-write-wins. (2) `_extract_agent_attribution` ctx-less branch
    now returns a module-level `_PROCESS_SESSION_ID` (UUID stamped
    once at import) instead of generating a fresh UUID per call —
    keeps repeated CLI / warmup / test invocations within one process
    attributable to one session. AGENTS.md § Memory writes corrected:
    the five MCP workflow prompts are advisory templates, not
    server-side writers — until MCP write tools ship there is no
    sanctioned server-side write path. ADR amendment-log entry dated
    2026-05-09 (second amendment) records all four changes. +2 tests
    (`test_remember_collision_preserves_attribution_via_producer_history`,
    `test_ctx_none_returns_stable_process_session_id`); existing
    `test_session_id_is_stable_across_calls_in_same_session` rationale
    refreshed (telemetry/coactivation, not promotion). Sweep: 452 passed
    / 1 skipped.
  - **Promotion gate in source, both grow-vectors capped
    (2026-05-09).** The recorded `candidate → active` distinct-query gate
    moved from docs to code. New `daecore.memory.schema.normalize_query`
    helper (`lowercase + whitespace-collapse`); new
    `MemoryRecord.distinct_recall_queries: list[str]` field with full
    JSONL round-trip; `MemoryStore.activate()` accepts optional `query=`,
    appends normalised form to `distinct_recall_queries` (FIFO capped at
    32) on recall-bearing event types, and promotes `state` to `ACTIVE`
    when the record is `CANDIDATE` and `len(distinct_recall_queries) ≥ 2`.
    Promotion trail rides the existing recall `MemoryEvent` metadata
    (`{'state_transition': 'candidate->active', 'gate': 'distinct_queries',
    'distinct_query_count': N}`); no new `MemoryEventType` enum value.
    Producer history cap (`_PRODUCER_HISTORY_CAP = 32`) and distinct-query
    cap (`_DISTINCT_QUERIES_CAP = 32`) are explicit constants in
    `store.py`. Nine new promotion-gate tests cover
    normalisation, two-query promotion, repeat-query no-op, no-query
    no-op, active-state no-op, both FIFO caps, promotion event
    metadata, JSONL round-trip. Sweep: 461 passed / 1 skipped.
    **NOT in scope:** recall-side MCP wiring — no `@mcp.tool()` recall
    path calls `activate(query=...)` yet; the gate is fed by direct
    `MemoryStore.activate()` calls only. Tiered-trust default for
    freeform `remember()` writes was also deferred to the MCP write-tool
    delivery.
  - **Agent-reachable write surface + multi-type schema + auto-tier
    routing (2026-05-09).** The full write-side activation: agents
    can now persist memories via MCP, recorded memories actually feed
    the promotion gate, and the type taxonomy supports the natural
    multi-valued case (a record can be both a TRAP and a PATTERN).
      - **MCP write tool `daecore_remember`** (`server.py`). Server-stamps
        `source` from MCP `clientInfo.name`, forces `state='candidate'`
        under the tiered-trust contract, server-detects `scope` from
        `git remote get-url origin` (absolute-path fallback), accepts
        agent-override `scope=`. Discoverable via the standard MCP tool
        list.
      - **Recall-side `activate(query=)` wiring** at
        `context_composer.retrieve_memory_context` — single edit point
        covers both `recall_memory` MCP tool and `prepare_agent_context`
        unified composer. Candidate → active promotion gate now fires
        on live MCP traffic.
      - **Schema rename `MemoryRecord.type: str` → `types: list[str]`.**
        A single record can be both a TRAP and a PATTERN; single-value
        `type` was the wrong shape. `MemoryRecord.type` survives as a
        read-only property aliasing `types[0]` for downstream readers.
        JSONL deserialiser triple-key reads — `'types'` (current),
        `'type'` (one-rev legacy), `'kind'` (two-rev legacy). Library
        `Daecore.remember()` accepts `types=` / `type=` / `kind=`;
        multi-input ambiguity raises `TypeError`. Dedup branch unions
        types so a second writer asserting a different type appends
        rather than dropping.
      - **Type → tier auto-routing** via new helper
        `daecore.memory.schema.tier_for_types(types)`:
        trap/pattern/decision/constraint/synthesis → LONG (90d),
        observation → SHORT (7d), state → WORKING (24h). Unknown types
        fall back to SHORT. Multi-type records take the highest-rank
        tier across mapped types (durability is union-like). Explicit
        `tier=` always wins.
      - **WORKING tier default half-life raised 6h → 24h** in
        `TIER_DEFAULT_HALF_LIFE_HOURS`. Existing records' baked
        `base_half_life_hours` unchanged; only new records pick up the
        new default.
      - **`_detect_scope()` helper** in `server.py` runs
        `git -C <cwd> remote get-url origin` with a 2s timeout; on
        failure / no remote falls back to absolute working-directory
        path.
      - **Library `Daecore.remember()` default state stays `ACTIVE`.**
        Trust-tier decision lives at the entry point — the MCP write
        tool explicitly passes `state=CANDIDATE` because that is what the
        freeform-from-agent path requires; in-process
        Python callers (tests, internal composers) keep ACTIVE for
        back-compat.
      - Nineteen new tests cover multi-type and automatic-tier behavior
        (12), MCP remember behavior, and recall-activation wiring (7).
        Sweep: 481 passed / 1 skipped (was 462/1).
      - **Bug found and fixed during implementation:** `tier_for_types`
        pre-floored `best = MemoryTier.SHORT`, which suppressed WORKING
        for `state`-only records (WORKING ranks below SHORT). Fix: pick
        max from actual candidates only, no pre-floor. Recorded in
        `docs/agents/logs/lessons.md` as a generic max-fold trap.
  - **Store relocation + scope population + recall scope filter
    (2026-05-09).** Memory store moves from per-repo to a
    portable user-home location with one-shot migration; recall side
    accepts a `scope=` filter so agents can pin recall to a single
    workspace's memories or span everything.
      - **`Config.memory_root: Path | None = None`** — `load_config`
        resolves `DAECORE_MEMORY_HOME` env var, else `Path.home() /
        '.daecore' / 'memory'`. Production path now lives in user-home.
      - **`MemoryStore.__init__` two-source path resolution.** Reads
        `memory_root` attr from config when present; falls back to
        `<repo_root>/.daecore/memory/` for tests + scripts. Raises
        `TypeError` when neither is set rather than guessing.
      - **Recall scope filter** through three layers:
        `search_memory(..., scope=)` → `retrieve_memory_context(...,
        scope=)` → `recall_memory(query, max_results, scope=, ctx)`.
        Filter matches primary scope OR
        `metadata['migration_alternate_scopes']` (migration collision
        set). Zero-result with scope renders a body naming the scope
        and hinting at the unscoped fallback.
      - **Migration helper `migrate_per_repo_memory_if_needed`** —
        one-shot, idempotent. Merges records/events/edges from
        `<repo_root>/.daecore/memory/` into `home_memory_dir` via new
        `MemoryStore.merge_from(other, source_scope=)`. Populates
        `scope` on records that lacked it; on collision keeps primary
        scope first-write-wins and appends to
        `metadata['migration_alternate_scopes']`. Renames source dir to
        `memory.migrated.<YYYY-MM-DD>` so re-runs are no-ops.
      - **Server-side trigger** in `_warmup` runs the migration on
        first process start; logs failures without blocking warmup.
        Uses `_detect_scope(repo_root)` to derive source scope (git
        remote URL with absolute-path fallback).
      - **CLI test isolation pattern.** `MemoryCliTests` now scope
        `DAECORE_MEMORY_HOME` to the tempdir so CLI-driven `load_config`
        writes stay isolated. Canonical for any future CLI test that
        exercises the production config-load path.
      - Thirteen new tests cover store relocation (3), recall scope
        filtering (3), migration helpers (5, including id recomputation),
        and the MCP recall scope surface (2). Sweep: 495 passed / 1 skipped
        (was 482/1).
  - **Conflict detection sidecar + auto-heal resolution sidecar
    (2026-05-09).** Two paired MCP tools that close
    the loop on memory ↔ canonical disagreements; trust model is
    "agent proposes, lifecycle disposes" so a wrong agent call is
    recoverable via subsequent recalls.
      - `MemoryEventType.CONFLICT_WITH_CANONICAL` enum (lighter
        sibling of `CONTRADICTED` — no `ACTIVATION_PROFILES` strength
        penalty).
      - `daecore_flag_conflict(memory_record_id, canonical_chunk_id,
        note, ctx)` MCP tool — appends a `conflict_with_canonical`
        event with `{canonical_chunk_id, note, agent_runtime,
        agent_session}` metadata; increments `conflict_count`;
        leaves content / strength / state untouched. Note truncated
        to 200 chars in `MemoryEvent.reason` for compact event-log
        scanning; full note preserved in `metadata['note']`.
      - `MemoryEventType.CONFLICT_RESOLVED` enum (closes the loop;
        disposition in `metadata['resolution']`, not separate
        event types per disposition).
      - `daecore_resolve_conflict(memory_record_id, resolution, note,
        ctx)` MCP tool. Three valid `resolution` values:
        `canonical_stale` (+0.05 confidence, capped at 1.0),
        `memory_outdated` (-0.10 confidence, floored at 0.0),
        `both_valid` (no confidence change, pure annotation). All
        three emit a `conflict_resolved` event with `{resolution,
        note, agent_runtime, agent_session, prior_confidence,
        new_confidence}`; `conflict_count` increments on every
        resolution call.
      - **Auto-heal mechanics.** The tool feeds `record.confidence`
        (which weights `search_memory`'s composite score at 0.15)
        rather than mutating lifecycle state directly. A
        `memory_outdated` resolution drops the record's recall
        ranking; if not re-recalled with high relevance it decays
        via half-life. A `canonical_stale` resolution boosts
        ranking; the existing distinct-queries promotion gate
        absorbs the signal. Wrong agent calls are recoverable —
        subsequent recalls re-rank the record back up.
      - `AGENTS.md § Conflict flagging and resolution (auto-heal)`
        shipped — agent-discovery surface for both tools with the
        trust-model framing.
      - Thirteen new conflict tests: six for
        `flag_conflict` (registration, happy path, unknown record,
        empty-input rejection, strength/state preservation, reason
        truncation) + 7 for `resolve_conflict` (registration, each
        of three resolutions, confidence clamp at bounds, invalid
        resolution rejection, unknown record).
      - **Cold-start fix found during review:**
        `recall_memory` now defaults `include_candidates=True`. The
        old default (False) silently excluded freshly-written
        CANDIDATE records from the recall path, so they never
        reached `activate(query=)` — the promotion gate's
        signal source — and `distinct_recall_queries` stayed empty
        forever. The "agent proposes, lifecycle disposes" framing
        was real for the API but the lifecycle disposal step never
        fired. Memory-specific introspection wants to see
        everything; `_memory_lifecycle_score` already penalises
        CANDIDATE state at -0.14 so unvalidated records rank below
        promoted ones. Caller can pass `include_candidates=False`
        to match the stricter `prepare_agent_context` gating when
        feeding canonical packets downstream. 3 round-trip tests
        in three automatic-healing round-trip tests pin the end-to-end claim
        (CANDIDATE write → recall → activate → state→ACTIVE).
        Recorded as a generic trap in `docs/agents/logs/lessons.md`
        ("lifecycle gate filters out records the lifecycle gate is
        supposed to evaluate"). Sweep: 511 passed / 1 skipped (was
        495/1 → +13 conflict-detection unit + 3 round-trip).
  - **Cold-start profiling instrumentation (2026-05-09; no changes
    yet).** `DAECORE_PROFILE_WARMUP=1`
    env-gated stderr emission across `_warmup`,
    `_background_warmup`, and `run_stdio` so the next session has
    a per-stage trace before deciding what to lazy-load. Stages
    timed: `config_load`, `migration`, `index_path_check`,
    `first_build` (conditional), `stale_check`, `searcher_open`,
    `embedder_warmup`, `reranker_warmup`, `parallel_block` (max-
    of-loads, not sum), `background_rebuild_dispatch` (conditional),
    `total`, `warmup_outer`, `file_watcher_start`,
    `query_log_prune`. One-line state dump emits before the
    parallel block (`state first_build=… stale=… skip=…`) so
    per-stage numbers are interpretable. Silent default — single
    `os.environ.get` per call site, dominated by anything else
    in warmup. Six new warmup-profile tests pin
    silent-when-unset, silent-when-zero, emit-when-one,
    state-dump emission, and the `\d+\.\dms` decimal-precision
    contract that post-trace grep relies on. Sweep: 517 passed /
    1 skipped (was 511/1 → +6 profiling tests). Discipline: do
    not skip ahead to lazy-load changes before capturing a clean
    cold-start trace — most "Daecore is slow" intuitions
    are wrong; the trace dictates the change. See
    the archived latency investigation notes.
  - **First cold-start trace and latency reframing
    (2026-05-09).** Trace captured via `DAECORE_PROFILE_WARMUP=1`
    one-shot Python invocation (Claude Code MCP log doesn't capture
    subprocess stderr; the trace must run outside the MCP wrapper):
    warmup `total` 1.88s, overall (import + warmup) 2.51s on warm
    cache; cold-disk run 7.45s warmup, 8.19s overall. **Both well
    under the 3s p95 acceptance criterion.** Cold-start is NOT the
    adoption blocker. The 766s legacy lessons-recall hang in
    `mcp-logs-daecore/2026-05-09T20-50-16-420Z.jsonl:13-39` (called
    22:46:11Z, user-cancelled 22:58:57Z) lives in the recall path,
    not warmup — the connection completed in 798ms at 22:44:16Z,
    then sat idle until the recall call hit the wall.
  - **Recall-path instrumentation
    (2026-05-09; recall, not warmup, owns the latency tail).**
    `DAECORE_PROFILE_RECALL=1` env-gated stderr emission distinct from
    `DAECORE_PROFILE_WARMUP=1` (separate cardinality concern: warmup
    fires once per process; recall fires per call). Distinct prefix
    `daecore recall profile:` so traces grep apart cleanly. Stages:
    (a) MCP wrapper layer in `_make_recall_tool` —
    `cache_hit` / `cache_miss` markers (no duration), `query_embed`,
    `search_total`, `format`, `total`. (b) `searcher.hybrid_search`
    inner stages — `search_dense`, `search_bm25`, `search_fusion`
    (per-lane accumulators summed across query variants),
    `search_paraphrase_route` marker (no duration; fires when the
    paraphrase router takes the early dense-order return),
    `search_rerank` (only when `DAECORE_RERANK_MODE` in
    `('replace','merge')`), `search_build`. `_profile_recall`
    helper duplicated identically in `server.py` and `searcher.py`
    so library code (searcher) doesn't import `server`. 6 new tests
    in six recall-profile tests pin silent-when-unset,
    silent-when-warmup-only-set (env-cross-talk guard),
    emit-timed-stage, emit-marker-stage (no-duration form),
    searcher-module-helper-exists, searcher-silent-when-unset.
    Live trace validation captured: 26ms search-internal on
    representative natural-language query (18ms dense + 6ms bm25 +
    0ms fusion + 1ms build via paraphrase-route early return);
    72ms total including embed. Steady-state recall is 30× under
    p95<3s. **The 766s production hang is therefore
    transient/pathological** — not steady-state. Next time it
    reproduces with `DAECORE_PROFILE_RECALL=1` set, the missing
    end-of-stage timing names the surface that hung. Sweep:
    523 passed / 1 skipped (was 517/1 → +6 recall profiling tests).
      - **Refinement found during review:** `merge_from`
        now recomputes `record.id` after stamping `scope` so legacy
        `scope=None` records rekey under the post-stamp id; without
        rekey, a subsequent agent write with the same `(content, tier,
        scope)` would miss dedup and create a duplicate. Migration
        merge also switched to the recorded **content-hash dedup**
        contract so cross-scope content
        unions into one home record with `migration_alternate_scopes`
        rather than fragmenting into N records. Agent writes via
        `Daecore.remember()` after migration retain scope-as-identity
        semantic. New env-var guard `DAECORE_DISABLE_MIGRATION=1` for
        tests. Trap recorded in `docs/agents/logs/lessons.md` ("stamped
        fields in hashed identity must trigger rehash").
  - **Runtime hot-path cut: drop `transformers` from the runtime
    tokenizer path (2026-05-09).**
    The previous `embed_init.lora.imports` instrumentation pinned the
    actual 20m+ recall hang to one import: `from transformers import
    AutoTokenizer` inside `LoraOnnxEmbedder.__init__` — captured at
    1281578.0ms (21m 22s) on cold disk, 73,621ms (74s) even on warm
    cache. Root cause: the environment was on virtualized storage;
    `transformers` is 4454 files / 102 MB, and every file read went
    through the sync provider's filter driver, Defender real-time scan,
    and the Python import machinery. The combined path inflated import
    latency to minutes. `onnxruntime` import was 326 ms warm, isolating
    `transformers` as the expensive dependency. Swap:
    `lora_embedder.py` and `lora_reranker.py` now use
    `tokenizers.Tokenizer.from_file(<bundle>/tokenizer.json)` with
    padding/truncation read from the bundle's own JSON metadata
    (handles BERT-style `[PAD]` id=0 AND RoBERTa-style `<pad>` id=1
    without hard-coding either). Bit-identical input_ids /
    attention_mask / token_type_ids verified pre-merge on (a) n=86 live
    corpus chunks via SHA-256 hash equality, (b) n=20 query-prefix
    embeddings, (c) n=9 reranker `(query, passage)` pairs (RoBERTa
    correctly omits token_type_ids). 4 new tests in
    `LoraTokenizerSwapTests`: 2 source-grep guards (no `from
    transformers` in either module; `from tokenizers import Tokenizer`
    must be present) + 2 end-to-end smokes (skip if bundle missing).
    Live timing post-fix (warm cache): `tokenizers` import 23.8ms,
    `LoraOnnxEmbedder` ctor 2463ms, `LoraOnnxReranker` ctor 2902ms,
    2-text embed 141ms, 3-pair rerank 42ms. **208× speedup on warm
    cache (74s → 356ms for the import + tokenizer load); cold disk
    will be far more dramatic since the OneDrive + Defender amplifier
    no longer applies (1 file `tokenizer.json` instead of 4454).**
    `transformers` stays in `training/lora.py` for offline LoRA training
    only — never on the runtime hot path. Sweep: 542 passed / 1 skipped
    (was 538/1 → +4 new tests). The durable file sink
    at `~/.daecore/profile.log` is what made this diagnosis tractable —
    without per-stage trace, the hang would have stayed mis-attributed
    to "ONNX cold-start" or "DirectML JIT" forever.
  - **Reranker init per-stage instrumentation (2026-05-09).** With the
    default-off path fixed,
    but the user opted to investigate where the 6m46s cold-disk reranker
    load actually lives so the cost is understood (not just gated).
    Added `_emit_init(stage, dt_ms)` to `lora_reranker.py` (same dual-sink
    shape as `server._profile`: file sink always, stderr gated on
    `DAECORE_PROFILE_WARMUP=1`). Stages: `entry`, `provider_check`,
    `fastembed_import` (the `from fastembed.rerank.cross_encoder import
    TextCrossEncoder` line — heavyweight import that pulls HF + ONNX +
    deps), `factory_call` (the actual `TextCrossEncoder(...)` constructor
    — opaque inside fastembed, but isolated as one stage),
    `adaptive_wrap_total`, `nvml_init`, `total`. State line emits branch
    (`fastembed` vs `lora`), model id, provider list, and
    `gpu_available`. LoRA-bundle path (`daecore/...` model ids) gets
    `lora.imports`, `lora.tokenizer`, `lora.session_create` —
    `session_create` is the DirectML kernel JIT suspect for that path.
    Live trace (warm cache, fastembed branch, `jinaai/jina-reranker-v1-
    turbo-en` default model, providers=DML+CPU): `fastembed_import`
    759.8ms, `factory_call` 695.0ms, `nvml_init` 38.7ms,
    `adaptive_wrap_total` 734.0ms, `total` 1498.7ms. Cold disk projects
    to ~3m26s import + ~3m08s ctor = ~6m34s, matching the observed
    406909ms warmup cost from the file-sink trace 2026-05-09 (off by
    ~12s — within measurement noise for a 6+ minute cold start). When
    the user next reproduces on cold disk, the file sink at
    `~/.daecore/profile.log` will capture the breakdown unambiguously.
    No new tests — instrumentation is observability code with no
    behavior change in the disabled path (verified: with mode unset,
    profile.log shows 12 warmup lines, ZERO `rerank_init` lines).
    Sweep unchanged: 538 / 1 skipped.
  - **Gate reranker eager-load on `DAECORE_RERANK_MODE`
    (2026-05-09).** First trace from the file sink
    showed the source of the user-visible "766s recall hang": cold-disk
    warmup ran `searcher._init_reranker()` for ~7 minutes (Win11 +
    DirectML, trace shows `reranker_warmup 406909ms`) while a concurrent
    recall's `_embed("warmup")` blocked 294687ms on shared compute. Win
    #1 had already default-flipped rerank to opt-in (paired bootstrap
    on n=309 shows rerank == hybrid at K≥10 — agents consuming top-K
    don't feel the cross-encoder's MRR signal at agent-K), but the
    warmup path still eager-loaded the reranker model regardless of the
    runtime gate at `searcher.py:937-938`. Drift between feature gating
    and warmup pre-loading: pure waste in the common path. New helper
    `server._resolve_rerank_eager()` reads `DAECORE_RERANK_MODE` once and
    returns `(mode, eager)` where `eager` is True only for the modes
    `searcher.hybrid_search` actually consumes (`'replace'`, `'merge'`).
    `_track_rerank` short-circuits when `eager=False` and emits
    `reranker_warmup 0.0ms` plus a state line `state rerank_eager=False
    rerank_mode=off` so the trace stays unambiguous (skipped vs instant).
    Lazy-load via `searcher._rerank → _init_reranker` covers users who
    set `DAECORE_RERANK_MODE` later — first reranked recall pays the
    one-time load knowingly at point of use. **Effect:** with
    `DAECORE_RERANK_MODE` unset (the production default since the
    earlier default flip),
    warmup-total drops from 2502.7ms (warm cache) / ~7 min (cold disk)
    to 959.7ms (warm) / ~17.6s (cold) — embedder dominates. 6 helper
    unit tests for reranker eager loading lock the env-var
    contract (unset → skip, empty → skip, `replace`/`merge` → eager,
    case-insensitive, anything else → skip); integration coverage of
    the wiring left to live trace verification rather than fragile
    `_warmup` mocking. Sweep: 538 passed / 1 skipped (was 532/1 → +6
    helper tests). Live verification at `$TEMP/.../profile.log`:
    unset env → `reranker_warmup 0.0ms`; `DAECORE_RERANK_MODE=replace`
    → `reranker_warmup 1682.3ms` (warm cache; cold disk pays the
    DirectML JIT tax once if mode ever flipped).
  - **Durable file sink for profile instrumentation
    (2026-05-09).** Stderr-gated emission alone misses any
    real-world hang because Claude Code's MCP subprocess stderr isn't
    surfaced anywhere readable, and `/mcp` reconnect respawns
    `daecore-mcp` with the parent's launch-time env (so a post-launch
    `DAECORE_PROFILE_RECALL=1` never reaches the child). New
    `src/daecore/_profile_io.py` adds a side channel that
    appends every `_profile` / `_profile_state` / `_profile_recall`
    line to `~/.daecore/profile.log` regardless of the stderr env gate.
    Stderr emission stays env-gated as an independent control in case
    the file path itself is later suspected. Implementation: single
    held FD with `buffering=1` (line-buffered, every `\n` flushes);
    rotation at handle-open time at 10MB to a single `.1` backup;
    `DAECORE_DISABLE_PROFILE_FILE=1` opt-out;
    `DAECORE_PROFILE_LOG_PATH=<file>` override (tests redirect to
    tempdir; persistent capture can redirect to a custom location).
    Best-effort error swallow — instrumentation must never break the
    recall path. Per-call overhead bench (1000 invocations, Win11
    SSD): file-sink ON 12.9us p50; OFF 1.0us p50; net file-sink
    overhead ~12us per call ≈ 0.2% of the 72ms steady-state recall
    p50. Both `server._profile_recall` and `searcher._profile_recall`
    route through the shared sink; existing warmup and recall profile
    tests redirect to a temporary directory so
    test runs never touch production `~/.daecore/profile.log`. 9 new
    profile-file-sink tests pin always-on behavior
    (server + searcher + warmup + state + marker), disable opt-out,
    UTC timestamp prefix shape, oversize rotation, and path-change
    handle reopen. Live `_warmup` end-to-end verified: 11 timestamped
    lines land at the configured log path with shape
    `<UTC ISO-8601> daecore profile: <stage> <dt:.1f>ms`. Sweep:
    532 passed / 1 skipped (was 523/1 → +9 file-sink tests).
    **Effect:** the next 766s recall hang lands on disk
    automatically. The LAST `daecore recall profile:` line names the
    stage that completed; the NEXT stage (whose end-of-stage line
    never landed) is the suspect. Reading instructions in
    archived latency investigation notes.
  - **Scope note:** This release plumbs the write path's attribution channel
    (`_stamped_source`) but does not add an MCP write tool that exercises
    it. Server-side, no `@mcp.tool()` calls `Daecore.remember()` today —
    the channel sits idle until MCP write tools are available.
    Telemetry (read side / `queries.jsonl`) is meaningful as of this
    commit; cross-agent producer attribution is captured on every recall.

- **MCP `recall_X` default threshold lowered 0.35 → 0.20 (2026-05-08).**
  Affects all `_make_recall_tool` factory tools (the then-active lessons,
  errors, decisions, rules, skills, research, implementations, handoffs,
  docs-general, lessons-archive, and errors-archive recall tools).
  `recall_memory` and `prepare_brief` are on separate code paths,
  unchanged. Symmetric with `prepare_agent_context` (already 0.20).
  Score-probe diagnosis on the 11 organic zero-result lessons-recall
  queries from `~/.daecore/queries.jsonl` (n=22 organic of 126 total
  entries; rest are test-harness fixtures) found the genuine
  threshold-mistune band sits at cosine 0.22-0.28 — top-1 scores on
  q2/q3/q5/q8 with topically-aligned chunks. Predicted post-change
  outcome on the 11-query class: 7 surface ≥1 relevant chunk
  (q1, q2, q3, q5, q6, q8, q10), 3 still return zero with routing
  nudge (q4, q7, q11 — genuine topic gaps), 1 borderline (q9 surfaces
  one wrong-intent chunk at 0.21; routing nudge would have caught at
  0.22+ — manageable, address in future re-tune). Three of the eleven
  (q1, q6, q10) would not have been zero-result today even at 0.35
  because the corpus has grown since 2026-05-01 (q1's top match
  dated 2026-05-06, fired 2026-05-01) — index-staleness was a
  contributor to the historical "92% zero-result" rate, not just
  threshold. server.py:1055; 49 server tests + 437-passed sweep
  green. Lessons.md TRAP+PATTERN entries dated 2026-05-08 record the
  BGE-score-distribution-vs-`[0,1]`-intuition trap and the
  measure-before-tuning pattern.

### Changed

- **Production rerank default-flip ratified by K=20 / agent-consumption analysis (2026-05-08).**
  Earlier "opt-in" CHANGELOG entry described the design but the
  shipped code unconditionally invoked `_rerank` at the end of
  `hybrid_search`. This commit implements the gate the CHANGELOG
  promised. Evidence on `golden_set_v3_expanded_with_paraphrase.jsonl`
  (n=328 scored; new paraphrase stratum n=63):
  - **hit@20 (MCP `max_results` default) ties at 0.848** across hybrid,
    hybrid_rerank cap=20, and rerank pool=40. When rerank cap == K,
    output set is identical to fusion by construction; widening pool
    to 40 nets to zero overall (multi_hop +2.5pp offset by
    decision_rationale −2.4pp and error_resolution −4.0pp).
  - **Paired bootstrap on hit@5 / hit@10 hybrid vs rerank: both
    deltas straddle 0.** hit@5 Δ +0.013 [−0.032, +0.058]; hit@10 Δ
    +0.010 [−0.026, +0.045]. Statistical tie at K<20 too. Rerank's
    only durable non-noise benefit is MRR ranking inside top-K —
    agents reading the full top-K don't feel it; CLI /
    `max_results <= 10` callers do, and opt in via `DAECORE_RERANK_MODE`.
  - **Latency: retrieve p50 196ms → 17ms (11× faster).** No agent-
    visible recall change at the K agents consume.
  - **Paraphrase stratum surfaces the dominant failure mode.** Dense
    alone gives paraphrase hit@20 = 0.841 vs hybrid 0.730 — +11pp on
    the natural-question / paraphrase regime. Adaptive routing
    (paraphrase → dense, others → hybrid) is the queued follow-up.
- **Production rerank is now opt-in.** `hybrid_search` skips the
  cross-encoder by default and only invokes it when
  `DAECORE_RERANK_MODE` is set to `merge` (weighted RRF, weights
  `1.5`/`0.25`) or `replace` (legacy "rerank wins" semantics).
  Rationale: against the LoRA-encoded index, the rerank's value is
  query-type dependent — on the clean v3 set (n=60), `replace` mode
  improves MRR@10 by +15pp (0.406 → 0.559) driven mostly by multi-hop
  questions (MRR +29pp) and factual lookups (recall@10 +8pp), but
  costs recall@10 on pattern-recognition (-13pp) and
  decision-rationale (-11pp) types. On the canonical factoid set,
  rerank gains are within bootstrap CI. Latency cost is ~190× (3.1s
  vs 16ms p50). The hybrid-only default optimizes for the common case
  (low latency, no type regresses); operators who need the multi-hop
  / factual-lookup precision lift flip the env per-request. The
  `_rerank` method stays callable from the eval harness, so
  `pipeline=hybrid_rerank` keeps measuring the rerank lift regardless
  of the env. `DAECORE_RERANK_FUSED_WEIGHT` / `DAECORE_RERANK_MODEL_WEIGHT`
  tune the merge weights; `DAECORE_DISABLE_RERANKER=1` still
  short-circuits inside `_rerank` for back-compat.
- `daecore eval --unresolved` now defaults to `fail`. Unresolved expected
  substrings count as misses (included in the recall denominator)
  instead of being silently dropped from the metric set. `--unresolved
  skip` is still available for diagnostic runs that need the legacy
  behavior. Library callers of `run_evaluation` see the same default.
- `eval/golden_set_v2.jsonl` now points repairable expectations at the
  live source paths in the active corpus. Resolution failures dropped
  from 10 to 2; the two remaining failures reference memories that are
  not present in the live DB and are intentionally left visible.
- Internal code organization now keeps shared retrieval helpers,
  agentic maintenance/evidence code, MCP formatting, MCP prompts, and
  MCP result-cache state in focused modules instead of growing the CLI
  and MCP server entry points further.
- Added generated working / short / long memory records under
  `.daecore/memory/` with adaptive decay, reinforcement, conflict
  resolution, coactivation synthesis, `daecore remember`, `daecore brief`,
  and `daecore memory ...` lifecycle commands. Added `daecore memory eval`
  and `daecore memory export-training` so memory-specific retrieval tuning
  has measurable evals and labeled lifecycle data before any model
  retrain/custom-model claim. Memory eval now reports recall@k, MRR@k,
  NDCG@k, forbidden/stale/overload/candidate leakage, per-type
  breakdowns, and configurable gates; training export can emit a
  manifest-backed dataset with deterministic train/validation/holdout
  splits for future retriever/reranker tuning. Added `daecore memory
  bootstrap-golden` and `daecore memory baseline` so agents can derive a
  real generated-memory eval corpus and save a pre-training baseline
  report before any tuning attempt. Added MCP `prepare_agent_context`
  as a two-channel composer: canonical corpus retrieval and generated
  memory retrieval remain separate, memory lifecycle gates filter noisy
  candidates, and rendered context labels generated memory as lower
  authority than canonical source evidence. Added context-composition
  eval support for saved `prepare_agent_context(..., format="json")`
  bundles so golden cases can measure canonical-precedence and
  memory-noise failures directly. Added a small checked-in context
  baseline fixture under `eval/memory_context_*` covering Daecore mirror
  parity, embedder-metadata, adversarial-seed caveats, and overload
  suppression. Added `daecore memory capture-context` so the same context
  golden set can be scored against live current-index/current-memory
  bundles instead of only static fixtures.
- Added agentic conflict packets and guarded decision application via
  `daecore memory conflicts` and `daecore memory apply-resolution`, allowing
  the primary coding agent to reason about generated-memory conflicts and
  record its resolution evidence without mutating canonical docs.
- Added durable coactivation graph edges, graph-backed synthesis, overload
  intake probation for memory floods, per-memory content byte caps, and
  `daecore memory graph` / `daecore memory budget` / `daecore memory compact`
  reports for bounded self-maintaining generated memory.

### Added

- `EmbedderMismatchError` in `storage` plus a hard guard in
  `verify_schema` that compares the active embedder model id against
  the one recorded in `daecore_meta.embedder_model`. Same-dim embedders
  (BGE-base 768 vs LoRA fine-tune 768) live in different latent spaces;
  the prior `embedder_dim` check did not catch this and dense retrieval
  silently returned garbage. `DAECORE_ALLOW_EMBEDDER_MISMATCH=1` bypasses
  the guard for forensics on a known-mismatched corpus.
- `daecore eval` subcommand — scores recall@k / MRR@k / nDCG@k / hit@k /
  covers_all@k against a JSONL golden set with 95% bootstrap BCa
  confidence intervals. Emits `schema_version=1` JSON (or markdown via
  `--format markdown`); per-pipeline (`dense` / `hybrid` /
  `hybrid_rerank`); deterministic CIs under `--seed`. Adds the `[eval]`
  optional dependency (`scipy`).
- `DAECORE_DISABLE_RERANKER=1` — query-time toggle that skips the cross-
  encoder rerank step without rebuilding the index. Documented in
  `eval/baseline.json` and `eval/README.md`; now actually wired in
  `searcher._rerank`. Useful for measuring rerank lift on a single
  index.
- `daecore pull <namespace>/<name>[@<tag>]` — fetch + verify a LoRA
  bundle from a GitHub Release. Resolves via the GitHub API, fetches
  the SHA256-pinned manifest first, then the archive. Verifies every
  required file's hash before installing into
  `~/.cache/daecore/bundles/<ns>/<name>/<tag>/`; on mismatch the partial
  download is moved to a `.rejected/` sibling for forensics and the
  install path is left untouched. Default registry allow-list is
  `tuan-hg`; opt out with `DAECORE_ALLOW_ARBITRARY_BUNDLES=1`.
- `daecore publish <bundle-dir>` — publisher-only: stamps `manifest.json`
  into a bundle directory after a held-out recall@k lift gate (default
  `--lift-gate 3.0` percentage points over the base model). Fields
  recorded: SHA256 hashes (model.onnx + tokenizer + config + side-cars),
  base model id, LoRA hyperparams, training counts, corpus URL+SHA256,
  golden-set SHA256+size, eval point estimates. Refuses to write a
  manifest at all when lift is below the gate — a no-lift LoRA is
  worse than shipping nothing. Network upload (`gh release upload`)
  stays a separate step so CI can run it with scoped credentials.
- `daecore.inference.lora_bundle` module — public `BundleManifest` dataclass,
  `verify_bundle`, `pull_bundle`, `publish_bundle`, `assert_lift_gate`.
  `BUNDLE_SCHEMA_VERSION = 1`. Completes the bundle-schema hardening item:
  SHA256 hash-pinning for LoRA bundles. Trust chain: TLS to github.com authenticates the manifest
  URL → manifest's `sha256` entries authenticate every bundle file.
- Query decomposition for multi-hop hybrid retrieval: compound
  questions now keep the original query and add conservative subqueries
  for clear question-boundary / `and <WH-word>` clauses. CLI search,
  MCP recall tools, and `daecore eval` batch-embed those variants, retrieve
  per variant, dedupe/fuse candidates, then rerank once against the
  original query. `daecore eval` records `query_variant_count` per entry
  and a `query_decomposition` config flag so multi-hop by-type results
  can be interpreted against the active retrieval behavior.


### Documentation

- `docs/lora-bundles.md` — manifest schema (`schema_version=1`), trust
  chain, pull + publish recipes, lift-gate semantics, reproducibility
  field-by-field.
- `docs/ai-workflow-template.md` — the philosophy behind the
  `engineering-kb` template. Covers the four logical shapes a
  maintained AI knowledge corpus contains (live notes / resolved
  errors / decisions / operational rules), parser-to-shape mapping,
  per-shape failure modes, the archive-rotation threshold (~500
  entries / ~50 KB), and the golden-set bootstrap recipe. The
  *what* (the `[[sources]]` wiring) ships in `daecore init --template
  engineering-kb`; this doc is the *why*.
- README "Validated on a real corpus" block — surfaces the
  recall@10 = 0.95 number from the non-distributed engineering corpus and
  links the workflow-template doc as the structural reference.
- README badges for PyPI, CI, supported Python versions, and
  Apache-2.0 license. The GPU install path is now collapsed behind a
  details block so CPU-first users see the simple install path first.

### Fixed

- **Reranker allow-list support gate** (`storage.ALLOWED_RERANKER_MODELS`):
  removed `BAAI/bge-reranker-large` because FastEmbed's
  `TextCrossEncoder` backend does not support it. Added supported
  Apache/MIT alternatives (`Xenova/ms-marco-MiniLM-L-12-v2`,
  `jinaai/jina-reranker-v1-tiny-en`) and regression tests that require
  every allow-listed remote reranker to be both FastEmbed-loadable and
  free of non-commercial license markers. `BAAI/bge-reranker-v2-m3`
  remains out of scope until FastEmbed supports it or Daecore grows a
  separate backend; `jinaai/jina-reranker-v2-base-multilingual` remains
  opt-in because it is CC-BY-NC-4.0.
- **Live-reindex post-implementation patches** — five issues surfaced by
  a post-implementation review of the live-reindex diff:
  - **Empty-rebuild swap guard** (`server.py:_background_rebuild_and_swap`):
    the background rebuild path was `os.replace`ing the temp DB over
    the live DB unconditionally. `build_index_into` skips the
    `EmptyRebuildError` gate (caller is meant to manage atomicity),
    so a typo'd `[[sources]]` path or a missing-on-boot synced corpus
    dir during startup would silently wipe a populated index. Now
    captures the rebuild result, refuses the swap when chunk_count=0
    against a populated existing index, cleans up the temp file, and
    logs the cause. Override stays `DAECORE_ALLOW_EMPTY_REBUILD=1`,
    matching `build_index`'s gate.
  - **First-build serialization** (`server.py:_warmup`,
    `_get_searcher`): warmup's first-build branch and the lazy
    first-build path inside `_get_searcher` both called
    `build_index(config)` against the same DB without a shared lock.
    A tool call landing during warmup could trigger a concurrent
    `build_index`, racing on `chunks_fts` / `vec_chunks` UNIQUE
    constraints and leaving a partial index. Both paths now wrap
    the build in `_rebuild_lock` with double-checked locking, same
    ordering as `_background_rebuild_and_swap` and `refresh_archive`.
    The `SchemaMismatchError` recovery path inside `_get_searcher`
    was hoisted out of `_singleton_lock` to preserve `_rebuild_lock`
    → `_singleton_lock` ordering.
  - **Searcher cache invalidation** (`searcher.py:invalidate_caches`,
    `server.py:_apply_delta_event`): `SemanticSearcher._vocab_cache`
    is materialized from `chunks_fts_vocab` once and cached for the
    instance lifetime. After a delta inserted a chunk with a new
    term, `_query_definitely_misses` still reported the OLD vocab as
    authoritative and short queries containing only the just-added
    term short-circuited to empty results — the chunk was committed
    to SQLite but unretrievable until the next process restart. New
    `Searcher.invalidate_caches()` drops `_vocab_cache` without
    releasing the SQLite handle (in-place delta keeps the connection
    valid). `_apply_delta_event` calls it under `_singleton_lock`
    after every applied delta, alongside the existing result-cache
    clear.
  - **Graph references on delta** (`indexer.py:delta_update_for_file`):
    full rebuilds run `_populate_references` to extract cross-doc
    references; the delta path was deleting `chunk_references` for
    removed chunks but never re-extracting refs for new chunks, so
    users with `[graph] enabled = true` lost graph-pattern edges
    until the next full refresh. Delta now runs the same registry +
    pattern extraction inside the delta transaction. **Related fix:**
    when a file is deleted from disk, `chunk_references` rows where
    `dst_source_path` matches the deleted file are also dropped —
    full rebuild self-cleans these via reset, but delta did not.
  - **`.daecore/` in `.gitignore`**: per-repo index DB
    (`<repo_root>/.daecore/index.db`) and its sibling generated
    artifacts are now gitignored. Working trees no longer surface
    untracked corpus artifacts.
- **MCP startup timeout** (`server.py:run_stdio`): eager warmup now runs
  in a daemon thread so the stdio `initialize` handshake answers in
  <1s instead of waiting on embedder + reranker ONNX load + (worst
  case) full index rebuild. Codex's 60s `startup_timeout_sec` was
  tripping on Windows cold start with LoRA-merged ONNX models;
  Claude Code masked it via a longer default. Tool calls that arrive
  during warmup queue on `_singleton_lock` (same wait as lazy init);
  warmup duration is now logged to stderr on completion.

### Added

- **Live reindex** (`server.py:_start_file_watcher` + `indexer.delta_update_for_file`)
  — watchdog-driven incremental updates. When a `.md` file under any
  `[[sources]]` glob is created / modified / deleted during a session,
  Daecore re-parses and applies a chunk-level diff (insert new, delete
  missing, leave unchanged via content-hash) instead of a full rebuild.
  No manual `refresh_archive` required. Default ON; disable with
  `[live_reindex] enabled = false` in `daecore.toml`. Debounce default
  500ms; tune via `[live_reindex] debounce_ms`. The default install includes
  `watchdog>=4.0`. Watcher dies → `watcher_failed` event
  emitted to `~/.daecore/reindex_events.jsonl` so Console can show
  "live updates paused"; restart daecore-mcp to resume. First-match
  semantics on overlapping `[[sources]]` globs (full `refresh_archive`
  preserves multi-source behavior). Path normalization runs through
  the same `parsers.relpath` used at build time so DB-stored
  `source_path` round-trips against watchdog's OS-native event paths.
  Atomic per-file: DELETE + INSERT for one file commits as one
  SQLite transaction; meta `indexed_at` + `rebuild_nonce` bumped so
  next process start doesn't false-positive on `_index_is_stale`.
  Lock ordering: `_rebuild_lock` then `_singleton_lock` — same as
  the warmup-time `_background_rebuild_and_swap` and `refresh_archive`
  so concurrent paths can't race the swap. Watcher boots at the END
  of warmup (events queue on `_rebuild_lock` if a rebuild is still
  in flight).
- **Console live reindex visuals** (`useReindex`, `ReindexPulses`,
  `ReindexToast`) — Console now reacts to `reindex_event` SSE in
  real time. New chunks render a 600ms amber/gold (#e0c87f) ring
  pulse on the 3D brain at the chunk's position, with a 50ms
  stagger between siblings so adjacent inserts read as
  "near-parallel" rather than a 30-frame roll. Deleted chunks
  flash red opaque for 40% of their TTL then fade for 60% (1s
  total). Concurrent 3D animations capped at 20; burst floods
  (`git checkout`) skip the visual but still propagate to the graph
  on the next `index_rebuilt`. One themed toast per file change
  in the bottom-right (`docs/lessons.md` ▲ +N ▼ -M); 3s visible
  + 600ms fade; not clickable; stacks vertically when rare
  concurrent file changes overlap. Cyan-budget from the UI design budget
  preserved — recall activations stay cyan, reindex visuals use
  amber + red exclusively. Two independent InstancedMeshes for
  the rings so the cost stays the same as the existing Activations
  pattern.
- **`reindex_event` SSE** (`ui/sse.py`) — broker tails
  `~/.daecore/reindex_events.jsonl` alongside `queries.jsonl` and
  the index DB metadata. Each new line dispatches a typed
  `reindex_event` to all connected Console clients. Payload
  includes `inserted_ids` and `deleted_ids` so the frontend can
  pulse the affected chunks specifically rather than diff the
  graph client-side. Cursor initialized at EOF on broker start
  so historical entries don't replay as fresh events.
- **`query_log.reindex_log_path()`** — centralized helper for the
  reindex log location (override: `DAECORE_REINDEX_LOG_PATH`); used
  by the MCP server (writer) and the Console SSE broker (reader).
- **Synthetic mtime sweep on watcher start** (`indexer.files_modified_since_indexed`)
  — closes a race window: edits made between warmup completion (when
  `indexed_at` is bumped to "now") and `Observer.start()` would
  otherwise be lost because the FS event fired before the handler
  was registered. At watcher boot, the sweep walks all source globs,
  picks files whose mtime is newer than `indexed_at`, and replays
  them through the same enqueue → debounce → delta path as a live
  event. Logged to stderr when non-empty so the user sees what
  caught up.
- **`daecore doctor` checks for live-reindex** — two new rows:
  - `live-reindex` — WARN if `[live_reindex].enabled = true` but
    `watchdog` isn't installed (silent-degradation footgun: the
    config says yes, the runtime says no, edits aren't picked up).
    Suggests repairing the managed runtime with `daecore update --full`.
  - `source-globs` — WARN when two `[[sources]]` blocks resolve to
    overlapping files. Live-reindex uses first-match (the cheap
    delta path); `refresh_archive` walks all sources. The two paths
    diverge on overlap, so flagging it lets the user reconcile the
    config before drift surfaces.

### Performance

- **Parallel warmup ONNX init** (`server.py:_warmup`): embedder warmup +
  reranker init now run in two threads concurrently. Independent ORT
  session loads with no shared state — total warmup drops from
  sum-of-loads to max-of-loads (~3-5s saved on cold start).
- **Background rebuild + atomic swap** (`server.py:_background_rebuild_and_swap`,
  `indexer.build_index_into`): when the index is stale at startup, the
  rebuild now writes to `<index>.rebuild` while the existing snapshot
  continues to serve queries. On completion, a brief lock window closes
  the searcher, `os.replace`s the file, and clears the singleton so
  `_get_searcher` lazy-reopens against the new index. First tool call
  no longer waits on the rebuild — only on ONNX init (~5-10s) instead
  of init + rebuild (5-60s). New `_rebuild_lock` serializes background
  rebuilds against `refresh_archive` so the swap can't clobber a
  concurrent in-place build. Empty-rebuild guard does not apply to
  `build_index_into`; caller decides whether to swap in an empty index.
- **Multi-group term extraction** (`server.py:_collect_terms`): multi-capture-group patterns
  in `prepare_context_patterns` no longer drop silently. `re.findall`
  returns tuples for 2+ capture groups and the previous
  `isinstance(match, str)` arm dropped them entirely; pattern
  `(ADR|IDR)-(\d+)` against `IDR-007` now produces `007` instead of
  nothing. Takes the LAST non-empty group (most-specific) when a
  tuple is returned.
- **Schema verification** (`storage.verify_schema`): missing `chunks_fts` virtual table
  is now surfaced as `SchemaMismatchError`. Without this the searcher's
  BM25 lane silently degraded to dense-only on FTS corruption — ~10pp
  recall drop with no log line. Both readers and writers go through
  this check on first index access.

### Performance

- **§6.3 latency layer** — two cheap front-door gates on the hybrid
  retrieval pipeline. Both fail open: any condition that can't be
  verified (missing vocab table, edge-case tokenization) lets the
  full pipeline run.
  - **Vocabulary preflight** (`SemanticSearcher._query_definitely_misses`):
    short queries (≤5 tokens) whose terms are entirely absent from
    the corpus FTS vocabulary short-circuit to an empty result.
    Saves the ~100-250ms full pipeline cost on queries that
    couldn't possibly match. `_vocab` is materialized lazily from
    the existing `chunks_fts_vocab` virtual table — zero new
    storage. Long queries always pass through (off-topic noise
    words shouldn't gate retrieval).
  - **Reranker early-exit on weak fusion** (`searcher.hybrid_search`):
    if the top-3 dense scores are all below `0.30`, skip the
    cross-encoder rerank and return `[]`. The cross-encoder is
    50-200ms — the dominant per-query cost; running it when no
    candidate has reasonable dense affinity can't manufacture a
    good answer. Threshold sits at the typical `dense_threshold`
    callers pass, so candidates the user explicitly wanted are
    never dropped.
  - Verified against the in-tree golden set (179 scored / 209
    authored, after substring resolution): recall@10 = 0.9484
    (CI [0.92, 0.97]), point estimate matches the pre-6a smoke
    check on the same corpus state. **What's locked: recall
    non-regression.** The latency improvement itself is *by-design
    unverified on this corpus* — the early-exit fires on queries
    with no strong dense affinity, and the golden set is curated
    such that every scored entry has one. Latency win is by
    construction, not measurement, on this baseline.

### Security

- **MCP refresh authorization** (`server.refresh_archive`): the only WRITE tool exposed
  over MCP now defaults to refusing the call. A prompt-injected agent
  could otherwise spam rebuilds (DoS) or coerce a refresh against an
  attacker-controlled corpus snapshot. Set `DAECORE_MCP_ALLOW_REFRESH=1`
  in the environment that launches the MCP server to opt in. CLI
  `daecore refresh` is unaffected — that path runs as the user, not the
  agent.
- `BundleManifest.from_json` now rejects path-traversal-shaped keys in
  `manifest.sha256` (`../etc/passwd`, `subdir/x`, absolute paths,
  Windows `..\\` sequences). A hostile manifest could otherwise coerce
  `verify_bundle` into hashing arbitrary files outside the bundle dir
  — read-only side channel, but a real trust-chain break.
  `_extract_tar_gz` already enforced the equivalent guard on archive
  members; both paths are now negative-tested.

### Changed

- `[training]` extras modernized: `transformers` 4.45.2 → 4.57.6 (latest
  4.x), `peft` 0.13.2 → 0.19.1, `sentence-transformers` 3.4.1 → 5.4.1,
  `optimum` 1.24 → 2.x, `tokenizers` 0.20 → 0.22, `datasets` 2.x → 3.x.
  transformers held at 4.x by a three-layer ecosystem block on 5.x for
  BERT-family models: (1) `optimum-onnx 0.1.0` hard-pins
  `transformers<4.58`; (2) transformers 5.x `BertModel.forward()`
  collides with the legacy `torch.jit.trace` positional dispatch via the
  output-capturing decorator chain (the `use_cache` collision); (3)
  transformers 5.x's `masking_utils.sdpa_mask` does dynamic shape ops
  that defeat both the legacy tracer AND the dynamo exporter — the
  strict path fails on the mask helper, while `strict=False` silently
  ignores `dynamic_shapes` and specializes inputs to the trace shape.
  Bump in lockstep when either optimum-onnx ships 5.x-compat OR
  transformers' mask helpers become export-friendly OR torch.export's
  strict mode handles `sdpa_mask`.
- `lora.py:_train_lora` now holds a direct reference to `peft_model`
  for `merge_and_unload()` instead of going through `model[0].auto_model`.
  Sentence-transformers 5.x restores `auto_model` to the inner BertModel
  after training; the old indirect access raised
  `AttributeError: 'BertModel' object has no attribute 'merge_and_unload'`.

## [0.1.0]

Initial public release.

### Background

Daecore originated as a local development-memory tool and is now packaged
as a standalone OSS project. The hybrid-retrieval pipeline, atomic-build
defenses, schema-mismatch read path, and MCP per-source tool registration
were hardened through day-to-day use before this v0.1.0 release landed
publicly. The public history starts here, but the project does not.

### Added

- Hybrid retrieval pipeline: BM25 (FTS5) + dense (sqlite-vec) + RRF/TM2C2 fusion + cross-encoder rerank.
- Local-only SQLite single-file index. Default: `<repo_root>/.daecore/index.db` (per-repo so two checkouts can never share an index by accident); override via `[index].path` or `DAECORE_INDEX`.
- 4 built-in parsers: `markdown_section`, `markdown_h1_h2`, `bullet_lessons`, `bullet_errors`.
- 6 init templates: `default`, `python-package`, `js-monorepo`, `engineering-kb`, `ml-research`, `obsidian-vault`.
- 6 scaffold-mode starter docs (`lessons`, `decisions`, `how-to`, `glossary`, `runbooks`, `changelog`) with parser-explaining headers.
- 8-command CLI: `init`, `setup`, `refresh`, `search`, `stats`, `doctor`, `bootstrap-golden-set`, `train`.
- `daecore init --ai` dual-persona heuristic (sparse vs existing workspace).
- `daecore doctor` health check (10 checks, exits 1 on FAIL).
- `daecore bootstrap-golden-set` for building eval/training data (interactive prompts by default; pass `--no-prompt` for scripted use).
- `daecore train` BYO-LoRA fine-tune pipeline (resolve → mine_neg → train → export); ~8 min on consumer GPU; +5pp recall@10 typical lift.
- MCP server with auto-registered `recall_<source>` tools per `[[sources]]` plus generic `prepare_context`, `refresh_archive`, `health`.
- Schema versioning + `SchemaMismatchError` for non-destructive readers.
- Atomic `build_index` (backup-and-restore on Windows EBUSY).
- Source-path containment (escape hatch: `DAECORE_ALLOW_OUTSIDE_REPO=1`).
- Embedder/reranker model allow-list (escape hatch: `DAECORE_ALLOW_ARBITRARY_MODELS=1`).
- Config-aware staleness via `Config.index_signature()`.
- MCP input clamps: query length 4000 chars, threshold `[0, 1]` rejecting NaN/Inf, max_results `[1, 100]`.
- FTS5 sanitizer split-on-non-word (so `IDR-007` → `IDR OR 007` survives the unicode61 tokenizer).
- Reranker retry-with-backoff (60 s) — single transient blip no longer permanently disables.
- `setting-up-daecore` Claude Code skill bundled in the repo for guided host wiring.

### Documentation

- `README.md` — quickstart + CLI overview + doc tree.
- `docs/quickstart.md` — 90-second walkthrough.
- `docs/why-daecore.md` — 5-minute "what problem does this solve."
- `docs/configuring.md` — every `daecore.toml` field, every parser, every env var.
- `docs/building-a-golden-set.md` — schema, minimum-size argument, type taxonomy.
- `docs/fine-tuning-lora.md` — when to train, cost, eval methodology, "skip the LoRA" rule.
- `docs/troubleshooting.md` — cryptic-error → fix table.
- `docs/ARCHITECTURE.md` — durable architecture description (replaces `STATUS.md`).
- `LIMITATIONS.md` — explicit non-goals.
- `LICENSE`.

### Agentic maintenance

- `daecore explain` for retrieval provenance and evidence contracts.
- `daecore maintain` for report-only memory health checks, with `--apply-safe` limited to generated artifacts.
- MCP workflow prompts for maintenance, branch review, debugging, feature planning, and release checks.

### Performance envelope (~2,500 chunks)

| | CPU | DML / CUDA |
|---|---|---|
| Cold rebuild | ~7 min | ~50 s |
| Warm rebuild (≤10 changed chunks) | ~3-5 s | same |
| Warm query (hybrid + rerank) | ~1.5 s | (query-path stays on CPU) |

### Known limitations

See [limitations](docs/limitations.md). Summary: single-user
local-only, English-only embedders by default, ~50K-100K chunk
practical ceiling, no pre-trained LoRA distribution, markdown only.
