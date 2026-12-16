# Changelog

Changes you would notice in Daecore, newest first. Releases are numbered 0.3.N;
a breaking change can ship in any of them and is listed first, under Breaking.

<!-- towncrier release notes start -->

## 0.3.7 — 2026-12-16

### Security

- Daecore now stops using a cached data folder location if a second hard link appears on the file that records it. Open agent connections can resume after the file is repaired.

### Added

- After a CUDA search, the `health` tool shows whether Daecore ranked the results with the faster combined operations (`fused_cuda`) or the original model graph (`original`).

### Changed

#### Installation

- On Windows, `daecore uninstall --purge` reports any connection files an open chat still holds. Close your agent apps before a purge to remove those files too.
- `daecore update --source` finds Rust installed by rustup or Core even when it is missing from PATH. Changes to app packaging or license text no longer force a Relay rebuild.

#### Memory

- Checking saved memories for missing code references is faster and uses less RAM in large workspaces.
- Filtering memories by file is faster in `browse` and uses less RAM in both `browse` and `fetch_stats`.
- Saving a memory takes less time while Daecore cleans up old file lists.

#### Documents

- Daecore uses less RAM to prepare documents for indexing. Searches take priority and finish faster, though frequent searches can slow file preparation.

#### Search

- Daecore ranks search results faster and uses less GPU memory when it can combine calculations and skip temporary copies.
- When `recall` returns several memories from a large collection, it looks up their code reference warnings faster.

#### System

- Automatic index rebuilds can reuse the model already loaded for search, reducing GPU memory use.
- Search and indexing can now share one copy of the embedding model's vocabulary to save RAM.

#### Integrations

- Agent connections now use the Rust relay, including `daecore-mcp`. After the first update, reconnect once or restart your agent app if it still uses the old command.

### Fixed

#### Search

- Fixed a problem that made Daecore skip reranking after some source updates. If the faster CUDA operations cannot load, Daecore now uses the original reranker.

#### Integrations

- If the service loses its reply while connecting an agent, retrying no longer counts the same connection twice or keeps Daecore running longer after the chat closes.

## 0.3.6 — 2026-12-14

### Breaking

- When citing a file from an unregistered Git worktree, use an indexed `target_id` or an absolute `target_path` in a registered checkout. Relative paths are refused because the two copies can differ.

### Changed

#### Memory

- Daecore can reuse verified agent memory passages across restarts. In a Windows test, it checked 370 unchanged files about 90% faster after the first sync.
- Daecore keeps less RAM in use after syncing agent memory. In a Windows test with 370 files and searches running during sync, the service held about 28% less private RAM afterward.
- MCP `recall` and `daecore search` now return only ranked matches. The separate `pending` list and the `pending_projection` field in search JSON are gone. Use `inspect` with the ID from `remember` to read a new save immediately.
- New memories can become searchable sooner. Daecore can start indexing a save while `remember` finishes looking up related memories.

#### Search

- In an unregistered Git worktree, search now uses the verified main checkout's index and names the project. New memories use that project's origin, including for `daecore forget --workspace`.

#### System

- On Windows, each new Daecore Agent Connection used about 18 MiB less private RAM in local tests. Existing connections pick up the savings when the agent reconnects after an update.

#### Integrations

- Agents spent about 40% less time listing Daecore’s tools in local Windows tests. Each request now skips an unnecessary read of the system certificate store.

### Fixed

#### Memory

- An absolute citation path that misses its file can no longer silently cite another file with the same name. Use the exact indexed path or the document ID.
- New memories can appear in ranked search during a full refresh when the current index uses the same embedding settings. Previously they could stay pending until the refresh finished.

#### Documents

- On Windows, Daecore can read PDF, Word, PowerPoint and HTML files again after an update to 0.3.5 left the document reader paused even after a restart.

#### Search

- Automatic backups wait for a quiet period before starting. In a Windows test during a full refresh, p95 latency for new searches fell by about 56%.

#### Integrations

- On Windows, an agent could be asked to retry while Daecore still had time to reply. The connection now stays open until the deadline if the timer wakes early.

## 0.3.5 — 2026-12-13

### Added

#### Documents

- When you add a workspace, each file becomes searchable as it finishes indexing. Searches tell you while coverage is partial. Completed files stay searchable if indexing stops.

#### System

- On Windows 11, expand **Daecore** in Task Manager to see the service and its workers by role. Agent connections can appear separately. Linux process lists can show `daecore-host` and `daecore-relay`. Some systems still show Python.

### Changed

#### Installation

- A new version number alone no longer makes an update load and test the models again. Daecore still verifies the model files and checks that the previous test applies to your setup.
- Updates can skip a second row-by-row check when a test search leaves the index unchanged. In a Windows test with 28,783 passages, the checks around that search ran about 14% faster at the median.

#### Documents

- Daecore can prepare the next file while indexing when memory allows. With all indexing changes combined, one Windows GPU rebuild of 28,783 passages ran about 40% faster.

#### Search

- Daecore now looks up file paths directly when links differ in capitalization. In a Windows test, Daecore counted 1,510 unlinked memories about 35% faster.
- When Daecore ranks results on the CPU, it warms the ranking model with fewer sample passages so the first search can start sooner.

#### System

- Daecore status counts each process once and labels incomplete RAM totals. For scripts, `daecore status --json` now uses schema 28 and reports the combined reading in `daemon.process_memory.total`.

### Fixed

- Indexing no longer stalls for minutes when a document has many consecutive blank lines near the top.
- If a background update takes the index after `daecore sync` checks a workspace, sync now waits its turn while processing files. Previously it could stop with `deferred` and ask you to run the same command again.

## 0.3.4 — 2026-12-11

### Changed

- In automatic mode, `daecore update` now compares GPU and CPU speeds if no timing is available or the GPU, driver or runtime changes. It may download GPU software and switch devices even on the current version, while explicit device choices stay in effect.

### Fixed

#### Installation

- After an uninstall, `daecore setup --accelerator` now asks you to run `daecore setup` before changing devices.
- If you reinstall in a different folder, setup now points you back to the folder where uninstall kept your memories. It stops if it cannot read the recovery record.
- Setup and uninstall keep unrelated edits to agent settings and stop if you changed the Daecore entry after review, even when uninstall resumes. Files with duplicate JSON keys or invalid TOML stay untouched.
- On macOS and Linux, `daecore uninstall` no longer mistakes temporary file activity for a replacement of your Daecore folder.
- `daecore setup --check` now inspects agent connections without resuming interrupted maintenance.
- `daecore update` no longer times out waiting for sync to pause when Claude Code or Codex saves a memory file during the update.

#### Memory

- Agent memory sync now clears a file’s read error as soon as it can read the file again or confirms its deletion. It stops retrying every five minutes when only you can resolve the problem.
- If Claude Code or Codex memory fails to sync, `daecore status` and `daecore sources` now explain why. The `health` tool reports the number of failures without sharing file paths.

#### Search

- When a sample has no usable keywords, `daecore doctor` now reports the keyword test as skipped and still checks search by meaning.
- `daecore search -v` now shows when the ranking model reordered keyword matches. These results were previously labeled “keywords only”.

#### System

- Long background checks no longer leave gaps in the event log by blocking new entries while they read older ones.
- `daecore status` no longer brings back a resolved update error when command history fills up. A successful model download alone no longer hides a failed software update.
- `daecore status` now warns when it cannot verify the latest update result, so an older result cannot be mistaken for the current one.

#### Integrations

- If the launcher cannot find a usable installation, `daecore status --json` and `daecore doctor --json` now return the repair command in `blocker.action` and exit with code `1`.

## 0.3.3 — 2026-12-11

### Changed

- Search now tries to rerank 25 results when all 50 would take too long, then returns the initial order if time is still short.
- `daecore status` now reports slower searches without prompting for a new GPU timing run on slowdown alone.
- `daecore update` now says “Repaired” after rebuilding the same version and shows the old and new versions after an upgrade.
- `daecore update` now shows which version the package index offered, including when Daecore keeps a newer installed version.

### Fixed

- An update that cannot clean up a failed installation now names the folder left on disk alongside the original error.
- Daecore now leaves quarantined search indexes closed and automatically cleans up the harmless files earlier releases left beside them.
- Disk measurements now resume in the background on large installs, and status keeps the last complete total and date while the next scan runs.
- Setup and updates now retry when Windows briefly locks the document reader, so a short lock no longer pauses document reading.
- `daecore restart` now gives a busy service more time to answer its health check and retries a missed identity challenge before stopping it.
- `daecore update` now exits with code 4 and asks you to run `daecore setup` when a previous uninstall still blocks startup.


## 0.3.2 — 2026-12-11

### Added

- `daecore status` shows why setup kept the GPU or the CPU and when to time it again, as `acceleration_check` in JSON.
- `daecore update` says to run `daecore setup --accelerator auto` when setup's GPU timing no longer holds.

### Changed

- Automatic setup switches to a GPU when it ranks results clearly faster than the CPU. Inconclusive timing keeps the current route.
- `daecore doctor` treats a CPU that setup timed faster as expected, and names a refused GPU driver or an old timing.
- `daecore restart` says why it refused and what to run, such as `daecore setup` after an uninstall.
- `daecore status` names an uninstall that blocks startup, with its fix, and as `startup_block` in JSON.
- `daecore status` says automatic sync starts with Daecore while the service is not running.

### Fixed

- Agent memory kept by an uninstall syncs again with its notes when its folder is reconnected, instead of failing.
- Model installation keeps checking saved labels while Daecore warms up, so it can report when labeling finishes.
- Search on a slow device now answers in time, reranking the top 30 or keeping search order, instead of timing out.
- Searches that keep timing out now show in `daecore status`, Doctor and agent health, without a retry hint.
- Setup lets a keep-memory reinstall start again after a reboot when only GPU acceleration did not finish.
- Setup now keeps what an agent app such as Claude Code saves to its settings file during setup, instead of failing.
- Setup shows why a GPU failed its check, such as a refused driver, instead of garbled, cut-off text.
- `daecore doctor` names what the background agent memory sync could not import, and why.
- `daecore doctor` reports when an uninstall keeps Daecore from starting, instead of passing it.
- `daecore doctor` tests search on an installation that holds saved memory but no workspace.
- `daecore search --json` now shows which ranking method served the reply in each workspace passage's evidence.
- `daecore setup --accelerator` and `--guide` say to drop `--yes`, which neither needs.
- `daecore setup --check` works after a keep-memory uninstall and names `daecore setup` as the fix.
- `daecore status` stops showing a failed update once a later setup or update succeeds.
- `daecore sync` no longer suggests syncing again for agent memory only you can resolve.
- `daecore uninstall` finishes and keeps the change when an agent app saves its settings file meanwhile.
- `daecore update` works after a keep-memory uninstall and names `daecore setup` as the next step.


## 0.3.1 — 2026-12-10

### Added

- One-line installers for macOS, Linux and Windows install uv if it is missing, then Daecore, and put `daecore` on PATH.
- `correct_memory` replies to a retirement whose reason names a current memory with how to link the two.
- `daecore forget undo` and `forget status` now take the short request ID the screen shows, such as `fg_3f9c0d2e8a7b41c6`.

### Changed

- Approvals with no terminal to answer now fail with `no terminal to ask on; pass --yes to approve without asking`, in JSON too.
- Changes inside a folder Daecore never reads, such as ignored build output or `.git`, no longer make Daecore rescan the workspace or check each file.
- Command screens now share one look: each plan as aligned rows, one question that names it, and one plain verdict.
- On macOS, Daecore now signals a process it must stop, after checking its start time. Before, it only waited for the process to exit.
- Setup now checks memory before it downloads the models, and warns or refuses when there is too little.
- Setup on a new device now connects agents and syncs their memory only after the models pass their check.
- Sharing between agent apps in `health` and `daecore memory health` now counts the same 30 days as the returns beside it.
- `correct_memory` takes a saved memory as `replacement`, by id, and links the two; `replacement_revision` is removed.
- `daecore doctor --json` now gives each `action` fix text in the words Doctor's screen uses.
- `daecore doctor --json` reports a Daecore without its own runtime as `decoder_level_unmanaged`, not `decoder_level_unverified`.
- `daecore doctor` now names what to do for 16 more problems, in its fix lines and in the `action` agents read.
- `daecore forget` now asks y/N instead of a typed sentence, since its 24-hour undo can take back a mistaken yes.
- `daecore memory correct` now exits 1 when its question is answered no or cannot be asked, as every reviewed plan does.
- `daecore sources --json` reports an unscanned workspace as `no file scan has been recorded for this workspace`.
- `daecore status` now reports `needs attention · setup not finished` until the models pass their check.
- `daecore uninstall` now also removes the `daecore` command, through the uv or pipx that installed it.
- `health` and `daecore status --json` give waits in whole milliseconds: `retry_after_ms` and `oldest_pending_ms` replace the `_seconds` fields.
- `health` no longer counts every indexed passage on each call; it checks the index's layout directly.
- `health` now leaves out what needs no action, such as zero counts, empty windows and the detail of a model route that works.

### Fixed

- On macOS, PDF, Word and PowerPoint files are now read: the confined document decoder no longer stops itself as it starts.
- On macOS, a helper that exits just as Daecore stops it no longer turns into a cleanup error.
- On macOS, keeping memories at uninstall no longer deletes a memory folder whose name differs only in letter case.
- On macOS, two Daecore processes creating the same lock file at once no longer fail one of them with a missing-file error.
- Setup and update now try a model download again when the network drops for a moment, instead of failing at once.
- Setup now repeats its final checks once if the memory store changes or a check detects that its inputs changed.
- Classifier installation now gives a busy service time to answer its health check and counts labels saved while it waits.
- Setup's model check now waits for free memory and tries again, instead of failing setup.
- The service now starts on Windows without a minutes-long stall, or fails within seconds with the reason when Windows does not answer.
- The service now waits for free memory when it starts, instead of failing until it is restarted.
- `daecore add` now waits for Daecore's own index update to pause, instead of failing to index the new workspace.
- `daecore doctor` says the credential store did not answer, instead of blaming another task, when it cannot read the encryption key.
- `daecore status` now stops counting an agent app's cut-off session within 30 seconds, instead of up to 90.
- `daecore sync` now names a fix that works for a missing, unreadable or half-removed workspace, and says it once.
- `daecore sync` now waits for Daecore's own index update to pause, instead of stopping with "deferred" just after Daecore starts.


## 0.3.0 — first public release

The first public release of Daecore. No earlier version was published, so
there is nothing to upgrade from: the [README](README.md) shows where to start.
