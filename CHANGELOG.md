# Changelog

Changes you would notice in Daecore, newest first. Releases are numbered 0.3.N.
A breaking change can ship in any of them. It is marked (breaking) and comes
first under Improved.

<!-- towncrier release notes start -->

## 0.3.18 · January 1, 2027

### New

- Added a way for your own scripts and agents to use Daecore. Setup now keeps a connection file for them, and the [guide](https://github.com/tuan-hg/daecore/blob/main/docs/programs.md) has a complete Python example.

### Improved

- Changed `remember` to save a memory even when some of its citations are refused. The reply names each citation it left out, says why, and gives the call that adds it once it is repaired. Before, one bad citation refused the whole save.
- Improved `remember`, `correct_memory` and `update_citations` when a citation is refused. The reply now names every citation at fault, not only the first. For a quote that stands in several places, it offers whole citations for the agent to pick from, such as the right heading.
- Improved how long `daecore add` takes for a new folder when you already have an index. The files now go straight into that index, so Daecore no longer copies and checks all of it first.
- Improved how long `daecore refresh` and other commands that copy the search index take. They rewrite far less on the disk, and read a finished copy in full only once to check it.
- Improved the instructions Daecore adds to your agents' own instruction files. They now also ask agents to save that something doesn't exist, and to say what is missing when nothing fits instead of answering with something similar.
- Improved what agents learn from an exact search that finds nothing. The reply of `browse` now says that none of the memories or passages it searched contains the words, and asks the agent to report that instead of answering with something similar.

### Fixed

- Fixed Daecore not starting, and nearly every command failing, after `workspaces.toml`, its list of your workspaces, was damaged or deleted. Daecore now uses its last good copy and puts the file back. An edit it cannot read is undone and kept in `workspaces.damaged.toml`.
- Fixed Daecore sometimes not starting on Windows for up to 15 minutes after an earlier start had failed or been interrupted.
- Fixed Daecore starting over each time an agent app or program gave up before Daecore was ready and tried again, so one that waits only a few seconds never connected.
- Fixed PDF, Word, PowerPoint and HTML files staying unread on Windows after someone deleted, moved or restored Daecore's folder by hand. Daecore now sets up the sandbox for these files again at its next start.
- Fixed `daecore add` and an index repair in `daecore setup` showing nothing on a terminal while they build the index. Both now name each step and how long it has run, such as copying, saving and checking the index, and so do `daecore refresh` and other commands that build it.
- Fixed `daecore add` counting only the first file in its result, such as `2 files · 1 new` after it indexed two new files. It now counts them all, and the line that says your agents can already search the first files stays on screen.
- Fixed `daecore doctor` and the `health` tool when Daecore cannot use its list of workspaces, `workspaces.toml`. Doctor blamed the settings file, and now names the list, the place in it and the repair. `health` said "healthy" while tools refused documents, and now names the problem.
- Fixed `daecore doctor` not saying why Daecore cannot read PDF, Word, PowerPoint and HTML files, although setup and update refer to it for the reason. It now names what stopped the setup of their sandbox, such as a folder to move away.
- Fixed `daecore uninstall` and `daecore relocate` stopping every time on Windows after Daecore's folder was deleted by hand and set up again, or a version in it was deleted. They now go on when something they would remove is already gone.
- Fixed a memory's citation of source code that stayed `current` after the quoted line was edited, because the same words also stood elsewhere in the file. It now reads `changed` and shows both wordings, as long as the text on either side still shows the place.
- Fixed an agent app that connected in the last moments of an update being told to stop the program on Daecore's port. It now connects at once and gets its tools when the update has finished.
- Fixed first `daecore setup` sometimes failing with "no version of daecore" when Daecore was installed within minutes of its release. Setup now uses the release that the installer just found.

## 0.3.17 · December 31, 2026

### New

- Added `daecore sources --ignore` and `--declare`, which save an ignore pattern or a declared file or folder in the settings of a workspace and show which files that changes, so you no longer edit its section of `daecore.toml` by hand.

### Improved

- Improved how soon Daecore answers after you restart the computer or sign out. It now closes saved memory when your session ends, so the next start need not check all of it before the first answer.
- Improved the comment above a workspace in `daecore.toml`, which now names the new folder after the workspace moves.
- Improved the speed of every tool call in installations where memories have been [erased](https://github.com/tuan-hg/daecore/blob/main/docs/erasure.md), most of all when several calls run at once.

### Fixed

- Fixed Daecore calling the right encryption key wrong while another program, such as a backup tool, held one of its files. When it starts, it now waits a few seconds for the file. Commands name the file and say to try again.
- Fixed Daecore locking everything and blaming your encryption key when it started with a damaged search index. It now starts, and every tool names the repair, `daecore refresh --all`. Tools work again after that without a restart.
- Fixed `daecore add` refusing a whole project because of one folder it could not open or one file name it could not use. It now indexes the rest and names what it left out before it asks. With `--json` the list is under `not_read`.
- Fixed `daecore setup` stopping with "Workspace repair could not be planned" while any added workspace held a folder it could not open. Setup now updates everything it can read and keeps earlier search results from that folder.
- Fixed an agent's call, such as a save, looking refused when Daecore was turned off before the reply arrived. The call may have worked, so the agent now hears that no answer came and that it should retry.
- Fixed interrupted uninstalls that could never be finished: the suggested `--dry-run` always failed, and a damaged record or a half-deleted memory folder blocked every command. Stopping before anything is removed now leaves Daecore usable.
- Fixed plain `daecore uninstall` deleting your memory after an interrupted `daecore uninstall --purge`. It now keeps memory that is still complete, and always shows what it will remove and asks before it deletes anything.
- Fixed saved settings and other small files that Daecore had just changed possibly going back to their previous version on Windows after a power loss.
- Fixed updates, imports, restores and moves of Daecore's folder stopping with an error when the computer's clock was set back while they ran.
- Fixed your agent app's log not saying why Daecore is missing when another program uses its port, or when Daecore first finishes an interrupted update or restore. It now names the reason and the command to run.

## 0.3.16 · December 29, 2026

### Improved

- Changed what the search index stores, so that counts, word searches and undo stay fast as it grows. `daecore update` rebuilds the index once and reuses the model results it already holds for unchanged passages.
- Improved `browse` with a `links` condition that names what a memory cites. It now lists the citing memories on the first page, where it could take many nearly empty pages before.
- Improved `fetch_stats` and `browse` on large indexes. With a million passages, counting passages or files, adding up their sizes and listing them by size now takes seconds, where many of these calls ran out of time.
- Improved `fetch_stats` grouped by link target, and the citation review in `health`, on large memory stores. With 20,000 memories they take about a third of the time.
- Improved `recall` on large indexes right after a save, and when it is limited to files or to memories.
- Reduced memory use on computers that run the search models on the processor by unloading them after 30 minutes without use. The next search takes a few seconds longer. `model_idle_minutes` changes the time.

### Fixed

- Fixed Daecore staying locked on Linux when an agent app such as Hermes started it without the address of the desktop's session bus.
- Fixed `browse` returning an empty page and a `cursor`, again and again, when it looked for a word in whole files of a large index. It now lists the files on the first page.
- Fixed `browse` returning empty pages, each with a `cursor` that started over, when it ran out of time before the first item. It now reports `read_incomplete`.
- Fixed `daecore sources` telling you to run `daecore sync` for a workspace whose folder is missing, unreadable or half removed. It now names the fix that helps.
- Fixed `daecore sync` failing for all agent memory after you removed, moved or re-added a workspace, or added a folder that holds two connected projects. Adding a parent folder also no longer syncs Claude Code memory you had disconnected or refused.
- Fixed `daecore sync` failing on every run once its list of found agent memory folders was damaged; the next sync now makes a new list. `daecore doctor` now also says when the service cannot look for new agent memory folders.
- Fixed `inspect`, `browse`, `fetch_stats`, `explore_link` and saves reading a whole workspace to find one passage, file or memory. With about a million passages, one such call could take more than 30 seconds and end the Daecore service.
- Fixed `inspect`, `health`, `recent_context` and the steps after a save running past their time limit, which could end the Daecore service. They now stop in time and still answer.
- Fixed `revert_correction` running past its time limit when many files are indexed, which could end the Daecore service without saying whether the undo had happened. It now reads only the files that name the memory, and changes nothing if it still runs out of time.
- Fixed the advice when the file that records your agent memory connections is damaged. Daecore said to run `daecore sync`, which could not help. `daecore setup` now asks again which folders to connect, and their memories and notes come back.

## 0.3.15 · December 25, 2026

### Improved

- (breaking) Changed `daecore setup --host cursor` to `--host grok`, because Cursor is now named Grok Build. Use `grok` in your scripts and setup plan files. Agents that are already connected stay connected.
- Changed search to rerank up to 50 passages instead of 45, so a few more good ones can reach the results. Reranking takes about 10% longer.
- Changed the agent list in `daecore setup` to one line for each agent, which says whether its settings were found. `daecore uninstall` and `daecore relocate` name each slow step while it runs.
- Changed the backup that `daecore memory import` makes first to stay for seven days, so you can still undo your latest import then. The next automatic backup could replace it after six hours.
- Improved how fast Daecore indexes documents with an NVIDIA GPU: on the card tested, a full build of 200 files ran 56% faster. Daecore also holds 0.3 GiB less GPU memory. Your index stays valid, and search finds about as many useful passages. GTX 10 and older cards see no change.

### Fixed

- Fixed Daecore being unable to start again after an uninstall when the next `daecore setup` switched it to the GPU but failed at the last step of that change, even though every check passed.
- Fixed Daecore refusing an export, an import, a backup or the recovery of a stopped operation after an earlier one had died at a bad moment. Exports to the same folder stayed refused for good. Cleanup also no longer reports a failure for files that another Daecore process removed first.
- Fixed ONNX Runtime, which runs Daecore's models, recording usage events on Windows, such as model names and run times. Windows may send these to Microsoft. Only its version and the name and driver of your GPU or NPU are still recorded, each time it starts.
- Fixed PDF files that contain web links not being read on Linux, so their text was missing from search.
- Fixed `daecore add` serving an unfinished search index when the current index file had been deleted, after which every `daecore refresh` failed. A new index is now served only once it is complete, and a refresh repairs one left in that state.
- Fixed `daecore memory backup` and `daecore memory restore` saying that they cover your settings. A backup holds saved memory and Daecore's health records, not `daecore.toml`.
- Fixed `daecore setup` and `daecore update` sometimes failing on a new device while Daecore was still saving its first index. Setup stopped at "The search index is not ready", and an update could not check the stored data. Both now wait for that to finish.
- Fixed `daecore setup` ending with exit code 1 when other programs briefly left too little memory for its final test of the models. It now waits up to three minutes and checks again.
- Fixed `daecore uninstall` on Windows showing a green "Removed from this device" while it was still deleting its program files, even when a program kept them from being deleted. It now waits until they are gone, or says what stayed and what to do.
- Fixed a settings file with an `[update]` table being accepted without checking for the misspelling, so its settings had no effect. It now names `[updates]` as the likely table, and Daecore keeps the last accepted settings until you correct it.
- Fixed automatic indexing staying off without a message, and new refreshes being refused, after a `daecore refresh` was killed and the system gave its process number to another program.
- Fixed backups, restores, imports, updates and moves of Daecore's folder failing on Windows when another program, such as a virus scanner, read a file they had just written. Daecore now waits up to 5 seconds for that program. If a backup still cannot finish, its message names this cause.
- Fixed searches failing, and a refresh deleting a healthy search index, when another program had `index.db.pointer.json` open at that moment. Daecore now waits for the file. If it still cannot read it, it stops and leaves the index alone.
- Fixed the advice of `daecore setup` when it does not finish after an uninstall. It could name `daecore doctor` or a GPU command, which do not let Daecore start again. It now names the full setup and says why.

## 0.3.14 · December 24, 2026

### Improved

- Changed which part of an HTML file Daecore reads when the page has several articles and no main part, as many changelogs do: it reads the whole page, not only the first article.
- Improved `annotate_memory`: when a saved memory gets its fourth and last note, the reply suggests rewriting the memory and its notes as one text, so agents do not have to piece together the current rule.
- Improved how every command looks: long work shows each step with its time, results are shorter and line up in columns, and the last line says in green or red how it ended. Windows Terminal also shows the progress on its tab and taskbar button.
- Improved how fast Daecore reads Word and PowerPoint files: most take about a quarter of the time, and long Word files even less.
- Improved how fast `daecore doctor` finishes. It reads the installation's whole health record several times to prove that nothing changed during the run, and those reads now take less than half as long on a record with a long history.
- Reduced the installation by four packages, about 18 MB on Windows. Daecore now reads Word and PowerPoint files itself, without python-docx and python-pptx.

### Fixed

- Fixed GPU software staying on disk after setup or an update found the CPU faster, about 1.3 GB with an NVIDIA card. Daecore now deletes it right after the comparison, and the daily cleanup removes what an earlier version left.
- Fixed HTML files losing their text when a page leaves out the optional `</head>` and `<body>` tags and starts with an element such as `<main>` or `<article>`.
- Fixed PDF, Word, PowerPoint and HTML files not being read after a Windows feature update, even after a restart. Uninstalling Daecore or moving its folder failed for the same reason.
- Fixed PowerPoint text boxes that hold an equation: the words around the equation were missing from search without a note.
- Fixed Word files losing symbols, non-breaking hyphens and aligned tabs: `20 °C`, `555-1234` and the arrow that Word makes from `-->` now read as you see them. PowerPoint symbols become readable too. A symbol with no normal character shows as `�`, and `daecore sources` counts it.
- Fixed Word headings in a custom style, such as `Section Heading`, being read as plain text. Search results now show them as the heading of their section.
- Fixed Word text that was missing from search without a note: paragraphs that Word stores in two forms for older and newer versions, table cells marked as merged with no merged cell above them, and text that Word shows because a paragraph style and a character style both hide it.
- Fixed `daecore doctor` reporting a configuration mismatch and asking for `daecore refresh --all` after an update or an ignore rule changed which files Daecore reads. Daecore had already applied the change by itself.
- Fixed `daecore refresh --all --cold` advising you to reconnect a workspace folder that had been replaced at the same path, such as by a fresh clone. It now says to run `daecore add`.
- Fixed `daecore remove` being refused after `daecore refresh --all --cold` had stopped because of a disabled workspace or a missing folder.
- Fixed `daecore sources` reporting left-out external resources for a Word file that only names the template it was made from.
- Fixed `daecore update --source` without a folder, which built the current folder and then refused to install it. It now installs that folder.
- Fixed a workspace deleted by hand from `workspaces.toml` staying in the search index with no way to clear it. `daecore remove` now finishes the deletion, and `daecore doctor` and `daecore update` show the command to run.
- Fixed documents that were never indexed: Word and PowerPoint files with a missing picture or another fault away from their text, Word files with an unnamed style, PowerPoint files with ink or with a shape that has no outline, and files with a table that begins with an empty row.
- Fixed search missing words that a Word, PowerPoint or HTML file writes with soft hyphens. Daecore reads these files again once after the update.
- Fixed what an update or a model download does without an internet connection: it filled the screen with raw output and gave no fix, and an update stopped at the optional graphics card timing. Daecore now names the server it could not reach and what to do.
- Fixed words of an HTML file running together when only a line, button, list option or page title separated them, so that search could not find them.

## 0.3.13 · December 23, 2026

### Improved

- Changed which folders Daecore skips by default: it now reads folders named `build`, `dist`, `out`, `target` or `env` unless your `.gitignore` or `daecore.toml` excludes them. If your `daecore.toml` already lists these folders under `[ignore]`, delete those lines to get the change.
- Reduced what every setup downloads and stores by about 0.75 GiB: the search model takes a third of the space and finds about as many useful passages. Your index stays valid, and the old model is deleted a week after the update. On Apple silicon, indexing also takes about 0.55 GiB less memory.
- Improved how fast the next search answers after a memory is saved or a file changes. Daecore now reloads the search data that the change made outdated in the background, so the search no longer waits for it.
- Reduced the RAM of the Daecore service by about 95 MiB after a start, and by 150 MiB or more once it has indexed many files. Its first answer after a start comes sooner, it splits files into passages faster, and it no longer installs FastEmbed.
- Reduced the GPU memory Daecore holds on NVIDIA cards by about 0.75 GiB, and by the same amount while it indexes on AMD and Intel GPUs. The search model now reads its largest table from disk, so Daecore also fits on a fuller card.
- Reduced the RAM Daecore uses on Linux: by about 200 MiB for its service and about 60 MiB for its models on the CPU. It now gives back memory that it needed only while it loaded a model or answered a search.
- Reduced the RAM Daecore holds on the CPU: its models give back the memory of each search when it ends, instead of keeping enough for the largest one so far.
- Improved how fast Daecore indexes files on the CPU by reading one passage at a time. It used to pad up to four passages to the length of the longest one.
- Reduced what a setup with CUDA downloads by about 0.9 GiB and stores by about 0.3 GiB: Daecore now fetches only the files it uses from NVIDIA's packages, and checks each one. An update that brings new CUDA packages downloads less too.
- Reduced how much a full index build, such as `daecore refresh --all`, writes to disk. With 1,500 small files it writes over a third less, and the new index starts out less than half as large.
- Reduced the disk space used by the encrypted query log, which keeps your searches until you delete it: new entries take about a quarter of the space.
- Improved how fast updates and setup run on Windows: the safety checks for the reader of PDF, Word, PowerPoint and HTML files now run two at a time and take about half as long.
- Improved the protection around the process that reads documents on Windows. It now also refuses extensions from other programs, fonts that are not installed, and libraries from another computer or an untrusted program.
- Changed what an agent is told when it cites a file Daecore ignores: the refusal now names the pattern and the settings file it comes from.

### Fixed

- Fixed Daecore staying paused, and turning work away until you restarted it, when it was slow to answer just after an update, restore or similar command was interrupted.
- Fixed `daecore refresh` failing when the search index itself is damaged and telling you to run the same command again. It now builds a new index from your files and saved memories.
- Fixed `daecore doctor` passing its memory check after a damaged memory was first read. It now warns, gives the memory's ID and says how to remove it or get it back.
- Fixed Daecore keeping about 0.9 GiB of RAM it no longer needed on Windows, when other programs filled the graphics card while it started. Its GPU process now gives unused RAM back every time it has loaded a model.
- Fixed `daecore update` and other commands that pause Daecore giving up when it was only slow to answer. They now wait a few seconds longer, as `daecore restart` already does.
- Fixed the advice `daecore update` gives when it cannot pause Daecore because the search index cannot be read or Daecore does not answer. It now names the step that lets the next update run. It used to say to run `daecore disable`, which helped in neither case.
- Fixed `daecore doctor` saying only that it could not plan or finish its check when the search index cannot be read. It now says the index is damaged and names `daecore refresh --all`, or names the file to delete first.
- Fixed `daecore status` sending you to `daecore doctor` for problems Doctor does not check. It now gives the fix itself for an unreadable sync or on/off setting, an unreadable index and a postponed index rebuild, and says that installing a newer version replaces an unreadable rollback record.
- Fixed `health` sending agents to `daecore doctor` when the data that decides how many results to return is damaged, which Doctor does not check. It now says that installing a newer version replaces that data.
- Fixed tools disagreeing on whether repeating a failed call can work (`retryable`). Every tool now says no for an out-of-date page `cursor`, and yes when data changed during a first page or another correction must finish first.
- Fixed agents being told to retry when they quoted a project file while `daecore.toml` had a mistake. The refusal now names the setting you need to correct.

## 0.3.12 · December 22, 2026

### New

- Added quotes of source code to memory citations. An agent can save the exact words a memory rests on, such as `MAX_RETRIES = 3` in `src/client.py`. Daecore compares them with the file whenever it shows the memory, and flags the memory with the old and new wording once they change.

### Improved

- (breaking) Changed `remember`, `correct_memory` and `update_citations` to refuse a `target_path` that names an unindexed file, such as source code, without a `target_quote`. They used to only watch its name. Quote the words the memory rests on. Their replies no longer carry `watched_files`.
- (breaking) Removed function, setting and command option names from the code references Daecore checks. The check now flags a memory only when a file it names, but does not cite, disappears. To have Daecore watch a line of code, quote that line in a citation.
- Changed `edit` in `update_citations` to take only what changes. An agent can repair a changed quote with the new words alone, or a moved file with its new path alone, and everything else stays as it was. Leaving out `source_quote` used to drop it; pass `null` for that now.
- Changed citations that quote nothing, which older versions could save, to be flagged only when their file or heading disappears. Any edit to the file used to flag them.
- Improved how agents write memories. New guidance asks them to open with the fact or decision, then say why it holds and when it applies, so a memory makes sense without the conversation it came from. Agents are also told to read low-confidence search results before they call something missing.
- Improved how much of an agent's context Daecore's tools take: about a fifth less for an agent that loads them all. A tool's description no longer lists every refusal and reply field. A refusal says what to do next, and the reference pages keep the full lists.
- Improved two command screens: `daecore memory health` shows `<1%` instead of `0%` or `1%` for a share under one percent, and long list items in search results no longer run past the edge of the terminal.
- Improved update speed: after the test search, an update no longer reads all of your memories and the search index again if the files are byte-for-byte unchanged.
- Reduced how long updates take when agent memory is connected: Daecore now checks all your agent memory files together instead of saving each one again. The update now counts only what it changed in search, not every file it checked.
- Improved how fast updates and setup run on Windows: preparing the reader for PDF, Word, PowerPoint and HTML files no longer waits for antivirus to scan its new files one at a time.
- Reduced the instructions Daecore adds to your agents' own instruction files by about 40%. They now say more clearly what to save, including lasting facts you mention in passing, such as a preference or a deadline. They also tell agents never to save passwords, API keys or other secret values.

### Fixed

- Fixed `daecore memory import` failing with "unexpected error" for every later export from a device that still held a change you had undone here. The undone version now stays out. If memories there still rely on it, import refuses before you approve and says what to do.
- Fixed `daecore relocate` on Windows sometimes saying a finished move had failed, and leaving out the old folder or a settings file that still names it, when the service was cleaning up at that moment.
- Fixed `daecore search` failing with "daemon draining" when it ran just as an idle Daecore was stopping. It now waits for Daecore to start again and then answers.
- Fixed `daecore status` ending with a check mark when an update, restore or similar work had stopped part way and needed recovery. It now ends with a warning and lists the problem under `degradation` in its JSON.
- Fixed `health` and `daecore doctor` reporting agent memory as current when background sync could not read a connected memory folder. Doctor, `daecore sync` and setup now name the folder.
- Fixed `remember` saying the search for related memories ran out of time when it could not start, such as just after Daecore starts.
- Fixed an import that could report a missing completion record while background cleanup was reading it. Daecore now waits briefly and tells you when to retry if the record stays busy.
- Fixed an import that sometimes left its working files behind and skipped the offer to delete the export file, because Daecore's background cleanup was using them. The import now waits briefly.
- Fixed cited sentences being reported as gone after an edit. Recall, inspect and the review list now report them as `changed` and show the old and new wording.
- Fixed recall, browse and other views marking a saved memory's evidence as `unresolved` because it lay in a project the request did not search. Every view now checks evidence in any enabled project, as `inspect` and `health` already did.
- Fixed saves that failed with an internal error when a citation quoted up to 512 characters that its file spaces wider. Daecore now refuses such a quote and asks for fewer words.
- Fixed the exact search `recall` suggests when it finds too little: it now looks for a name in the question, such as Park Slope, instead of the longest words.
- Fixed the next step in three refusals. Citing a retired memory now says to change the citation, passing the wrong kind of id says to pass the kind the tool takes, and saving wording that was already replaced says to correct its replacement.

## 0.3.11 · December 21, 2026

### Improved

- Improved automatic search near the relevance threshold. Replies can include two close matches and `recall` can offer three more on request without repeating the search. Fixed result counts stay unchanged.
- Reduced CPU use on Windows during hourly checks for file and code references in large workspaces, including folders with more than 1,024 files.
- Reduced peak memory use when Daecore checks an index before reading workspace files.
- Reduced system RAM use on Windows with CUDA or Vulkan by releasing unused GPU worker memory once after the search models warm up.

### Fixed

- Fixed a delay in processing agent memory edits when another connected folder stopped responding.
- Fixed delays in applying settings and checking for shutdown when an agent memory folder was slow to respond. Daecore now keeps existing watches during temporary access failures.

## 0.3.10 · December 20, 2026

### Improved

- Reduced memory use while Daecore monitors workspaces and shortened the checks before a refresh or when an agent memory folder becomes unreadable. Windows updates remove the old file checker from the managed Python installation. Source checkouts now require the Rust file checker.
- Reduced the number of database queries Doctor makes when checking correction history, especially for stores with many corrections.
- Reduced the time `daecore search --inspect --include-bodies` spends formatting long memory histories.
- Reduced the time it takes to index batches of PDF, Word, PowerPoint and HTML files.
- Reduced the time it takes to index files with many short paragraphs or records.
- Reduced the time it takes to sync an edit in a large Claude Code or Codex memory folder.
- Reduced the time saves can spend waiting while the hourly code reference check cleans up old results.
- Reduced the time the hourly check spends matching code references in saved memories and recording the results for large workspaces.

### Fixed

- Fixed Doctor stopping its event log check when a query result held a list or object instead of a delivery status.
- Fixed `daecore memory export` saying no file was saved when the code could not be shown and the file changed or moved before cleanup. It now reports the path to check.
- Fixed `daecore memory export` showing a generic error when a drive cannot save a new file without risking an overwrite. It now explains how to export locally and copy the file.
- Fixed `daecore memory import` so it repairs damaged import reports from saved results and keeps the export file when it cannot verify an older import.
- Fixed `daecore search --inspect` showing a retirement in UTC and the same event in local time, sometimes on different days.
- Fixed a race that could leave related memories and outgoing links out of a save reply while another request was reading older data.
- Fixed agent memory sync removing a saved memory when its file returned while Daecore was reading the memory store.
- Fixed checkpoint retries silently reusing a recovery copy with a different expiry. A conflicting retry now stops and preserves the original copy.
- Fixed memory restore previews promising a search index rebuild when the checkpoint is empty and there are no enabled workspaces or existing index files.
- Fixed setup progress notes waiting for the next count update and progress observers receiving notes after a task had finished.

## 0.3.9 · December 19, 2026

### New

- Added the `[search] results` setting, which fixes how many results each `recall` and `daecore search` reply shows, from 3 to 20. The default, `auto`, still decides from estimated relevance.

### Improved

- (breaking) Removed `daecore add --reattach`. Run `daecore add NEW_PATH` in a terminal instead, which recognizes the workspace that moved there.
- Improved `daecore add` for a workspace whose folder moved. It recognizes the folder at its new path and keeps the same workspace instead of adding a second one. When only the files match, it asks first, and with `--yes` it stops without changing anything.
- Improved `daecore update` when it must rebuild the search index but a workspace it needs is disabled or its folder is missing. It now stops before it pauses Daecore, names the workspace and says how to fix it.
- Improved questions with several choices in `daecore add` and `daecore setup`. Each choice now has one letter instead of a number and a letter.

### Fixed

- Fixed `daecore refresh` failing now and then with "index verification could not run" and "uncheckpointed WAL data" when Daecore's service was clearing unused search data at the same moment. The service now leaves a new index alone until it is in use.
- Fixed `daecore setup` not finishing on a slow device when Daecore's service stopped itself during the final checks. Setup now keeps the service running until those checks end.
- Fixed `daecore status` ending with a check mark while it said Daecore needs attention, such as after its service was killed or while an uninstall blocks startup. It now ends with a warning, names the fix and lists the problem under `degradation` in its JSON.
- Fixed `daecore update` building a local source folder instead of installing the published release when it ran in a folder that contains a Daecore checkout named `daecore`. Only `--source` now updates from a folder.
- Fixed `recall` and `daecore search` missing keyword matches in some languages written without spaces between words.
- Fixed a citation of a data file, such as JSON or CSV, silently using another file with the same name when its relative `target_path` named the wrong folder. Daecore now treats that path as a file it has not indexed.
- Fixed an agent's call failing with "Daecore did not answer in time" when it arrived just as Daecore's idle service was stopping or starting again. The call now waits for the service.

## 0.3.8 · December 17, 2026

### New

- Added `daemon.read_refusals` to `daecore status --json`: each reason the service refuses agents' tools now, with its fix.

### Improved

- Changed `daecore sync` to report a workspace as `busy` instead of `incomplete` when another Daecore process or a new index interrupted its check. Running `daecore sync` again finishes it.
- Changed memory storage to give unused space back to the disk. The first update rewrites it once, usually in a few seconds, and compares every row before it replaces the old file. After that, unused space beyond a small reserve is returned in short steps.
- Improved how soon agents can read after Daecore's service starts with a large memory store. After a normal stop, reads start at once while the store is checked in the background, and saves wait for that check.
- Improved indexing speed for `daecore add` and full rebuilds: Daecore now saves each file while the model works on the next one.
- Reduced disk reads by checking the whole memory store for damage once an hour instead of every five minutes. If a check finds a problem, Daecore still checks again within five minutes.
- Reduced disk use after a rebuild by removing the previous search index about a day after the new one takes over. It used to stay until the next rebuild.
- Reduced disk writes in the hourly check of code names, which now saves only the files that changed. It used to save a project's whole file list after any change, which also left empty space in the memory store.
- Reduced how fast the history of health checks grows, which also keeps automatic backups smaller. Unchanged results take far less space, and a restart no longer adds several records for every check.
- Reduced how often Daecore's service repeats a failed daily agent memory sync: it now tries again after 5 minutes, then 10, 20 and so on, at most a day apart, instead of every five minutes until one succeeds.
- Reduced processor time and disk activity while nothing is changing. Daecore no longer reopens its index, records a lock and rechecks its model files every second.
- Reduced the RAM that search needs on the CPU by ranking one passage at a time instead of up to four. Ranking is also somewhat faster, with the same results.
- Reduced the disk space an installation uses, most of all with an NVIDIA GPU, by leaving out package files no model loads. Setup and updates put them back if a device needs one.
- Reduced the disk space automatic backups take by keeping three copies instead of four: the newest, the first of its week and one that is usually one to six weeks old.

### Fixed

- Fixed Daecore rescanning a workspace with a folder it cannot read about once a second after a settings change, and once a minute after a new file appeared. Such a folder now waits for the next regular rescan.
- Fixed Daecore rescanning all agent memory every five minutes, and `daecore sync` failing, while a memory note was in a text encoding Daecore does not read or a memory folder held a link leading outside it. Such a file is now skipped until it changes, and `daecore sync` warns and exits with code 0.
- Fixed Daecore rescanning the same workspace twice at once since 0.3.0, as after an ignore-file change, and then throwing one rescan's work away. Rescans of one workspace now take turns.
- Fixed `daecore memory restore`, `daecore refresh` and model loading on macOS being refused for lack of memory for up to a minute after another Daecore process exited, such as the idle background service. Daecore had counted that process's memory as other programs' use.
- Fixed `daecore status` showing Daecore as ready while its service refused agents' reads, such as during an integrity breach or with an unusable search index. Status now says why, names the fix and ends with a warning. Agent health now also names a startup failure that stops recall.
- Fixed `daecore uninstall` refusing after you approved it, or failing to finish after a later step failed so that `daecore setup` could not run either, when Daecore's service had copied recent changes into the memory store file. It now checks for the same store file and the same number of memories.
- Fixed `daecore update` saying agent connections or stored data needed updating when it was rebuilding the search index or updating its record of the hardware. It now names the change it makes.
- Fixed a `daecore uninstall --purge` that stopped partway deleting another Daecore installation put in its folder when a later command finished it. Daecore now stops and asks you to move that installation elsewhere first.
- Fixed some passages getting wrong relevance scores with Vulkan, which could change which results search returned and their order. On the GPU tested, scores now match the CPU's and ranking is faster.
- Fixed tool replies that misled agents: Codex saves no longer warn of a model conflict when the agent gives only the model's family, such as GPT-6, and refusals of failed writes, empty citation updates and citations of unindexed files now say who acts and what to change.

## 0.3.7 · December 16, 2026

### New

- Added the ranking method to `health`: after a search ranked on an NVIDIA GPU, it shows `fused_cuda` for the faster combined operations or `original` for the original model.

### Improved

- Changed agent connections, including `daecore-mcp`, to use the new Rust relay. If an agent app still uses the old command after the first update, reconnect or restart it once.
- Improved search ranking on NVIDIA GPUs: it is faster and uses less GPU memory. If the faster operations cannot load, Daecore uses the original model.
- Improved indexing: preparing documents uses less RAM, and searches now go first and finish faster. Frequent searches can slow the preparation.
- Reduced GPU memory use during automatic index rebuilds, which can now reuse the model already loaded for search.
- Reduced RAM use by letting search and indexing share one copy of the embedding model's vocabulary.
- Improved the check for missing code references in saved memories: it is faster and uses less RAM in large workspaces. `recall` also looks up these warnings faster when it returns several memories from a large collection.
- Improved filtering memories by file: `browse` is faster, and both `browse` and `fetch_stats` use less RAM.
- Reduced the wait to save a memory while Daecore cleans up old file lists.
- Changed `daecore update --source` to build the Rust relay too. It finds Rust installed by rustup or Core even when it is missing from PATH, and does not rebuild the relay when only app packaging or license text changed.
- Changed `daecore uninstall --purge` on Windows to report any connection files that an open chat still holds. Close your agent apps before a purge to remove those files too.

### Fixed

- (security) Fixed Daecore still trusting the file that records its data folder after a second hard link to that file appeared. Open agent connections can resume after the file is repaired.
- Fixed a retried agent connection being counted twice when the service's reply was lost, which could keep Daecore running longer after the chat closed.

## 0.3.6 · December 14, 2026

### Improved

- (breaking) Changed MCP `recall` and `daecore search` to return only ranked matches. The separate `pending` list and the `pending_projection` field in search JSON are gone. To read a new save immediately, use `inspect` with the ID from `remember`.
- (breaking) Changed file citations from an unregistered Git worktree: relative paths are refused, because the two copies can differ. Use an indexed `target_id` or an absolute `target_path` in a registered checkout.
- Changed search in an unregistered Git worktree to use the verified main checkout's index and name the project. New memories use that project's origin, including for `daecore forget --workspace`.
- Improved agent memory sync: checking files that have not changed since an earlier sync is much faster, even after a restart. The service also keeps less RAM in use after a sync.
- Improved how soon new memories become searchable: Daecore can start indexing a save while `remember` finishes looking up related memories.
- Reduced the RAM that each agent connection uses on Windows. Existing connections pick up the savings when the agent reconnects after an update.
- Reduced the time agents spend listing Daecore's tools by skipping an unnecessary read of the system certificate store.
- Changed automatic backups to wait for a quiet period, so they are less likely to slow a search.

### Fixed

- Fixed PDF, Word, PowerPoint and HTML files not being read on Windows after an update to 0.3.5, even after a restart.
- Fixed an absolute citation path that misses its file silently citing another file with the same name. Use the exact indexed path or the document ID.
- Fixed new memories staying out of ranked search until a full refresh finished. They can now appear during the refresh when the current index uses the same embedding settings.
- Fixed agents on Windows sometimes being asked to retry while Daecore still had time to reply.

## 0.3.5 · December 13, 2026

### New

- Added searching a workspace while it is still being added: each file becomes searchable as it finishes indexing, and searches tell you while coverage is partial. Completed files stay searchable if indexing stops.
- Added names for Daecore's processes. On Windows 11, expand **Daecore** in Task Manager to see the service and its workers by role. Agent connections can appear separately. Linux process lists can show `daecore-host` and `daecore-relay`. Some systems still show Python.

### Improved

- Improved indexing speed: Daecore can prepare the next file while it indexes the current one, when memory allows.
- Improved updates: a new version number alone no longer makes Daecore load and test the models again. It still verifies the model files and checks that the previous test applies to your setup.
- Reduced update time by skipping a second row-by-row check of the index when a test search leaves it unchanged.
- Reduced the wait for the first search when Daecore ranks results on the CPU, by warming the ranking model with fewer sample passages.
- Improved link lookups when file paths differ in capitalization, which makes counting unlinked memories faster.
- Changed the RAM total in `daecore status` to count each process once and to say when it is incomplete. For scripts, `daecore status --json` now uses schema 28 and reports the combined reading in `daemon.process_memory.total`.

### Fixed

- Fixed indexing stalling for minutes on a document with many consecutive blank lines near the top.
- Fixed `daecore sync` stopping with `deferred` when a background update took the index after sync had checked a workspace. It now waits its turn while processing files.

## 0.3.4 · December 11, 2026

### Improved

- Changed `daecore update` in automatic mode to compare GPU and CPU speeds if no timing is available or the GPU, driver or runtime changes. It may download GPU software and switch devices even on the current version. Explicit device choices stay in effect.

### Fixed

- Fixed a reinstall in a different folder being able to leave your memories behind. Setup now points you back to the folder where uninstall kept them, and stops if it cannot read the recovery record.
- Fixed gaps in how setup and uninstall protect your edits to agent settings. They keep unrelated edits and stop if you changed the Daecore entry after review, even when uninstall resumes. Files with duplicate JSON keys or invalid TOML stay untouched.
- Fixed `daecore update` timing out while it waited for sync to pause, when Claude Code or Codex saved a memory file during the update.
- Fixed `daecore uninstall` on macOS and Linux mistaking temporary file activity for a replacement of your Daecore folder.
- Fixed `daecore setup --accelerator` going ahead after an uninstall. It now asks you to run `daecore setup` before changing devices.
- Fixed `daecore setup --check` resuming interrupted maintenance when it should only inspect agent connections.
- Fixed failed Claude Code and Codex memory syncs going unexplained. `daecore status` and `daecore sources` now say why, and the `health` tool reports the number of failures without sharing file paths.
- Fixed agent memory sync keeping a file's read error after the file was readable again or deleted, and retrying every five minutes when only you can resolve the problem.
- Fixed `daecore status` bringing back a resolved update error when command history filled up, and a successful model download hiding a failed software update.
- Fixed `daecore status` showing an older update result as if it were the current one. It now warns when it cannot verify the latest result.
- Fixed `daecore status --json` and `daecore doctor --json` not returning readable JSON when the launcher cannot find a usable installation. They now return the repair command in `blocker.action` and exit with code `1`.
- Fixed `daecore doctor` failing its search checks when a sample has no usable keywords. It now reports the keyword test as skipped and still checks search by meaning.
- Fixed `daecore search -v` labeling results "keywords only" when the ranking model had reordered them.
- Fixed long background checks leaving gaps in the event log by blocking new entries while they read older ones.

## 0.3.3 · December 11, 2026

### Improved

- Changed search to try reranking 25 results when all 50 would take too long. If time is still short, it returns the initial order.
- Changed `daecore update` to exit with code 4 and ask you to run `daecore setup` when a previous uninstall still blocks startup.
- Changed `daecore update` to show which version the package index offered, including when Daecore keeps a newer installed version. It says "Repaired" after rebuilding the same version and shows the old and new versions after an upgrade.

### Fixed

- Fixed document reading being paused when Windows briefly locked the document reader. Setup and updates now retry.
- Fixed `daecore restart` giving a busy service too little time to answer its health check. It also retries a missed identity challenge before stopping the service.
- Fixed Daecore reopening quarantined search indexes. It also cleans up the harmless files that earlier releases left beside them.
- Fixed `daecore status` suggesting a new GPU timing run just because searches were slower. It still reports the slowdown.
- Fixed disk measurements not finishing on large installs. They now resume in the background, and status keeps the last complete total and date while the next scan runs.
- Fixed an update not naming the folder left on disk when it could not clean up a failed installation. It now shows the folder alongside the original error.

## 0.3.2 · December 11, 2026

### New

- Added the reason setup kept the GPU or the CPU to `daecore status`, with when to time it again. In JSON it is `acceleration_check`.
- Added `startup_block` to `daecore status --json` for an uninstall that keeps Daecore from starting. The status screen names it too, with its fix.

### Improved

- Changed automatic setup to switch to a GPU when it ranks results clearly faster than the CPU. Inconclusive timing keeps the current device. `daecore update` says to run `daecore setup --accelerator auto` when that timing no longer holds.
- Changed `daecore doctor` to treat a CPU that setup timed faster as expected, and to name a refused GPU driver or an old timing.
- Changed `daecore status` to say that automatic sync starts with Daecore while the service is not running.

### Fixed

- Fixed search timing out on a slow device. It now reranks the top 30 results or keeps the search order.
- Fixed agent memory kept by an uninstall failing to sync when its folder was reconnected. It now comes back with its notes.
- Fixed setup and `daecore uninstall` failing when an agent app such as Claude Code saved its settings file at the same time. Both now keep what the app saved.
- Fixed a reinstall that kept your memories not starting after a reboot when only GPU acceleration did not finish.
- Fixed `daecore update` and `daecore setup --check` failing after an uninstall that kept your memories. Both now name `daecore setup` as the next step.
- Fixed `daecore doctor` passing an installation that an uninstall keeps from starting. It now reports the problem, and `daecore restart` says why it refused and what to run, such as `daecore setup`.
- Fixed searches that keep timing out being reported as healthy. `daecore status`, Doctor and agent health now show them, without a hint to retry.
- Fixed `daecore doctor` passing when the background agent memory sync could not import something. It now names what failed and why.
- Fixed `daecore doctor` not testing search on an installation that holds saved memory but no workspace.
- Fixed `daecore sync` suggesting another sync for agent memory that only you can resolve.
- Fixed `daecore status` still showing a failed update after a later setup or update succeeded.
- Fixed setup showing garbled, cut-off text when a GPU failed its check. It now shows the reason, such as a refused driver.
- Fixed `daecore search --json` always naming reranking as the ranking method. Each workspace passage's evidence now shows the method that served the reply.
- Fixed model installation losing track of saved labels while Daecore warms up. It can now report when labeling finishes.
- Fixed `daecore setup --accelerator` and `--guide` giving the wrong reason for refusing `--yes`. They now say to drop it, because neither needs it.

## 0.3.1 · December 10, 2026

### New

- Added one-line installers for macOS, Linux and Windows. They install uv if it is missing, then Daecore, and put `daecore` on PATH.
- Added short request IDs to `daecore forget undo` and `forget status`. Both take the ID the screen shows, such as `fg_3f9c0d2e8a7b41c6`.
- Added a hint to `correct_memory`: when you retire a memory and the reason names a current one, the reply says how to link the two.

### Improved

- (breaking) Changed `correct_memory` to take a saved memory as `replacement`, by ID, and link the two. `replacement_revision` is removed, so pass the saved memory's ID in `replacement` instead.
- (breaking) Changed waits in `health` and `daecore status --json` to whole milliseconds. Scripts must read `retry_after_ms` and `oldest_pending_ms`, which replace the `_seconds` fields.
- Changed `daecore forget` to ask y/N instead of a typed sentence, since its 24-hour undo can take back a mistaken yes.
- Changed `daecore uninstall` to also remove the `daecore` command, through the uv or pipx that installed it.
- Changed setup to check memory before it downloads the models. It warns or refuses when there is too little.
- Changed setup on a new device to connect agents and sync their memory only after the models pass their check.
- Changed `daecore status` to report `needs attention · setup not finished` until the models pass their check.
- Improved the speed of `health`, which no longer counts every indexed passage on each call.
- Changed `health` to leave out what needs no action, such as zero counts, empty windows and the detail of a model route that works.
- Improved file watching: changes inside a folder Daecore never reads, such as ignored build output or `.git`, no longer make it rescan the workspace or check each file.
- Improved `daecore doctor`: it names what to do for 16 more problems, in its fix lines and in the `action` agents read.
- Changed the fix text in each `action` of `daecore doctor --json` to the words Doctor's screen uses.
- Changed the code that `daecore doctor --json` reports for a Daecore without its own runtime to `decoder_level_unmanaged`. It was `decoder_level_unverified`.
- Changed `daecore sources --json` to report an unscanned workspace as `no file scan has been recorded for this workspace`.
- Changed approvals with no terminal to answer: they fail with `no terminal to ask on; pass --yes to approve without asking`, in JSON too.
- Changed `daecore memory correct` to exit 1 when its question is answered no or cannot be asked, as every reviewed plan does.
- Changed the sharing counts between agent apps in `health` and `daecore memory health` to cover the same 30 days as the returns beside them.
- Changed command screens to share one look: each plan as aligned rows, one question that names it and one plain verdict.
- Changed how Daecore stops a process on macOS: it now checks the start time and signals the process. Before, it only waited for the process to exit.

### Fixed

- Fixed uninstall on macOS deleting a memory folder you chose to keep when its name differed only in letter case.
- Fixed PDF, Word and PowerPoint files not being read on macOS because the confined document decoder stopped itself as it started.
- Fixed the service stalling for minutes when it started on Windows. If Windows does not answer, it now fails within seconds and gives the reason.
- Fixed setup's model check and the service failing when memory was short. Both now wait for free memory and try again.
- Fixed setup and update failing at once when the network dropped for a moment during a model download. They now try again.
- Fixed setup failing its final checks when the memory store or the checks' inputs changed while they ran. It now repeats them once.
- Fixed `daecore add` failing to index a new workspace, and `daecore sync` stopping with "deferred", while Daecore was updating its own index. Both now wait for that update to pause.
- Fixed `daecore sync` naming a fix that cannot work for a missing, unreadable or half-removed workspace. It now names the right one, once.
- Fixed classifier installation giving up on a busy service. It now gives the service time to answer its health check and counts labels saved while it waits.
- Fixed `daecore doctor` blaming another task when it cannot read the encryption key. It now says the credential store did not answer.
- Fixed `daecore status` counting an agent app's cut-off session for up to 90 seconds. It now stops within 30.
- Fixed one of two Daecore processes on macOS failing with a missing-file error when both created the same lock file at once.
- Fixed a cleanup error on macOS when a helper exits just as Daecore stops it.

## 0.3.0 — first public release

The first public release of Daecore. No earlier version was published, so
there is nothing to upgrade from: the [README](README.md) shows where to start.
