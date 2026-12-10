# Changelog

Changes you would notice in Daecore, newest first. Releases are numbered 0.3.N;
a breaking change can ship in any of them and is listed first, under Breaking.

<!-- towncrier release notes start -->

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
- Classifier installation now counts labels saved during its final health check and reports why progress stopped if work remains.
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
