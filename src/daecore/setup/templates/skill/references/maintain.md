---
metadata:
  _daecore_owned: shared.skill.daecore-management@1
---

# Maintain Daecore

Use the operation that matches the user's request:

- `daecore setup` completes or repairs setup for this user account. It
  preserves existing memories, consent and registered workspaces, reuses
  valid work and verifies readiness. It does not register the launch folder
  or silently upgrade to a new release.
- `daecore update` updates the managed runtime and refreshes managed host files
  without a separate prompt for each replacement. Save a separate copy of any
  personal changes to managed instructions, skill files or connection entries
  before updating. In Codex, an unmarked `[mcp_servers.daecore]` table can
  still be replaced because it uses Daecore's server name. Tables for other
  servers are preserved. Keep persistent Daecore settings in its configuration.
  Check the update result and verify the affected host's connection afterward.
  Updating the launcher package alone does not establish the active runtime.
- `daecore setup --check` reports managed configuration drift. Review
  replacements with `daecore setup --refresh-templates`; adding `--yes`
  accepts every applicable replacement, including customizations. Manual
  custom-client entries need a separate comparison with `daecore setup --guide`.

For workspace files, first review `daecore add "PATH" --dry-run`. Apply the
same authorized scope, or run `daecore add` from that workspace.
This indexes files; the originals stay on disk. Workspace files are optional:
agents can save and recall memories without them.

To connect one agent-memory source, run `daecore sources -v` and copy its
exact source reference. For example, if it shows `codex`, preview the
connection with `daecore sync connect codex --dry-run --json`. Review the
source paths and file count. Connecting lets agents using this installation
retrieve the imported memories. When the user has approved that scope,
run `daecore sync connect codex`. Add `--yes` for an already-approved
unattended run. Check the result and `daecore sources -v`.
`daecore sync` catches up sources that already have permission.

`daecore status --watch` observes ongoing work. Stopping the view stops only
the view. If an operation fails, read its reported recovery state before
retrying; continue with [diagnosis](diagnose.md) when the cause is unclear.

## Review a workspace for cleanup

1. Read `daecore sources -w WORKSPACE --review --json`. Inspect the signals,
   matching passages and memory citations. Open files when the evidence is
   insufficient to decide what to keep.
2. Propose the fewest ignore lines that cover the intended discovered files.
   A declared file requires a change to its declaration in `daecore.toml`.
3. Test all the lines together with `daecore sources -w WORKSPACE --json --test-ignore '/drafts/'`,
   quoting each pattern and repeating `--test-ignore` for each line. In Git Bash,
   prefix the command with `MSYS_NO_PATHCONV=1` so a leading slash stays literal.
   Show the exact lines, the files
   they exclude and which of those files a memory cites. If any cited or
   unintended file is selected, narrow the lines and test again. Keep every cited file.
4. Only after the operator approves the lines, save them with
   `daecore sources -w WORKSPACE --json --ignore '/drafts/'`, repeating
   `--ignore` for each line. It adds them after the lines the workspace has and
   reports the files Daecore will no longer index. As in Git, a later line
   overrides an earlier one. A `!` line cannot bring back a file whose folder is excluded: to keep
   one file of a folder, exclude the folder's contents (`/drafts/*`), not the
   folder. Search reflects the change after the next sync. Never delete a file.
