# Erasing memory

`daecore forget` permanently erases saved memories you choose. For an ordinary
fix, agents use `correct_memory` instead, which keeps the history. Erasure is a
command-line operation; agents are not told to use it.

> [!WARNING]
> Erasure is permanent and includes the selected memories and all their older
> revisions. Once it starts, Daecore cannot restore them.

Daecore normally waits 24 hours, and undo remains available until execution
begins. Newer replacements are erased only
if the selector directly includes them, as `--all` can do.
Copies managed outside Daecore are unaffected.

This command does not erase:

- query logs, which are encrypted per entry and kept until you delete them;
- agent memory owned by its source, workspace documents, original host files or
  host conversation histories.

Disconnect an agent memory source to remove its mirror, and use that source's
own tools to remove its original files.

Checkpoints and restore's retained `recovery/damaged-<id>/` copies have separate
retention. Supported restore and import paths use erasure evidence to refuse
erased records; that does not delete every file that may still contain the words.
See [privacy and retained copies](privacy-and-security.md#erasure-and-retained-copies)
and [checkpoint recovery](troubleshooting.md#restoring-from-a-checkpoint).

## 1. Preview the selection

Choose one selector and preview what it would erase:

```text
daecore forget MEM_REF --dry-run
daecore forget --workspace Atlas --dry-run
daecore forget --filter '@filters.json' --dry-run --json
daecore forget --all --dry-run
```

A filter goes in a JSON file, here `filters.json`, saved as UTF-8 from a text
editor, for example `{"created_by": {"client": "cursor"}}`. JSON typed inline
after `--filter` also works, except in Windows PowerShell 5.1, which removes its
double quotes before Daecore receives it.

### Choosing a selector

Choose exactly one selector. The dry run counts every match before anything is
erased, and with `--json` lists each one.

A filter uses these `fetch_stats` JSON fields: `origin_workspace`,
`recorded_from`, `recorded_to`, `created_by`, `contributed_by`, `contains`,
`match` and `state`. Recall-return fields are available for listing and counting only.

- A client name in `created_by` or `contributed_by` matches the stored name or
  that name's first word, so `cursor` also selects `cursor-vscode`. Add
  `"exact": true` to match the stored name alone.
- If supplied, `id_prefix` must be `["mem_"]`; it selects nothing by itself.
- The default revision state is `current`; choose `retired` or `all` explicitly.
  The workspace and all-memory shortcuts include kept history.
- Link filters are not accepted, and agent memory owned by its source and file
  passages are never selected.
- The JSON must be one non-empty object within 64 KiB, with a memory condition
  and no duplicate or unknown fields.
- An input file holds criteria, not approval.

Literal text uses `contains` with `match: "all"`, `"any"` or `"phrase"`, as in
browse and statistics, but matches only a memory's own text: browse and
statistics also read its notes, so they can count more than a dry run here
lists. An omitted, null or blank `contains` adds no word restriction, and
`match` alone is not an erasure predicate. Such a filter needs
another qualifying memory predicate; use the explicit `--all` selector when
erasing all owned memory is intended.

Workspace selection matches every recorded origin, including workspaces that
later saved the same text:

- A workspace name also selects the origins linked to that workspace, including
  links confirmed while adding memories from an export file.
- A full historical project ID selects only that origin.
- The preview shows memories attributed to more than one workspace, because
  erasure removes them everywhere.

### Reading the preview

The preview separates direct matches, additional older revisions and the total.
It reports held records and any unknown attribution. A filter that cannot determine
membership refuses a complete plan; an exact reference or `--all` can still select
unreadable owned identities. Unfinished scans and unavailable state are errors,
never smaller successful plans.

## 2. Schedule erasure

Run the same command without `--dry-run` to review its current impact and answer
`y`. A mistaken yes can be undone during the 24-hour wait. Explicitly authorized
unattended use requires `--yes`; JSON never implies approval. Scheduling fixes the exact memories it will erase; it does
not add new filter matches or newer replacements during the wait.

The scheduling confirmation shows the request ID, when erasure can begin and
the command to undo it.

## 3. Check or cancel a pending request

```text
daecore forget status
```

To check one request, run `daecore forget status REQUEST_ID`. To cancel it while
it is still pending, use its ID from the status screen:

```text
daecore forget undo REQUEST_ID
```

You can use the short ID shown on screen or any prefix that identifies one
request.

- Execution can start later than scheduled if Daecore is unavailable.
- Undo works only while the request is pending; once execution starts, retries
  finish the same sealed set.
- Daecore's restore, import, replay and rebuild paths cannot bring erased
  memories back. Saving the same words again later creates a new memory.

## Erasure and moving memories

- During `daecore memory export`, Daecore shows the scope, count and scheduled
  time of each unfinished forget. Answering `y` or `yes` to every offer runs them
  before the export, and starting one ends its undo window, even if you then
  cancel the export. Pressing Enter at any offer cancels the export and leaves
  every request on its schedule. Running a forget requires Daecore to be enabled.
- Erasures stay on the device that made them. Export skips agent memory
  whose conversion to saved memory would recreate wording this device forgot.
- The device opening an export file applies its own erasures, so import
  cannot restore a memory it erased, and never changes those decisions. An
  interrupted import rolls back.
- Forgetting a memory does not remove it from an export file made earlier.

## Related pages

- [Privacy and security](privacy-and-security.md#erasure-and-retained-copies):
  what erasure leaves behind.
- [Approvals](reference/approvals.md#workspace-changes-and-previews): previews and
  unattended confirmation.
- [Moving to another device](moving.md): exports and erasures.
- [Storage and recovery](architecture/storage.md#erasure-survives-supported-recovery):
  how a restore keeps erased memories from returning.
