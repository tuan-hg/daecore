# Erasing memory

`daecore forget` permanently erases saved memories you choose. For an ordinary
fix, agents use `correct_memory` instead, which keeps the history. Erasure is a
command-line operation; agents are not told to use it.

> [!WARNING]
> Erasing is permanent. It includes the selected memories and all their older
> versions. Once it starts, Daecore cannot restore them.

Daecore normally waits 24 hours, and you can undo the request until it starts. A newer
memory that replaced a selected one is erased only if you select it too, as `--all`
does. Copies outside Daecore stay as they are.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/erasing-dark.svg">
  <img src="../assets/diagrams/erasing-light.svg" alt="Erasing a memory. A preview changes nothing. When you approve, the selection is fixed and a wait of 24 hours begins, in which you can undo the request and nothing is erased. Once erasing starts there is no way back: the memory goes, with all its older versions. Daecore keeps a record of the erasure, so that no restore or import brings the memory back." width="766">
</picture>

This command does not erase:

- query logs, which stay until you delete them;
- agent memory, your project documents, or any original file of an agent app.

To remove agent memory from Daecore, disconnect its source. The original files stay, and
you remove those in the agent app itself.

Backups and the `recovery/damaged-<id>/` copies from a restore are kept separately, and
can still hold the words. A restore or an import leaves out what you erased. See
[erasure and retained copies](privacy-and-security.md#erasure-and-retained-copies)
and [backing up and restoring memory](backup.md).

## 1. Preview the selection

Choose one selector and preview what it would erase:

```text
daecore forget MEM_REF --dry-run
daecore forget --workspace Atlas --dry-run
daecore forget --filter '@filters.json' --dry-run --json
daecore forget --all --dry-run
```

A filter goes in a JSON file, here `filters.json`, saved as UTF-8 from a text
editor, for example `{"created_by": {"client": "codex"}}`. JSON typed inline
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
- A filter selects current memories unless `state` says `retired` or `all`.
  `--workspace` and `--all` always include the history.
- Filters by links are not accepted. Agent memory and passages are never selected.
- The JSON must be one object of at most 64 KiB that is not empty. It needs at least one
  condition about memories, and no duplicate or unknown fields.
- A filter file only selects. It approves nothing.

To select by words, use `contains` with `match: "all"`, `"any"` or `"phrase"`, as in
`browse` and `fetch_stats`. Here it matches only the text of a memory. `browse` and
`fetch_stats` also read its notes, so they can count more than a dry run lists. A
`contains` that is missing, null or blank selects nothing by itself, and neither does
`match`, so such a filter needs another condition. To erase all saved memory, use
`--all`.

`--workspace` selects every memory that was saved from that workspace, also one that
another workspace saved first:

- It includes the projects linked to the workspace, such as those you linked while
  adding memories from an export file.
- The full ID of an older project selects only that project.
- The preview shows memories that were saved from several workspaces, because erasing
  removes them everywhere.

### Reading the preview

The preview counts the direct matches, the older versions that go with them, and the
total. It also counts damaged memories that are held out of search, and memories whose
origin is unknown. If Daecore can't tell whether a memory matches the filter, it refuses
the whole request. An exact ID or `--all` can still select a memory that can't be read. A
check that didn't finish is an error, and never a smaller selection.

## 2. Schedule erasure

Run the same command without `--dry-run`, look at what it would erase now, and answer
`y`. You can undo a mistaken yes during the 24-hour wait. A script needs `--yes`; `--json`
alone approves nothing. From then on the selection is fixed: memories that match the
filter later, or that replace a selected one, are not added.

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

- Erasing can start later than planned if Daecore isn't running then.
- You can undo a request only while it is pending. Once it has started, Daecore finishes
  it, also after an interruption.
- No restore, import or rebuild brings an erased memory back. Saving the same words
  again later creates a new memory.

## Erasure and moving memories

- `daecore memory export` shows each request that hasn't finished, with its selection,
  its count and its time, and offers to run it first. If you answer `y` to all of them,
  Daecore erases those memories and then exports. Once one has started you can't undo it,
  even if you then cancel the export. Pressing Enter at any offer cancels the export and
  leaves every request as it was. Erasing needs Daecore to be enabled.
- An erasure counts only on the device that made it. Agent memory becomes saved memory in
  an export, and the export leaves it out if it holds words that you erased here.
- An import respects what you erased on the device that opens the file, and never brings
  it back. An interrupted import is undone.
- Erasing a memory does not remove it from an export file made earlier.

## Related pages

- [Privacy and security](privacy-and-security.md#erasure-and-retained-copies):
  what erasure leaves behind.
- [Approvals and unattended commands](reference/approvals.md#workspace-changes-and-previews):
  previews, and how a script approves.
- [Moving to another device](moving.md): exports and erasures.
- [Storage and recovery](architecture/storage.md#erasure-survives-supported-recovery):
  how a restore keeps erased memories from returning.
