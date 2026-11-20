# Deliberate memory erasure

`daecore forget` is for an intentional request to erase saved memory. For ordinary
corrections, agents use the MCP supersession tools, which preserve history. Erasure
is a CLI operation and is not advertised in normal agent guidance.

**Permanent erasure includes the selected memories and all their older revisions.**
Daecore normally waits 24 hours. Undo remains available until execution begins. Once erasure
starts, Daecore cannot restore those memories. Newer replacements are erased only
if the selector directly includes them, as `--all` can do.
Copies managed outside Daecore are unaffected.

**Query logs are outside erasure scope.** They are encrypted per entry and kept
until deleted; `forget` does not remove them. Source-owned agent memories,
workspace documents, original host files and host conversation histories are also
outside this command's scope. Disconnect an agent memory source to revoke its mirror;
use that source's own tools to remove its original files.

Checkpoints and restore's retained `recovery/damaged-<id>/` copies have separate
retention. Supported restore and import paths use erasure evidence to refuse
erased records; that does not delete every file that may still contain the words.
See [privacy and retained copies](privacy-and-security.md#erasure-and-retained-copies)
and [checkpoint recovery](troubleshooting.md#restoring-from-a-checkpoint).

## 1. Preview the selection

```text
daecore forget MEM_REF --dry-run
daecore forget --workspace Atlas --dry-run
daecore forget --filter '{"created_by":{"client":"cursor"}}' --dry-run
daecore forget --filter '@filters.json' --dry-run --json
daecore forget --all --dry-run
```

### Choosing a selector

Choose exactly one selector. A filter uses the applicable `fetch_stats` JSON fields:
`origin_workspace`, `recorded_from`, `recorded_to`, `created_by`, `contributed_by`,
`contains`, `match`, `state`, `lifecycle` and `tier`.
A client name in `created_by` or `contributed_by` matches the stored name or that
name's first word, so `cursor` also selects `cursor-vscode`; add `"exact": true`
to match the stored name alone. The dry run counts
every match before anything is erased, and with `--json` lists each one.
Classifier selectors (`label`, `strict` and `scored`) are refused, even when the
classifier is installed. Labels describe content; they never select it for erasure.
Use browse to find candidates by label, review their content, then forget exact
`mem_` references.
If supplied, `id_prefix` must be `["mem_"]`; it is not a selection predicate.
The default revision state is `current`; choose `retired` or `all` explicitly.
The workspace and all-memory shortcuts include retained history. Link filters and
source-owned agent memories or file passages are excluded. JSON must be one
non-empty object within 64 KiB, with a memory predicate and no duplicate or unknown fields. An input file holds criteria,
not approval.

Literal text uses `contains` with `match: "all"`, `"any"` or `"phrase"`, as in
browse and statistics, but matches only a memory's own text: browse and
statistics also read its notes, so they can count more than a dry run here
lists. An omitted, null or blank `contains` adds no word restriction, and
`match` alone is not an erasure predicate. Such a filter needs
another qualifying memory predicate; use the explicit `--all` selector when
erasing all owned memory is intended.

Workspace selection matches every recorded origin, including workspaces that later saved the same text.
A workspace name also selects the origins linked to that workspace, including links confirmed while adding memories from an export file. A full historical project ID selects only that origin. The preview discloses memories attributed
to more than one workspace because erasure removes them everywhere.

### Reading the preview

The preview separates direct matches, additional older revisions and the total.
It reports held records and any unknown attribution. A filter that cannot determine
membership refuses a complete plan; an exact reference or `--all` can still select
unreadable owned identities. Unfinished scans and unavailable state are errors,
never smaller successful plans.

## 2. Schedule erasure

Run the same command without `--dry-run` to review its current impact and type the
confirmation phrase. Explicitly authorized unattended use requires `--yes`; JSON
never implies approval. Scheduling seals exact IDs and incarnations. It does not
add new filter matches or newer replacements during the wait.

## 3. Check or cancel a pending request

```text
daecore forget status
daecore forget status REQUEST_ID
daecore forget undo REQUEST_ID
```

The receipt gives the scheduled execution time and the undo command. Execution can
start later if Daecore is unavailable. Undo works only while the request remains
pending; after execution starts, retries finish the same sealed set. Daecore's
restore, import, replay and rebuild paths cannot revive erased incarnations.
Deliberately remembering the same words later creates a new incarnation.

During `daecore memory export`, Daecore shows the scope, count and scheduled time of
each unfinished forget. Answering `y` or `yes` to every offer runs them before the
export. Starting a scheduled forget ends its undo window immediately, even if you
later cancel the export. Press Enter at any offer to cancel the export and leave
all requests on their existing schedules. Running a forget requires Daecore to be enabled.

Forget decisions stay on the device that made them. Export skips agent memory
when converting it to a saved memory would recreate wording this device forgot.
The device opening the export file applies its own forget decisions, so import
cannot restore an instance it erased. Import never changes those decisions.
An interrupted import rolls back. Forgetting a memory does not remove it from
an export file made earlier.
