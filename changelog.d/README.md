# Release notes in progress

Write for someone deciding whether to upgrade. Lead with what changes for
them and when they will notice it.

## Decide what belongs

Add or update a note in the same commit as a change users would notice.
Read the pending notes first. If a related fix changes the same outcome,
revise the existing note. Keep separate outcomes separate, even when they
ship in the same commit.

Include new or changed behavior, bug fixes, security fixes, removed features
and noticeable changes in speed, memory or disk use. A rare bug deserves a
note if it can lose data, prevent startup or require action. Leave
implementation details, refactors, tests, CI, typos and routine dependency
updates to Git. Omit fixes to problems that never shipped.

Keep exact commands, option names, settings, JSON fields and exit codes when
readers need them. Give changes that require scripts or agents to adapt
their own note. Combine cosmetic command screen changes into one note in
`system/+command-screens.changed.md`.

## Describe performance changes

Name the operation that gets faster or uses less RAM, GPU memory or disk
space. Explain how it works only if that clarifies the benefit or when it
applies. Mention tradeoffs readers may notice, such as slower file
processing while searches take priority.

Leave benchmark figures out by default. Keep measurements and test details
in the commit or engineering records. For a major improvement, include a
figure only if a representative comparison helps readers decide whether to
upgrade. Name the workload and test conditions, and report the result once
even if several changes contributed.

## Choose the area and type

Put the file under `changelog.d/<area>/`. Choose the area where the user
experiences the change. A faster search belongs in `search/`, even if
the implementation changed how a model loads. Create the folder if needed.

| Folder | Covers |
|---|---|
| `installation/` | Setup, updates, uninstall, recovery and device selection |
| `memory/` | Saved memories, imports from agent apps, corrections, citations and forgetting |
| `documents/` | Workspaces, file discovery, parsing, indexing and document sync |
| `search/` | Recall, ranking, relevance and search speed |
| `system/` | The service, resource use, diagnostics and general reliability |
| `integrations/` | Agent connections, tools, MCP and compatibility with scripts |

Name the file `+<short-name>.<type>.md` or `<issue>.<type>.md` for a linked
issue. For example, use `memory/+sync-warnings.fixed.md` or
`search/123.changed.md`. Choose one of `breaking`, `security`, `added`,
`changed`, `removed` and `fixed`. A breaking change must say what to do.

## Write and check the note

Prefer one sentence. Add a second for context or an action the reader
needs to take. Keep the entire note on one line and let your editor wrap
it on screen. Aim for 200 characters or fewer.
The limit is 300, including any action the reader needs to take. Leave out
headings, bullet markers and area labels. For example, a note about memory
sync could read

```markdown
If a Claude Code memory file becomes readable again, its warning clears as soon as Daecore syncs that file. You no longer have to wait for the next daily check.
```

Towncrier groups notes by change type in [CHANGELOG.md](../CHANGELOG.md).
A type with several product areas gets a subheading for each. A type
with one area lists its notes directly, even when it has several. Empty
types and areas disappear. Within a group, linked issues come first by
number, followed by the other notes in alphabetical order.

Read the [release preview](../docs/development/releasing.md#1-prepare-the-commit)
as a whole before building the release. Towncrier formats the notes and
removes the files it consumes. Authors decide which changes belong together.
