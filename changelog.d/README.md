# Release notes in progress

Write for someone deciding whether to upgrade. Start each note with a verb
that says what kind of change it is, then name what they will notice and when.

## Decide what belongs

Add or update a note in the same commit as a change users would notice.
Read the pending notes first. If a related fix changes the same outcome,
revise the existing note. Keep separate outcomes separate, even when they
ship in the same commit.

Include new or changed behavior, bug fixes, security fixes, removed features
and noticeable changes in speed, memory or disk use. A rare bug deserves a
note if it can lose data, prevent startup or require action. Leave
implementation details, refactors, tests, CI, typos and routine dependency
updates to Git. Omit fixes to problems that never shipped. If the problem came
with a feature that is still unreleased, update that feature's note instead.

Keep exact commands, option names, settings, JSON fields and exit codes when
readers need them. Give changes that require scripts or agents to adapt
their own note. Every change to how command screens look, move or are worded
belongs in one note, `+command-screens.improved.md`. Say there only what the
screens now have in common, and leave out small visual improvements.

## Choose the type

The type decides where the note appears and which verb it starts with.

| Type | Use it when | Appears under | Starts with |
|---|---|---|---|
| `new` | Users can do something they could not do before | New | Added |
| `improved` | Something that worked now works differently, faster or with less | Improved | Changed, Improved, Reduced or Removed |
| `breaking` | A script, setting or agent call that worked will stop working | Improved, first, marked `(breaking)` | Changed or Removed |
| `fixed` | Something behaved wrongly in a released version | Fixed | Fixed |
| `security` | A released version protected something less than it should | Fixed, first, marked `(security)` | Fixed |

Put the file directly in `changelog.d/`. Name it `+<short-name>.<type>.md`, or
`<issue>.<type>.md` for a linked issue. For example, use
`+sync-warnings.fixed.md` or `123.improved.md`.

## Write the note

Name the command, tool or feature right after the verb, because notes have no
product area headings.

- **Fixed** names what went wrong and when. Add a sentence starting with "It
  now" only if the new behavior is not obvious.
- **Changed** says what happens now, then what to do if the reader must act.
  A breaking change always says what to do.
- **Improved** and **Reduced** name the task that got better. Mention a
  tradeoff readers may notice.
- **Added** says what readers can do with it.
- **Removed** names the replacement, if there is one.

For example, this note leaves readers to work out what was broken

```markdown
On Windows, Daecore can read PDF, Word, PowerPoint and HTML files again after an update to 0.3.5 left the document reader paused even after a restart.
```

and this one tells them at once

```markdown
Fixed PDF, Word, PowerPoint and HTML files not being read on Windows after an update to 0.3.5, even after a restart.
```

Keep the tone professional. Say what readers gain, not how poor the earlier
version was. For a fix, name the problem in neutral words, such as "timing out"
rather than "failing every time", and only as far as readers need it to
recognize their own case. State a risk to data or security plainly, because
readers may have to act on it.

Prefer one sentence and aim for 200 characters or fewer. The limit is 300,
including any action the reader needs to take. Keep the entire note on one
line and let your editor wrap it on screen. Leave out headings, bullet markers
and the `(breaking)` and `(security)` marks, which the release adds.

## Describe performance changes

Name the operation that gets faster or uses less RAM, GPU memory or disk
space. Explain how it works only if that clarifies the benefit or when it
applies.

Leave benchmark figures out by default. Keep measurements and test details
in the commit or engineering records. For a major improvement, include a
figure only if a representative comparison helps readers decide whether to
upgrade. Name the workload and test conditions, and report the result once
even if several changes contributed. Give the gain, such as "a third of the
time", and leave out how long the task took before.

## How a release uses the notes

Towncrier assembles the notes into [CHANGELOG.md](../CHANGELOG.md) and removes
the files it consumed. It lists linked issues first and the rest in
alphabetical order, so the person releasing then
[puts the most important notes first](../docs/development/releasing.md#1-prepare-the-commit).
Authors decide which changes belong together.
