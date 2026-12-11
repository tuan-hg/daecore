# Release notes in progress

Each file here is one release note: a change someone using Daecore would
notice. A release gathers the notes into [CHANGELOG.md](../CHANGELOG.md) under
its version number and deletes them from this folder.

## When a change gets a note

The 0.3.0 entry covers everything before the first public release, so notes
start with the changes made after 0.3.0 was published. From then on, write one
note for each change a user would notice, in the same commit as the change:

- a new, changed or removed command, option, setting or agent tool;
- changed output or behavior;
- a fixed bug a user could hit;
- a security fix;
- a breaking change that needs action;
- a speed or size change a user would notice.

A command's screens are output, but their layout and wording are not a change
of their own: every screen redesign in a release shares one note,
`+command-screens.changed.md`. Edit that note instead of adding another, and
keep it to what all the screens now have in common. A change in how a command
behaves, such as a question it now asks differently, still gets its own note.
Words a script or agent reads, such as a `daecore status` value, an exit code
or JSON, always get their own note.

Never write one for refactors, tests, CI, developer documentation, typos,
dependency updates with no visible effect, or a follow-up commit: a follow-up
edits its change's existing note instead. When unsure, leave it out.

## Name and write a note

Name the file `+<short-name>.<section>.md`, or `<issue>.<section>.md` to link
the note to that issue. The section is one of `breaking`, `security`, `added`,
`changed`, `removed` or `fixed`. A note whose section is not one of these, such
as `+name.fix.md`, would stop the release build, so the tests refuse it.

Write one note per change. If a sentence needs "and" to join two unrelated
effects, write two notes. Write one plain sentence, about 120 characters at
most, that leads with what the user now sees or can do, not how it works. A
breaking change adds a second sentence saying what to do. Explanation belongs
in the documentation, which the note can link. A short note must still name a
concrete effect. Say when it happens and what someone upgrading will see or can do. The tests refuse a
note longer than 150 characters, or 300 for a breaking change.

Start the sentence with the area it concerns, such as `Setup`,
`` `daecore status` `` or `The service`. A release lists each section's notes
linked to an issue first, by issue number, then the rest in alphabetical order
of their text, so the opening word keeps notes about one area together. For
example, `+server-version.fixed.md`:

```markdown
Agent apps show Daecore's installed version in their server list instead of a blank.
```
