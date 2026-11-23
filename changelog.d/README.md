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

Never write one for refactors, tests, CI, developer documentation, typos,
dependency updates with no visible effect, or a follow-up commit: a follow-up
edits its change's existing note instead. When unsure, leave it out.

## Name and write a note

Name the file `+<short-name>.<section>.md`, or `<issue>.<section>.md` to link
the note to that issue. The section is one of `breaking`, `security`, `added`,
`changed`, `removed` or `fixed`. A note whose section is not one of these, such
as `+name.fix.md`, stops the release build until it is renamed.

Write one or two plain sentences that say what changed for the user and, for a
breaking change, what to do. For example, `+server-version.fixed.md`:

```markdown
Agent apps show Daecore's installed version in their server list instead of a blank.
```
