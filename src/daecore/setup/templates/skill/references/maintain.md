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
- `daecore update` updates the managed runtime through staged verification
  and recovery. Updating a package-manager installation alone does not
  establish which runtime the connected agents are using. Read the update
  result and verify the active service afterward.
- `daecore setup --check` reports managed configuration drift. Review
  `daecore setup --refresh-templates` before applying template replacements;
  customized content is a choice to resolve, not permission to overwrite it.

For workspace files, first review `daecore add "PATH" --dry-run`. Apply the
same intended scope after approval, or run `daecore add` from that workspace.
This indexes files; the originals stay on disk. Workspace files are optional:
agents can save and recall memories without them.

Use `daecore sources` to inspect registered workspaces and agent-memory
sources. `daecore sync` catches up approved sources; discovery is not consent
to connect a newly found source. Review the exact connection action and
scope shown by `sources` with the user.

`daecore status --watch` observes ongoing work. Stopping the view stops only
the view. If an operation fails, read its reported recovery state before
retrying; continue with [diagnosis](diagnose.md) when the cause is unclear.
