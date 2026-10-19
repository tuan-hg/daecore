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
  and recovery. It also replaces Daecore-owned host content, including
  customizations, without a separate per-file prompt. Before updating,
  preserve personal edits outside managed sections and skill files; keep
  persistent Daecore settings in its configuration. Updating a package-manager
  installation alone does not establish the active runtime. Read the update
  and recovery result, check managed configuration, and verify the affected
  host's connection afterward.
- `daecore setup --check` reports managed configuration drift. Review
  replacements with `daecore setup --refresh-templates`; adding `--yes`
  accepts every applicable replacement, including customizations. Manual
  custom-client entries need a separate comparison with `daecore setup --guide`.

For workspace files, first review `daecore add "PATH" --dry-run`. Apply the
same authorized scope, or run `daecore add` from that workspace.
This indexes files; the originals stay on disk. Workspace files are optional:
agents can save and recall memories without them.

Use `daecore sources` to inspect registered workspaces and agent-memory
sources. `daecore sync` catches up approved sources; discovery is not consent
to connect a newly found source. Resolve any unapproved connection action
and scope shown by `sources` with the user.

`daecore status --watch` observes ongoing work. Stopping the view stops only
the view. If an operation fails, read its reported recovery state before
retrying; continue with [diagnosis](diagnose.md) when the cause is unclear.
