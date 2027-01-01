---
name: daecore-management
description: Audit or troubleshoot a Daecore installation when an agent cannot see Daecore, an expected file or memory is missing, or Doctor reports a problem. Also use to review a workspace's flagged files for cleanup, and for installing, connecting, updating or repairing Daecore.
metadata:
  _daecore_owned: shared.skill.daecore-management@1
---

# Manage Daecore

For an audit, establish which host, lookup or finding the user wants checked.
For ordinary memory reads and writes, follow the continuity instructions and
the tool descriptions.

## Check the reported problem

- **“Can this agent use Daecore?”** Try its Daecore `health` tool. If the host
  loads tools on demand, look for it in the full tool list. If you still cannot
  call it, check the affected host's active connection settings and whether it
  loaded them. Use `daecore status` to check the local service separately.
- **“Why can't it find this file or memory?”** Read the lookup's notices.
  For a file, check the last scan with `daecore sources -w WORKSPACE --path PATH`.
  For a saved memory with a known ID, use `inspect` and check whether search is
  still catching up. A healthy service alone cannot answer either question.
- **“Doctor reported a problem.”** Read the finding and its proposed action.
  When it explains the symptom, use it directly. An audit can end with the
  finding and the next step. Apply a repair when the user's request covers it.

After a repair, retry the original operation in the affected host. Report
what succeeded, what still fails, and anything you could only check locally.

## Task references

- [Install or connect an agent](references/connect-any-host.md) covers
  host selection, unattended setup, and connecting a custom client or the
  user's own program.
- [Maintain Daecore](references/maintain.md) covers updates, personal
  customizations, workspace files and connecting one agent-memory source.
- [Review a workspace for cleanup](references/maintain.md#review-a-workspace-for-cleanup)
  covers the flagged-file review that `health` offers: propose ignore lines,
  test them, and write them only with approval.
- [Diagnose a problem](references/diagnose.md) explains how to follow a
  failed connection, lookup or write when its next step is unclear.
