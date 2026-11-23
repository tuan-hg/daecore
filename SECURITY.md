# Security policy

## Supported versions

Security fixes go into the latest release only. Run `daecore update` to move
to it; [updating](docs/usage.md#updating-and-edited-host-files) covers what an
update replaces.

## Reporting a vulnerability

Report it privately: open the repository's **Security** tab and select
**Report a vulnerability**. Please do not describe a vulnerability in a public
issue.

Include the Daecore version (`daecore --version`), the affected command or
component, what happened and roughly when, and the smallest redacted log
excerpt that shows the problem. Do not attach secrets, decrypted memory content,
private document text or unredacted local paths, and keep the original logs and
affected files before trying a repair.

If private reporting is unavailable, open a short public issue that asks for a
private channel. Do not include exploit details or any other detail of the
problem in that issue.

Daecore has a single maintainer, so responses are best effort. A confirmed
vulnerability is fixed in a new release, and its release notes name the fix
once the release is out.

## Suspected tampering

If `daecore doctor` reports a broken audit chain, stop the affected Daecore
processes until you understand what happened. Doctor names the integrity proof
that failed. If integrity cannot be proven, restore a trusted checkpoint with
`daecore memory restore` instead of accepting a new baseline just because the
failure can be acknowledged. Read
[checkpoint recovery](docs/troubleshooting.md#restoring-from-a-checkpoint)
before a restore, and [log privacy](docs/privacy-and-security.md#diagnostics-and-sharing-logs)
before sharing diagnostic output.
