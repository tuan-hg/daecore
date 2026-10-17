# Security policy

## Reporting a vulnerability or suspected tampering

Use the repository's **Security** tab and select **Report a vulnerability**
to submit details privately. Include the Daecore version, the approximate
event time, the affected command or component, relevant hashes, and the
smallest redacted log excerpt that demonstrates the problem.

Do not attach secrets, decrypted memory content, private corpus text, or
unredacted local paths. Preserve original logs and affected files before
attempting repair.

If private vulnerability reporting is unavailable, open a minimal public
issue requesting a private reporting channel. Do not include exploit details
or sensitive evidence in that issue.

For an audit-chain break, stop the affected Daecore processes until the event
is understood. Run `daecore doctor` to identify the failed integrity
proof. If integrity cannot be proven, restore a trusted checkpoint with
`daecore memory restore`; do not accept a new trust baseline merely because the
failure can be acknowledged. Read [checkpoint recovery](docs/troubleshooting.md#restoring-from-a-checkpoint)
before applying a restore, and [log privacy](docs/privacy-and-security.md#diagnostics-and-sharing-logs)
before sharing diagnostic output.
