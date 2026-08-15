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
is understood. Review the recorded breach with `daecore doctor --fix`; accept
a new trust baseline only after confirming that the divergence came from
legitimate operator activity.
