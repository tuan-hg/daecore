<!-- Daecore starter: operational playbooks. `parser = "auto"` detects the heading structure. -->
<!-- Runbooks describe the operational steps for a recurring or incident-driven task — deployment, restart procedures, on-call playbooks. -->

# Runbooks

## Example: deploy to staging

1. `npm run build` (or `make build` — whatever your project uses).
2. Push to the `staging` branch.
3. Watch the CI pipeline.
4. Smoke-test by visiting the `/health` endpoint on the staging URL.
5. If health is green, announce in the team channel.

Replace this with a real runbook. Add more as `## <task name>` headings.
