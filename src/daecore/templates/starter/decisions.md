<!-- Daecore starter: decisions and rationale. `parser = "auto"` detects the heading structure. -->
<!-- Capture the architectural / process choices your team makes plus the reasoning, so recall can answer "why did we ...?" questions later. -->

# Decisions log

## 2026-04-29 — Example: chose PostgreSQL over MongoDB

**Context:** the audit log requires multi-row transactions across users + transactions tables.
**Decision:** PostgreSQL.
**Rationale:** transactional guarantees + mature operational tooling outweigh MongoDB's flexible-schema benefits for this corpus.

Replace this section with a real decision. Add new ones as `## YYYY-MM-DD — <title>` for chronological browsability.
