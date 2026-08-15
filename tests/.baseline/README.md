# Test-tier rebalancing safety net

This directory holds the locked floors used when a narrower test is removed
because a contract, property, or end-to-end test now covers the same behavior.

## Files

| File | Purpose |
|---|---|
| `coverage.json` | Per-package line and branch coverage floors |
| `mutation.json` | Assurance mutation kill-rate floor, when captured |
| `coverage.xml` | Regenerated Cobertura input; gitignored |

The current package scope is defined once by `TARGET_PACKAGE_PREFIXES` in
`tools/test/check_baseline.py`. A baseline containing a retired package or
missing a current package is rejected rather than silently compared.

The exact coverage command and consolidation rules live in
`docs/test-discipline.md`. After generating `coverage.xml`, run:

```bash
python tools/test/check_baseline.py check-coverage
```

Use `capture-coverage` only for an intentional package-scope transition, such
as replacing the retired `archon` package with `assurance`; ordinary test
consolidation must check against the existing floor instead of recapturing it.
