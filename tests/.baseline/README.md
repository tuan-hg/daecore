# Test-tier rebalancing safety net

This directory holds locked baselines that gate the test-consolidation work.
The consolidation pass DELETES unit tests once a broader-scope test
(e2e, contract, or property) is proven to subsume them. Without a baseline
the deletion can silently drop edge-case coverage; this directory is the
floor every consolidation batch must clear.

## Files

| File | What it is | Regenerated? |
|---|---|---|
| `coverage.json` | Locked archon coverage baseline (line + branch rates, raw counts) | NO — committed |
| `mutation.json` | Locked archon mutmut kill-rate baseline | NO — committed |
| `coverage.xml` | Current Cobertura output from the last pytest --cov run | YES — gitignored |
| `coverage-pytest.json` | Current coverage.json from the last pytest --cov run | YES — gitignored |

## Workflow

```bash
# One-time: capture baselines after the seven new test types are in place
python -m pytest tests/archon tests/cli tests/server tests/doctor tests/storage tests/memory \
    --cov=daecore.archon --cov-branch \
    --cov-report=xml:tests/.baseline/coverage.xml \
    --cov-report=json:tests/.baseline/coverage-pytest.json
python tools/test/check_baseline.py capture-coverage

python -m mutmut run
python tools/test/check_baseline.py capture-mutation

# Per consolidation batch: rerun + check
python -m pytest tests/archon tests/cli tests/server tests/doctor tests/storage tests/memory \
    --cov=daecore.archon --cov-branch \
    --cov-report=xml:tests/.baseline/coverage.xml
python tools/test/check_baseline.py check-coverage

python -m mutmut run
python tools/test/check_baseline.py check-mutation
```

## Invariant

```
current.line_rate   >= baseline.line_rate
current.branch_rate >= baseline.branch_rate
current.kill_rate   >= baseline.kill_rate
```

Failure mode if violated: a unit test was deleted whose coverage was not
fully subsumed by the broader-scope replacement. Either restore the
unit test, or write a new contract / property / e2e test that exercises
the missing path, then re-check.

## Why scoped to `daecore.archon` only

This is the pilot module — the most recent independent adversarial
review surfaced seven defects all living in `src/daecore/archon/`. The
pattern (e2e harness + contract tests + type-level enforcement +
Hypothesis property tests + mutation testing) proves out here first.
Expansion to `cli`, `memory`, `setup`, `eval`, etc. follows once archon
is consolidated and the slot-completion discipline is documented.
