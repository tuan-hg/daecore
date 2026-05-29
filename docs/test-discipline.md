# Test discipline

Daecore's test suite is structured in four tiers. Each tier catches a
distinct class of defect; running them all is what gives the
slot-completion gate its teeth. Adding tests to only one tier — the
shape this codebase had historically — leaves composition bugs to
adversarial review rather than catching them at write time.

## The four tiers

### 1. Unit tests — `tests/<module>/test_*.py`

What they catch: primitive correctness. Single function or class in
isolation with dependencies mocked or injected directly.

When to add: every new public function or method gets at least one.
Existing tests stay in place even when broader tiers also exercise
the path — unit tests verify edge cases (null, empty, error branches)
that integration-level tests skip.

### 2. Contract tests — `tests/archon/test_contract_discriminators.py`

What they catch: cross-module name / enum / discriminator drift. The
failure mode where module A emits a value that module B routes on,
and a future rename / delimiter change silently misroutes.

When to add: every time a new enum is introduced or a new name
registry is added to the codebase, write a contract test that
enumerates the producer values and asserts the consumer handles each.

Pattern:

```python
@pytest.mark.contract
class FooDiscriminatorTests(unittest.TestCase):
    def test_every_value_is_handled(self) -> None:
        for value in MyEnum:
            self.assertIn(value, CONSUMER_ROUTING_TABLE)
```

### 3. Property tests — `tests/archon/test_property_invariants.py`

What they catch: invariants that must hold under arbitrary inputs.
Hypothesis generates random examples; a counter-example surfaces
edge cases no example-based test would think of.

When to add: for every Tier-1 invariant (chain integrity, sentinel
atomicity, idempotency, deterministic id derivation). Pin the
invariant with a `@given` strategy.

Pattern:

```python
@pytest.mark.property
class FooInvariantTests(unittest.TestCase):
    @given(payload=st.dictionaries(...))
    def test_invariant_holds_under_random_input(self, payload) -> None:
        result = production_fn(payload)
        self.assertTrue(invariant(result))
```

### 4. E2E tests — `tests/e2e/`

What they catch: composition / wiring bugs. The failure mode where
each unit works in isolation but the daemon-side composition silently
skips a step.

When to add: every production wiring path (daemon spawn, MCP recall
path, breach acknowledgement, audit-log subscription) gets at least
one e2e test that exercises the composed flow.

The harness `tests/_helpers/e2e_daemon.py` spawns an in-process
reconciler loop + Bus drain thread in a tempdir; tests interact with
it via methods like `seed_breach`, `wait_for_cycle`, `meta_store`.

Pattern:

```python
@pytest.mark.e2e
class FooWiringTests(unittest.TestCase):
    def test_composed_path_holds(self) -> None:
        with spawn_daemon(master_key=os.urandom(32)) as daemon:
            daemon.seed_breach()
            # Exercise the production wiring.
            ...
```

## Safety net for consolidation

When a unit test becomes truly subsumed by a contract / property /
e2e test, it can be deleted — but every consolidation batch must
clear the coverage floor recorded in `tests/.baseline/coverage.json`.

The floor is one cumulative line/branch rate across every package under
the discipline (`archon`, `sentinel`, `store`, `agentic`, `config`, `mcp`,
`security`, `storage`, `daemon`, `memory`, `retrieval`, `server`, `cli`,
`setup`, `doctor` — see `TARGET_PACKAGE_PREFIXES` in
`tools/test/check_baseline.py`). A consolidation that drops an edge case in
one module fails the gate even if another module gained coverage in the
same batch.

`daecore.eval` is intentionally NOT gated: `tests/eval` imports numpy/scipy
C-extensions that trip coverage.py's "cannot load module more than once per
process" under `--cov`, so `tests/eval` is excluded from the capture (its
tests still run in the full suite). New test files in non-package test dirs
(eval, setup, doctor, security, storage, daemon, memory, retrieval, cli,
demo, launcher, graph, auto_init, indexing) must use a globally-unique
basename — those dirs have no `__init__.py`, so two files named e.g.
`test_property_invariants.py` collide at collection.

`daecore.parsers` and `daecore.auto_init` are also intentionally NOT gated.
Their coverage lives in `tests/indexing`, which carries pre-existing
cross-dir-order-fragile delta-update tests (`test_delta_update`,
`test_indexer_delta`): they pass in isolation and in the full `pytest tests/`
run but fail when `tests/indexing` is collected inside this capture's specific
dir subset — the same isolation class as the deselected `ModelAllowList`
tests, but ~19 of them. Both modules already have substantial dedicated
coverage; gating them would require stabilizing the `tests/indexing` isolation
first. `tests/indexing` and `tests/auto_init` are therefore omitted from the
capture command, though their tests run in the full suite.

```bash
# Re-run the suite with coverage instrumentation across the disciplined set.
# Five deselects keep the capture deterministic (none contribute unique
# coverage of the target packages — verified by an identical line/branch
# rate with and without them):
#   - test_sqlcipher_insert_overhead: timing-bound perf gate, flaky on a
#     loaded machine (not a coverage test).
#   - ModelAllowListTests (2): a PRE-EXISTING cross-dir test-isolation
#     fragility — pass in isolation and in the full `tests/` run, but a
#     pre-existing dir among {archon,cli,server,doctor,e2e} leaves state
#     that breaks them when tests/storage is collected after it here.
#   - test_native_import (2): PRE-EXISTING Windows MAX_PATH (260) failures —
#     the test encodes a deep tmp path into a .claude/projects/<encoded> dir.
# All four pre-existing failures are flagged for separate fixes, not gaps.
# tests/eval is omitted here (numpy/scipy x coverage clash; see above).
python -m pytest tests/archon tests/cli tests/server tests/doctor tests/e2e \
    tests/sentinel tests/store tests/agentic tests/config tests/mcp \
    tests/security tests/storage tests/daemon tests/memory tests/retrieval \
    tests/setup tests/demo tests/launcher tests/graph \
    --deselect "tests/storage/test_sqlcipher_overhead.py::SqlcipherOverheadTests::test_sqlcipher_insert_overhead_under_25pct" \
    --deselect "tests/storage/test_storage.py::ModelAllowListTests::test_allowed_remote_rerankers_are_fastembed_supported" \
    --deselect "tests/storage/test_storage.py::ModelAllowListTests::test_allowed_remote_rerankers_have_default_safe_licenses" \
    --deselect "tests/memory/test_native_import.py::test_claude_discovery_with_project_root_uses_exact_project_scope" \
    --deselect "tests/memory/test_native_import.py::test_import_repairs_prior_claude_records_with_lossy_decoded_scope" \
    --cov=daecore.archon --cov=daecore.sentinel --cov=daecore.store \
    --cov=daecore.agentic --cov=daecore.config --cov=daecore.mcp \
    --cov=daecore.security --cov=daecore.storage --cov=daecore.daemon \
    --cov=daecore.memory --cov=daecore.retrieval --cov=daecore.server \
    --cov=daecore.cli --cov=daecore.setup --cov=daecore.doctor \
    --cov=daecore.graph --cov=daecore.demo --cov=daecore.launcher \
    --cov-branch --cov-report=xml:tests/.baseline/coverage.xml

# Verify the floor still holds:
python tools/test/check_baseline.py check-coverage
```

If `check-coverage` returns exit 1, the deletion lost coverage that
the broader-scope replacement did not pick up — restore the unit test
or write a new test that covers the missing path.

## Slot-completion checklist

After implementing a Tier-1 slot, run:

```bash
# Unit + contract + e2e + property (the 947-test sweep):
python -m pytest tests/

# Mutation testing on the slot's primary module (slot-completion only,
# not per-commit — ~5–10 min):
python -m mutmut run

# Lint:
ruff check src tests

# Strict type check on the affected module:
pyright --strict src/daecore/<module>
```

Before declaring a slot shipped, confirm:

- [ ] Every new public function has at least one unit test
- [ ] Every new enum / name registry has a contract test
- [ ] Every new production wiring path has at least one e2e test
- [ ] Every new Tier-1 invariant has a Hypothesis property test
- [ ] `mutmut` kill rate on the new code ≥ 80%
- [ ] `tools/test/check_baseline.py check-coverage` passes
- [ ] `ruff check src tests` clean

## Why this matters

The historical defect pattern was: unit tests pass, broader composition
fails silently. Adversarial review caught these one by one over
multiple passes per slot. The four-tier discipline shifts that work
from review-pass labor (catches one defect at a time) to tooling
labor (catches the whole defect class at write time).

Adversarial review still runs — its job changes from "find easy
mechanical wiring bugs" to "find novel concurrency / timing /
composition surprises." That is the higher-leverage use of reviewer
attention.
