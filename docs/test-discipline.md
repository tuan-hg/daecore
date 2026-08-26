# Test portfolio discipline

Daecore's tests are organized by the production behavior they protect. The
goal is not to maximize test count or force every implementation through a
fixed ladder of test types. The goal is a compact portfolio in which each
important contract has a clear owner, failures identify that owner, and
retired behavior does not leave test-only architecture behind.

## One behavioral home

Put a test beside the subsystem that owns the behavior:

- `tests/<package>/` for a package contract or failure branch;
- `tests/architecture/` for repository-wide static boundaries and censuses;
- `tests/e2e/` only for behavior that genuinely requires several production
  subsystems or a real process boundary;
- package-private support modules such as `_support.py` for reusable
  harnesses within one test package.

A test file should name one coherent behavior. Split a file when its failures
span unrelated owners, not merely because it is long. Shared helpers belong at
the narrowest common scope; a root fixture is justified only when the behavior
really applies to the whole suite.

## Test the contract, not the arrangement

Prefer the shallowest real boundary that proves the behavior:

- direct tests for pure rules and difficult failure branches;
- boundary or contract tests for serializers, registries, protocols, and
  cross-module vocabulary;
- property tests when generated inputs materially exercise an invariant;
- process or end-to-end tests for startup, transport, publication, recovery,
  or other composition that cannot be proved in-process.

Do not read production source text, count implementation statements, or pin a
private call sequence when an observable boundary exists. Mock external cost
or nondeterminism, not the behavior being asserted.

## Replace; do not layer

When a stronger test fully covers an older proof, replace the older proof.
Keep both only when each catches a distinct failure class that the other
cannot. A public function does not automatically need a unit test, contract
test, property test, and end-to-end test.

When production behavior is removed, search for and remove its tests,
fixtures, helpers, snapshots, baselines, and package directories in the same
change. A retained rejection or migration test must protect a live contract;
it must not preserve an obsolete implementation for its own sake.

## Structural guards

`tests/architecture/test_hygiene_ratchets.py` keeps the portfolio honest:

- ordinary test modules stay at or below 1,200 physical lines; inherited
  oversized modules may only hold or shrink until their owning subsystem splits
  them;
- test directories map to a production package or a named infrastructure
  role;
- source-scraping tests cannot spread;
- duplicate test names and duplicate test bodies fail;
- empty test packages fail.

These are drift guards, not coverage quotas. They prevent known forms of
accidental bloat while leaving reviewers free to keep every test that proves a
distinct behavior.

## Validation cadence

For an implementation change:

1. run the directly affected tests and credible cross-seam consumers;
2. run the architecture guards when files, ownership, or shared contracts
   move;
3. run the smoke gate (`pytest -m smoke`);
4. run the full suite only for a release sweep or when the blast radius cannot
   be bounded;
5. run `ruff check src tests tools scripts` and `git diff --check`.

When work is intentionally deferred, record the owning subsystem and the exact
files or debt class. A deferral is not permission to leave a newly broken test
behind.

## Review checklist

- Does each changed contract have one obvious test home?
- Does every retained test prove a distinct failure class?
- Were tests and helpers for retired behavior removed?
- Are fixtures scoped to the narrowest real owner?
- Do assertions exercise observable behavior rather than source layout?
- Did any baseline rise or allowlist grow?
- Do focused suites, architecture guards, smoke, lint, and diff checks pass?
