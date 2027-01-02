# Tests

This guide covers where a test belongs, what it should check, the guards that
keep the suite lean, and what to run before you push. To check an installed
build rather than the source, see [installed verification](installed-verification.md).

**On this page:** [Where tests go](#where-tests-go) · [What a test checks](#what-a-test-should-check) · [Replacing tests](#replace-an-older-test-instead-of-adding-beside-it) · [Guards](#guards-that-keep-the-suite-lean) · [Isolation](#how-tests-are-isolated) · [Before you push](#before-you-push) · [CI](#continuous-integration) · [Test-only controls](#test-only-controls) · [Review](#review-checklist)

The suite is organized by the behavior it protects. The goal is not a high test
count or a fixed ladder of test types. It is a compact suite in which:

- each important contract has one clear owner;
- a failure points to that owner;
- retired behavior leaves no tests behind.

## Where tests go

Put a test beside the subsystem that owns the behavior:

- `tests/<package>/` for a package contract or failure branch;
- `tests/architecture/` for repository-wide static boundaries and censuses;
- `tests/e2e/` only for behavior that genuinely needs several production
  subsystems or a real process boundary;
- package-private support modules, such as `_support.py`, for harnesses reused
  within one test package.

A test file names one coherent behavior. Split a file when its failures span
unrelated owners, not merely because it is long. Shared helpers belong at the
narrowest common scope; a root fixture is justified only when the behavior
applies to the whole suite.

## What a test should check

Prefer the shallowest real boundary that proves the behavior:

- direct tests for pure rules and difficult failure branches;
- boundary or contract tests for serializers, registries, protocols and
  vocabulary shared across modules;
- property tests when generated inputs materially exercise an invariant;
- process or end-to-end tests for startup, transport, publication, recovery or
  other composition that cannot be proved in one process.

Do not read production source text, count implementation statements or pin a
private call sequence when an observable boundary exists. Mock external cost or
nondeterminism, not the behavior being asserted.

### Keep work independent of the index size

`tests/server/test_cost_at_size.py` runs the tools, saves and file updates on
a small index, then again after adding 300 files and 300 memories. It counts
the steps SQLite takes instead of seconds, so a busy machine gives the same
result. An operation fails when it reads something for every item added, and
the message names the statements that grew.

- When you add a tool, or background work that reads the index or the memory
  store, add an operation for it there.
- A few operations still grow. `STILL_GROW` lists each one with the most steps
  it may take. When you make one faster, lower or remove its entry, because the
  test also fails when an entry allows at least twice what the operation takes.

### Check workspace and agent folders

Build the [Rust file checker](../../filesystem/README.md) before running
tests from a checkout. Repeat the build when its source changes.

```text
cd filesystem
cargo build --release --locked --target-dir target
cd ..
python -m pytest tests/filesystem/test_file_checker.py tests/workspace/test_checker_faults.py
```

The [filesystem workflow](../../.github/workflows/filesystem.yml) runs
these tests separately from the relay checks on all three platforms.
The tests compare fresh checks with repeated checks in long-running
workers. They cover incomplete replies, timeouts and registration changes
during a check. Platform wheel tests use the verified installed program.

### Compare relay commands

Run `python -m pytest tests/relay/contract` to build the Rust relay and
check the same input and output pipes an MCP host uses. The build
requires [the pinned compiler and C build tools](../../relay/README.md#build-and-compare).
To compare a
second command, supply the absolute path to a trusted executable or
standalone Python script. For example, on Linux or macOS, run

```text
python -m pytest tests/relay/contract --relay-executable=/absolute/path/to/relay
```

On Windows, use a full path to an `.exe` or `.py` file. Quote paths that
contain spaces. Pytest runs the reference and candidate separately against
the same expectations. A release checks that every test here, except those in
`test_bootstrap.py`, ran with both, so put a test that needs no relay in
another folder. The candidate runs with your account's permissions.
Temporary test homes isolate the data. They provide no sandbox for code.

Use `--native-relay=PATH` to test an existing Rust build that matches
this checkout's startup helper. Pytest supplies the installation paths
and verifies the interpreter. Run the portable installation checks separately.

A local HTTPS test server checks credentials, counts deliveries and can
drop a reply after accepting a write. A successful reply alone would miss
a duplicate write. A separate test starts a model-free Daecore service,
saves a memory and reads it through a new connection. It uses the test
suite's offline token counter.

Keep the rest of `tests/relay` in the checks. It covers startup races,
platform permissions and failures that a host cannot trigger reliably.
Run installed host and update checks separately before shipping a new relay.

## Replace an older test instead of adding beside it

When a stronger test fully covers an older one, replace the older one. Keep both
only when each catches a kind of failure the other cannot. A public function
does not automatically need a unit test, a contract test, a property test and an
end-to-end test.

When production behavior is removed, remove its tests, fixtures, helpers,
snapshots, baselines and package directories in the same change. A rejection or
migration test you keep must protect a live contract, not preserve an obsolete
implementation.

When you defer work on purpose, record the owning subsystem and the exact files
or kind of debt. A deferral is not permission to leave a newly broken test
behind.

## Guards that keep the suite lean

`tests/architecture/test_hygiene_ratchets.py` warns when a test module exceeds
1,200 lines or grows beyond a recorded larger size. Review whether the tests
still belong together. The following conditions fail the check:

- a test directory maps to neither a production package nor a named
  infrastructure role;
- tests that read source text spread to new files;
- two tests share a name or a body;
- a test package is empty.

Four ratchets sit beside it in `tests/architecture/`, with their baselines in
`tests/architecture/_baselines/`. A ratchet is a recorded baseline that may
shrink but never grow.

- **`test_private_reach.py`** records, per source module, the private names that
  tests patch, import or read: callables, state slots and types. Uppercase
  constants, such as timeouts and costs a test may set, are excluded. Such reach
  ties a test to internal arrangement, so the record may only shrink. Rewrite the
  test at the interface, then regenerate the baseline with
  `python -m tests.architecture.test_private_reach --write`, which refuses to
  grow it.
- **`test_import_edges.py`** records every package pair joined only by imports
  inside functions that close a loop between packages, the cycles the layering
  guard cannot see, with the files that carry each pair. A new pair or file
  fails; the baseline shrinks as modules are deepened.
- **`test_timing_patterns.py`** records, per test file, three patterns that
  pass on a fast machine and fail on a slow one:
  - an assertion that elapsed time stays below a bound, also in a `perf` test.
    Count the work, or run the code on a clock the test controls. A timeout on
    a wait for an event is not this pattern;
  - `psutil.pid_exists`, or an assertion that a process is not `is_running()`,
    to tell whether a process ended. Windows can list a finished process for a
    moment. Use `Popen.returncode` or `psutil.wait_procs`;
  - `kill()` on a child started with `sys.executable`. In a Windows virtual
    environment that is a launcher, and the interpreter it started outlives it
    for a moment. Use `tests._helpers.processes.kill_process_tree`.

  A new occurrence fails. Remove one, then regenerate the baseline with
  `python -m tests.architecture.test_timing_patterns --write`.
- **`test_broad_catches.py`** records each broad catch, such as
  `except Exception`, whose suppression gives no reason. The record is empty, so
  a new broad catch must state one: `# noqa: BLE001 - <reason>`.

> [!NOTE]
> These are drift guards, not coverage quotas. A name left in the private-reach
> baseline is recorded debt, not permission. A smaller census shows less
> coupling, but it does not prove the suite still catches the same faults:
> a replacement test must still check everything the test it retires checked.

The private-reach census resolves scoped import aliases and common patch forms.
Dynamic module loading and computed patch targets are outside its view.

## How tests are isolated

The root harness clears Daecore's registered environment settings before
collection and before each test, so a test of a user override sets its own
values. User, control and temporary directories stay inside the run's temporary
base, and child processes inherit it.

Daecore's home resolution refuses paths outside the run's sandbox, including
during teardown. A refusal the code catches still fails the test, so
best-effort telemetry cannot hide a write that escaped. This guards home
resolution only; it is not an operating-system sandbox.

To give Daecore a fixed date, call the `set_clock` fixture with it. A module
first imported while the clock is replaced keeps the replacement, so replacing
`utc_now` with a plain `monkeypatch.setattr` could leave later tests in the same
process on that date. `tests/architecture/test_clock_owner.py` refuses that.

## Before you push

A pull request needs at least the checks [CONTRIBUTING.md](../../CONTRIBUTING.md)
lists. While you work, each of these should finish without a failure:

1. Run the tests that exercise the change, and the tests of the code that calls
   it.
2. When files, ownership or shared contracts move, run `tests/architecture`.
3. Run the smoke gate:

   ```text
   python -m pytest -m smoke
   ```

4. Run `ruff check src tests tools scripts core sdk` and `git diff --check`.
5. For a documentation change, run `python scripts/check_doc_links.py` and
   `python scripts/doc_lint.py`. After changing a command, setting,
   environment variable or MCP tool, regenerate its reference with the matching
   `scripts/gen_*_doc.py` and confirm it with `--check`.

Each push to `main` runs the full suite in CI. To reproduce preflight and the
full suite locally for a particular commit, run:

```text
python scripts/prepush.py --basetemp <dir>
```

It refuses a working tree with changed or untracked files, which could pass
here and be missing from the push; while you are still working, run it from a
clean clone. It runs the preflight job's checks first: `ruff`, `actionlint`, the
secret scan over every commit on `origin` and those the push adds, the runtime
lock check, and the policy and release-structure tests. `actionlint` and
`gitleaks` must be installed at the releases CI uses (see [dependency updates](dependencies.md)),
and so must ShellCheck, which `actionlint` needs to check the workflows' shell
steps as the hosted runner does. When every preflight check passes, it runs the whole
suite. Exit status `3` means a test failed in the suite and passed alone.
The hosted run reports that flaky test as a warning.

### Full-suite runs

`scripts/run_full_suite.py` spreads the suite over worker processes with
pytest-xdist, then runs the timing-sensitive `perf` tests last in one process.
Each worker imports every test module it collects, so the defaults suit a
machine with 16 GB of memory. Give `--basetemp` a short directory that no other
run uses, and lower `--workers` when free memory runs short. The runner removes
`NO_COLOR`, `FORCE_COLOR` and `PY_COLORS` for the tests, as a hosted runner has
none, so shell color overrides neither hide ANSI escapes nor force them into
redirected logs.

> [!IMPORTANT]
> A test that fails only in parallel has found shared state or a timing
> assumption. Fix it rather than moving it to the serial phase.

## Continuous integration

The hosted `tests` workflow runs the full suite on Windows, Linux and macOS
for every push to `main`. The local checks above give contributors earlier
feedback on the paths their change affects.

**Every push to `main`, ordinary pull request, Monday and manual run:**

- On Linux:
  - lint of the source and the workflow files;
  - a scan of every commit for secrets;
  - the package build, with the hash-locked tools a release build uses.
- The [standalone file checker](../../filesystem/README.md#continuous-integration).
  Each platform runs the Rust checks, folder tests and worker recovery tests.
- The [native build](../../.github/workflows/native-build.yml). Windows x64,
  Linux x64 and macOS on Apple silicon each build one app wheel from the
  same source archive. Linux runs the packaged checker and relay in the
  glibc 2.28 image.
- The [installed programs](../../relay/README.md#verify-the-three-installations-together).
  Each platform checks the installed file checker, compares direct and
  managed relay launches and tests repair and rollback. CI verifies the
  results against the tested app and Core files before assembly.
- The install checks of each platform wheel on Linux, Windows and macOS with
  Python 3.12, 3.13, 3.14 and 3.15. Each one installs the wheel with only its
  locked `uv` and checks the launcher with nothing set up. With Python 3.14
  it also installs the runtime's locked list and the compiled core, and checks
  the core and the document decoders. This wheel check supplies a test reader
  and checks format handling. The [installed verifier](installed-verification.md)
  exercises the operating system's sandbox in the managed runtime. A release
  candidate runs the same workflow file, `release-checks.yml`, so it meets no
  check for the first time.
- The compiled core, built for all three systems. Wheels are cached by their
  exact build inputs, so only a change to those inputs costs a build.
- The whole suite on Windows, Linux and macOS with Python 3.14, the Python the
  runtime uses, through `scripts/run_full_suite.py`. On each system its main
  phase is split by test file across four machines, or three on macOS
  (`--phases main --shard K/N`), and the `perf` phase runs on one more.
  `scripts/suite_timings.json` lists the slow files so that the shards take
  about equally long.
  Linux and macOS use a private Python for both source and installed relay
  tests. Each machine keeps Cargo and Rust outside the individual test homes
  so parallel workers can use the same dependencies and Windows can find
  deeply nested headers.
- The one-line installers, `install.sh` on Linux and macOS and `install.ps1` on
  Windows, each run for a new account with no uv: the installer installs uv,
  then Daecore, and a new terminal finds the `daecore` command. `install.ps1`
  runs in Windows PowerShell and in PowerShell 7, under Windows 11's default
  execution policy (`Restricted`), as the README's command runs it. CI runs the
  scripts from the checkout. They install the newest Daecore on PyPI. The wheel
  install checks above exercise the package built from this commit.

**Which Core the jobs test.** The app suite, filesystem, relay, wheel
checks and installed verifier use the Core version and wheel hashes the app pins.
On `main`, the [installed verifier](installed-verification.md#full-release-lifecycle)
must pass on all three platforms for an app release. Run
`python scripts/lock_runtime.py --core-state` to compare the checkout
with that pin.

| State | App checks | Core checks |
|---|---|---|
| `locked` | Pinned wheels | The checkout matches the pinned tag. CI checks the Core build. |
| `changed` | Same pinned wheels | CI also tests the checkout's wheels with the app on all three systems. |
| `pin-only` | No hashes. The source build cannot qualify an app release. | The build must match the declared version. |

In the `pin-only` state, the managed installation tests install a copy of the
app that lists the hash of the Core under test. The installer still requires
every hash, as it does for a release.

The separate Core compatibility jobs check the installed native libraries,
encrypted storage, keyword search and vector data. A failure blocks
`ci-gate`. A pass cannot substitute for verification of the pinned app.
Keep the current app pin while [preparing a Core release](releasing.md#2-rehearse-a-changed-core).

**Routine Dependabot Python pull requests:**

- Linux lint, workflow validation, the secret scan and the dependency-constraint
  tests.
- Resolution of third-party runtime and development dependencies on Linux, for
  Python 3.12, 3.13 and 3.14.

No core build or platform job runs before these merge; the merge push to `main`
runs the full per-push tier. [The coverage policy](../../scripts/ci_policy.py)
allows only Dependabot changes, from this repository, to the version constraints
of listed routine packages in `pyproject.toml`. Everything else keeps full
verification before merge:

- conditional requirements and other optional groups;
- native and platform-sensitive packages, ONNX Runtime, and the qualified MCP
  and document-parser pins;
- workflow changes, mixed changes and unknown packages;
- a change whose evidence is missing or ambiguous.

**A GitHub pre-release** requires a passing `ci-gate` for its commit, and its
workflow keeps the tagged files for 90 days.

- A Daecore tag (`v<version>`) builds nothing. It takes the three platform wheels
  and the source archive that passed in that CI run, then runs the wheel install
  matrix. Before upload, the rehearsal compares them and all three core wheels
  with the run's passing verifier receipts.
- A core tag (`core-v<version>`) builds its three platform wheels and source
  archive once and checks them, then installs and exercises the tagged Linux
  wheel.

Both workflows upload the checked files to TestPyPI and read them back by
digest. For a stable version, converting the pre-release into a release
publishes those same files to PyPI and verifies them there. Windows, macOS and
Linux then each install the new Daecore from PyPI with the one-line installer and
finish its first setup. Publish the core before the Daecore version that requires
it. [Releasing](releasing.md) has the steps.

**Every night and on request,** the [`nightly`](../../.github/workflows/nightly.yml)
workflow builds the newest `main` and runs installed checks on all three systems:

- the [release lifecycle](installed-verification.md#full-release-lifecycle) with
  uv, which the one-line installers use. Every push runs it with pipx;
- the same lifecycle on macOS with Metal, where the models run on the GPU;
- a [published update](installed-verification.md#published-update) to this build,
  from the oldest release that updates start from and from the newest release
  before its version;
- on Mondays and on request, the newest release of each of the eight agent apps,
  which must start Daecore from the settings that setup writes
  ([how it works](../../relay/README.md#test-installed-clients));
- Clippy on Core on each system, and the licenses and sources of Core's Rust
  crates;
- the types of the [Python SDK](../../sdk/python/README.md#run-the-tests) and its built
  package on each system, with nothing else installed and on the oldest Python
  it supports;
- a comparison of the speed that the last pushes to `main` measured with that of
  the pushes before them. It fails when a measurement became clearly slower on
  two systems, and the run's summary has the numbers;
- the one-line installer and first setup of the newest Daecore on PyPI, in the
  account's own home with the system's own key storage.

These checks do not count toward `ci-gate`. A new check starts here and moves to
the `tests` workflow after it has passed on all three systems twice in a row.

**Every Monday,** the [`lock advisories`](../../.github/workflows/lock-advisories.yml)
workflow looks up every pinned Python package in the public vulnerability
database OSV. It fails only when a newer version fixes a security notice.
[Dependency updates](dependencies.md#security-notices-in-the-locked-lists) has the
steps.

**A test that fails in a hosted run** is run once more, alone, in its own
process, by `scripts/ci_pytest.py`:

- One that fails again fails the job.
- One that passes alone is flaky: it does not fail the job. It shows as a
  warning on the run and a line in the job's summary, and the job's log keeps
  its first failure.
- Nothing is run again when pytest was interrupted, when a module could not be
  imported, when a worker process crashed, or when more than three tests failed,
  since that many in one job usually share one cause. The relay job calls pytest
  directly, so it runs nothing again either.

A green run can therefore carry warnings: read them after every push. A flaky
test is still a defect, so fix it rather than leaving it to repeat; some earlier
ones were races in the product that only a stalled machine exposed. A test that
always fails beside other tests and always passes alone also counts as flaky
here, so a warning that comes back on every run points at shared state.

`ci-gate` is the one aggregator: a branch rule that requires anything should
require only that name. Cheap preflight checks must pass before expensive jobs
start. The gate checks every job against the coverage tier, Core selection
and branch. It rejects a skipped job whenever the run required it.

> [!NOTE]
> Dependency resolution proves that version constraints can be satisfied, not
> that the updated libraries behave correctly. A routine update can first
> expose a runtime or platform regression on `main` after merge, so these
> updates are not approved for automatic merging.

Per-push runs keep the Core build for one day to pass files between jobs.
On `main`, CI keeps the app bundle tested with the pinned Core and its
passing verifier receipts for 90 days. Direct core builds and release
callers keep the repository's default retention unless they ask otherwise.
The release workflow's own
retention is separate.

## Test-only controls

Two test-only controls never work in an ordinary run, including a wheel built
from local source: a weak encryption key and crash points. They work only inside
an admitted test command. To run an isolated command with them, launch it
through:

```text
python -m daecore.testing.launch -- COMMAND [ARG ...]
```

The launcher holds an operating-system lock, its lease, for the command's
lifetime and passes its owner identity to child processes. An environment
setting alone cannot turn the controls on, and a stale or released lease is
ignored silently. Keep every test home, control directory and model directory
isolated, and stop test daemons before the launch ends.

The pytest bootstrap takes the same lease before test modules are imported.
Crash points are armed once, at import, so a later change does not arm a running
process. An admitted test still sets `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1` or
`DAECORE_CRASHPOINT=drill:<boundary>` explicitly: admission alone turns on
neither.

## Review checklist

- Does each changed contract have one obvious test home?
- Does every test you kept catch a kind of failure no other test catches?
- Were the tests and helpers of retired behavior removed?
- Are fixtures scoped to the narrowest real owner?
- Do assertions check observable behavior rather than source layout?
- Did any baseline rise or allowlist grow?
- Do the focused suites, architecture guards, smoke gate, lint and diff checks
  pass?

## Related pages

- [Installed verification](installed-verification.md): check an installed build.
- [Dependency updates](dependencies.md): what each kind of update needs.
- [Schema versioning](schema-versioning.md): changing a stored or exchanged
  format.
- [Releasing](releasing.md): publishing to PyPI.
