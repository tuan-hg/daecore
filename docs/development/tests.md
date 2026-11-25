# Test portfolio discipline

Daecore's tests are organized by the production behavior they protect. The
goal is not to maximize test count or force every implementation through a
fixed ladder of test types. The goal is a compact portfolio in which each
important contract has a clear owner, failures identify that owner, and
retired behavior does not leave test-only architecture behind.

**On this page:** [Test contracts](#test-the-contract-not-the-arrangement) · [Validation](#validation-cadence) · [Installed checks](#installed-candidate-profiles) · [Review](#review-checklist)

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

- ordinary test modules stay within the size limit set by that guard; inherited
  oversized modules may only hold or shrink until their owning subsystem splits
  them;
- test directories map to a production package or a named infrastructure
  role;
- source-scraping tests cannot spread;
- duplicate test names and duplicate test bodies fail;
- empty test packages fail.

Two ratchets sit beside it under `tests/architecture/` with baselines in
`_baselines/`:

- `test_private_reach.py` records, per source module, the behaviour-level
  private names (callables, state slots, types; uppercase constants excluded)
  that tests patch, import, or read as attributes. Such reach couples a test to
  internal arrangement, even when it also protects useful behavior, so the record
  may only shrink: rewrite the test at the interface, then regenerate the
  baseline with `python -m tests.architecture.test_private_reach --write`,
  which refuses to grow it. Names that stay in the baseline are recorded debt
  to retire when their module is deepened, not permission.
  The census resolves scoped import aliases and common patch forms; dynamic
  module loading and computed patch targets are outside its static view.
  A smaller census reports less observed coupling; it does not prove preserved fault detection:
  replacement tests must still protect every retired test's distinct oracle.
- `test_import_edges.py` records every package pair joined only by imports
  inside functions that close a loop between packages, the cycles the layering
  guard cannot see, with the files that carry each pair. New pairs and new files
  fail; the baseline shrinks as modules are deepened.

These are drift guards, not coverage quotas. They prevent known forms of
accidental bloat while leaving reviewers free to keep every test that proves a
distinct behavior.

## Validation cadence

The root harness clears registered Daecore environment settings before collection
and each test. Tests of user overrides set their own values explicitly. User,
control, and temporary directories stay inside the test run's temporary base;
child processes inherit that temporary directory. Daecore home resolution
refuses paths outside the run sandbox, including during operation teardown. A caught
refusal still fails the test, so best-effort telemetry cannot hide escaped writes.
This guards Daecore's home resolution; it is not an operating-system filesystem sandbox.

For an implementation change:

1. run the directly affected tests and credible cross-seam consumers;
2. run the architecture guards when files, ownership, or shared contracts
   move;
3. run the smoke gate (`pytest -m smoke`);
4. run the full suite once before every push, for a release sweep, or when the
   blast radius cannot be bounded, with
   `python scripts/run_full_suite.py --basetemp <dir>`;
5. run `ruff check src tests tools scripts core` and `git diff --check`;
6. before a push, run the lint job's workflow and secret checks from the
   repository root, with the releases CI uses (see [dependency updates](dependencies.md)):

   ```text
   actionlint
   gitleaks git --redact --no-banner --log-opts="--full-history --all --diff-merges=first-parent --diff-filter=ACMRT" .
   ```

### Full-suite runs

`scripts/run_full_suite.py` spreads the suite over worker processes with
pytest-xdist; the timing-sensitive `perf` tests run last in one process. Each
worker imports every test module it collects. The defaults suit a machine with
16 GB of memory; lower
`--workers` when free memory runs short. Give `--basetemp` a short directory
that no other run uses. A test that fails only in parallel has found shared
state or a timing assumption: fix it rather than moving it to the serial phase.

### Continuous integration tiers

Hosted runners prove what a developer machine cannot. The full suite is the
developer's gate above before a push, so a hosted run confirms a result
instead of discovering it, and CI runs it again on every push.

- **Every push to main, ordinary pull request, Monday and manual run**: the
  architecture and packaging contracts and the smoke gate on
  Linux, Windows and macOS with Python 3.14, the Python the runtime uses; on
  Linux, lint of the source and the workflow files, a scan of every commit for
  secrets, the attested wheel installed
  into the runtime its lock describes with its entry points loaded, and the
  launcher alone on Python 3.12, 3.13 and 3.14. The compiled core is
  built for those three systems; wheels are cached by their exact core build
  inputs, so only a change to those inputs costs a build. The whole suite also
  runs on Windows through `scripts/run_full_suite.py`, its main phase split by
  test file across four machines (`--phases main --shard K/4`) and the
  `perf` phase on a fifth, which takes about 20 minutes.
- **Routine Dependabot Python pull requests**: Linux lint, workflow validation,
  the secret scan, dependency-constraint tests and resolution of third-party runtime and development
  dependencies for Linux on each supported Python. No core build or platform jobs run before
  merge for these updates. The merge push to main runs the full per-push tier.
  [The coverage policy](../../scripts/ci_policy.py) allows only version-constraint
  changes to listed routine runtime and development packages in `pyproject.toml`,
  authored by Dependabot in the same repository. Conditional requirements and
  other optional groups need full verification. Native and platform-sensitive packages, ONNX Runtime,
  qualified MCP and document-parser pins, workflow changes, mixed changes and
  unknown packages retain full verification before merge. Missing or ambiguous
  change evidence also selects full verification.
- **A release candidate**, when a `v<version>` or `core-v<version>` GitHub
  release is published as a pre-release: once its commit has passed `ci-gate`,
  the build is made once and kept for 90 days, the wheel is exercised on every
  supported operating system and Python version, and every file is uploaded to
  TestPyPI and read back from there by digest. Converting the pre-release into
  a release publishes exactly those files to PyPI without building, then reads
  every file back; that conversion is the human step between a rehearsal and
  anything public. Each upload runs in an environment that accepts only its own
  release tags. The compiled core is published before the main package that
  requires it. [Releasing](releasing.md) has the steps.

`ci-gate` is the one aggregator; a branch rule that requires anything should
require only that name. Cheap preflight checks must succeed before expensive
jobs start. The gate requires every job selected by that preflight to succeed;
only jobs deliberately excluded from the lightweight tier may be skipped.
Dependency resolution proves that version constraints can be satisfied, not
that the updated libraries behave correctly. Routine updates can therefore
first expose a runtime or platform regression on main after merge; they are
not approved for automatic merging by this policy.

Per-push verification retains its core wheels, source distribution and rehearsal
custody bundle for one day. These artifacts pass exact build bytes between jobs;
they are not a long-term release archive. Direct core builds and release callers
keep the repository's default retention unless they request an override. Published
package assets and release-custody retention in the release workflow are unchanged.

### Explicit test launches

Ordinary runs ignore the weak-key and crashpoint controls, including wheels
built from local source. For an isolated test command, use
`python -m daecore.testing.launch -- COMMAND [ARG ...]`. The launcher holds an
OS lock for the command's lifetime and supplies its live owner identity to
children. An environment setting alone cannot enable the controls; a stale or
released lease is ignored silently. Keep every test home, control directory and
model directory isolated, and stop test daemons before ending the launch.

The pytest bootstrap activates the same lease before test modules are imported.
Crashpoint arming is captured once at import, so changing admission or the
boundary later does not arm a running process. Admitted tests still set
`DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1` or `DAECORE_CRASHPOINT=drill:<boundary>`
explicitly; admission alone enables neither behavior.

Run the verifier with the project's development interpreter; test admission
uses the existing `psutil` process identity support. Its receipt binds the
supervisor's source package as well as its scripts. The installation verifier
holds its lease through daemon cleanup. Quick and
update profiles deliberately pass admission to their installed commands; release
commands receive none, except explicit fault drills. Release verification keeps
its strong-key requirement. The real console wrappers and relay remain the
measured entry points.

### Installed candidate profiles

Source tests do not prove the wheel, installed launcher, user-scoped host wiring,
daemon startup, or persisted state. For a consequential installed boundary,
first build one custody bundle with `python scripts/build_release.py`, then run
the matching profile through `scripts/verify_installation.py`. On a development
machine, run it through pytest instead, so the run stays inside pytest's
isolation: set `DAECORE_QUALIFY_INSTALLED` to the verifier's arguments as a JSON
list, including `--receipt`, and run
`tests/packaging/test_installed_qualification.py` alone
with `-p no:xdist`. Without the variable that test is skipped.

#### Fresh installation

`--profile quick` is the normal development gate. It installs the exact
wheel through pipx or uv into a disposable tool environment, converges an isolated Codex host, proves
the first MCP recall call succeeds once without a verifier retry, writes and
reads back synthetic memory, seals a bounded Doctor campaign, removes the
installation completely, and proves shutdown. It deliberately skips model
download and corpus construction. A
quick receipt proves a fresh install only; it never authorizes promotion over
an existing installation.

Choose `--installer uv` or `--installer pipx` (the default), and use
`--python-version 3.14` to exercise automatic Python selection and installation.
The accepted versions are 3.12, 3.13 and 3.14. The receipt records the installer
and the actual tool interpreter, and refuses an interpreter that does not match
the requested version. When testing unpublished artifacts, supply the compiled
core's wheel with `--dependency-wheel`. Build it for CPython 3.14 on the system
under test, because the managed runtime installs it, whatever version the tool
interpreter is.

The quick profile's Codex check does not prove a live model session in every
host. New host adapters also need fresh-session instruction and tool-use checks,
including configuration preservation, refresh and removal. Installer switching
requires a separate rehearsal that retains one memory home through both directions.
#### The published update

`--profile published-update --baseline-manifest PATH --manifest PATH --dependency-wheel WHEEL`
runs the path a user takes. It installs the older release, sets it up through public
commands, and lets plain `daecore update` find the newer release on a package index on disk,
reached through uv's own `UV_INDEX` setting. Along the way it checks that the managed
Python leaves nothing on `PATH` or in the registry, that a second update stops beside a
running one, that the update ignores a project's own uv settings, and that a relay started
before the update reaches the new daemon and starts it again after it stops.
`scripts/build_update_pair.py` builds the two stable-numbered releases from one commit.
`--update-crash-at` stops the update at one boundary and requires the next plain update
to finish it. `--after-crash` first takes something away: the pending candidate, the
managed Python, the package index, or the end of the maintenance record.

#### Update from an existing installation

`--profile update --baseline-manifest PATH` is
required when an update, setup, schema, storage, migration, or activation
change depends on prior installed state. The baseline is explicit; the
verifier never guesses a tag or treats your installation as its
predecessor.

A
supported baseline must expose local-source update and the
candidate-owned update protocol; older baselines are refused before state is
seeded. A release that changes models must first establish this compatible
updater baseline. First-run setup puts the predecessor in a managed runtime
that `runtime/current` selects, as installed runtimes do.

**Prepare a valid predecessor.**

The sandbox predecessor completes workspace and index setup through its
public `setup` (the requested execution profile first, then the Codex host) and `add`
commands. It must already use pinned daemon connections; an older predecessor stops before the update. It proves a readable
served index before update, so the gate never manufactures an invalid
baseline and blames the candidate for refusing it.

When intake is honestly
deferred by the hardware-residency gate, the verifier first proves a public
memory write, follows the printed public `refresh` repair, requires a
positive served chunk count, and only then proves memory readback.

**Prove rollback before the update decision.**

Before promotion, the profile forces a rollback at four boundaries before the
update's decision (checkpoint sealed, index synchronized, runtime selected,
data verified): the candidate is killed there, and the configuration gains
a comment so the candidate cannot certify itself.

Recovery starts from a
request through the command the host is configured with (the stable relay);
when the server it starts cannot recover the update and the relay prints
`daecore restart`, the verifier runs that remedy, and the receipt records
which path decided and which recovered.

While the change stands, recovery
must decide rollback, yet no result may be written, no request served, and
the restart must fail. Once the exact bytes return, recovery must restore
the predecessor with a result bound to that request and select the same
managed runtime again, which must serve a host request and hold unchanged
state.

After the first rollback, the candidate's code must fail to take the
locks the running predecessor holds.

**Run the update and repeat it.**

The sandbox keeps only its own predecessor daemon resident, then promotion
uses the ordinary public update path. The first post-update MCP call, through
the host's relay command, must reattach, wait through candidate warm-up, and
leave public status fully ready without a separate restart. It also proves an
identical no-op update. The
candidate checkout must match its custody bundle; update and repeat then use
one sandbox extraction of that sealed source archive, so later checkout edits
cannot change the tested payload.

**Compare preserved state.**

Before/after probes compare saved memory field by field, event history
in order, and corpus source atoms, require exact memory index entries, and reject
pending work.

After a rollback, stored rows must also
match byte for byte, and the index pointer, update provenance, and
profile selection must equal their state before the update.

Unchanged
embedding identity requires unchanged vectors. Changed embedding identity may
replace vectors but cannot excuse lost saved content. Every corpus chunk
and passage must have a present, correctly sized, finite vector; overflow
parents intentionally have none.

**Record hardware and interruption coverage.**

`--accelerator cpu|cuda|vulkan|metal` states the expected candidate mode (default
CPU), which the predecessor runs too.
A pass does not establish untested hardware. `--update-crash-at` can
interrupt the real search, checkpoint, index synchronization, runtime selection,
data verification, selected-identity publication or reopening. Each fresh sandbox must then
recover through ordinary update and pass the same pipeline and no-op checks.
Source crash tests exercise every boundary; installed receipts identify the
exact boundaries actually run. The receipt also binds the verifier source.

On a CUDA or Vulkan run, once the promoted candidate is resident, the verifier
ends the sandbox daemon's model-worker processes from outside, as a crash
would, touching only processes inside the sandbox. The next search, with no
retry, uses text no earlier step searched, so no cached query vector or rerank
score can answer it. It must be fully ranked and find the seeded content, and
health must show the query embedder and the reranker serving again on the
configured provider from a newer worker generation, with no standing failure.
Repeating the search from before the kill must return the same results in the
same order. A CPU fallback answering instead cannot pass. This proves recovery
from losing a worker between calls, not from a device context that breaks
during a call.

**Rehearse any external migration separately.**

If the update requires a migration that intentionally lives outside the product, rehearse that exact predecessor,
migration, update, and readback in an isolated home as a separate recorded
gate. The update profile does not turn an external migration into product
code or silently assume it happened.

The update profile also keeps an actual predecessor Python process alive across
the forward update. Its installed startup hook must hold the runtime pin before
the first product import. After a later memory write is accepted and searchable,
the verifier restarts the daemon with the sandbox scheduler due and requires the
ordinary scheduled collector to retain that process's runtime. A late import must
still work. After the child exits, further scheduled passes must remove the old
directory, including any renamed disposal copy, while preserving canonical
records, ordered history, projections, vectors and the later public memory result.

A synthetic unsupported-format fixture begins as a real public backup. The
verifier changes its format declaration and places it in the isolated inventory;
it is deliberately no longer an authentic current backup. Public restore must
refuse that specific format, status must disclose it as unsupported and protected,
and the complete fixture bytes must survive cleanup unchanged. This proves a
refusal and retention boundary, not historical-format recovery.

Receipts separate logical, unique-file, allocated and externally shared bytes
from containing-volume free space. Volume observations are sampled every 250 ms
through the forward update and cleanup, with the largest observed sample gap
reported. They include concurrent host activity and do not establish an exact
directory-attributed or continuous peak. Missing or partial filesystem evidence
cannot establish physical retirement or a complete storage observation.

#### Full release lifecycle

`--profile release` retains the full cold lifecycle and measurement contract.
It bypasses the reusable model cache, refuses the weak encryption fallback,
and on Windows requires a read-back of the sandbox's DPAPI-sealed key.
`--accelerator` also selects this lane's expected runtime. The Metal lane
checks both automatic and explicit selection through public setup and status.
Every release and update run requires an indexed search to consume the
measured relevance mapping packaged for the active installed runtime. A missing
mapping or an unconfirmed result cannot pass that check.
Release is not a routine local gate.

Successful restore qualification follows workspace registration and index
publication, so restored records have a supported projection target. Memory
readback after lifecycle changes waits for a delivered structured result within
a bounded deadline; temporary warm-up responses cannot pass the check.
Normal and interrupted restore drills wait for the demand-lived daemon's idle
exit before approving a plan. A new write between approval and replacement still
invalidates that plan; the verifier does not bypass this refusal.

Release qualification also runs public uninstall, requires the encrypted
memory bundle and unrelated host settings to survive, then uses complete setup
and exact memory inspection to prove the retained record is still decryptable.
Host wiring must be restored and the orphan manifest consumed. Adoption uses
complete setup: skipping steps deliberately retains the uninstall fence.
After proving the old configuration was removed, the verifier supplies its
isolated port again before re-setup. It does not restore old runtime or workspace
state to manufacture adoption.

The OS keychain is disabled by default. On a disposable GitHub-hosted Mac,
`--macos-keychain` creates an owned keychain and makes it the sandbox home's
only user search keychain and default. Its security commands use the same
redirected `HOME` as the installed children; keychain preferences follow that
home. Every child uses the native macOS backend with weak encryption disabled.
The receipt requires strong-key readback, restoration of the sandbox preferences
and removal of the owned keychain, with the final state checked before sealing.
This option refuses other hosts. A keychain
path environment variable alone does not isolate the current macOS backend.

#### Complete removal

Every profile ends a passed exercise the way a user leaves. Public
`uninstall --purge` must exit cleanly and leave no home, no Codex MCP entry or
instruction block, no process running from the sandbox and nothing listening on
its port. Synthetic user content in the host files must survive, and the
uninstall record must read `purged`. The installer that installed the package
then runs its own removal (`pipx uninstall daecore` or `uv tool uninstall
daecore`), which must remove both launchers and the tool environment. Finally,
no file under the sandbox's host roots may still carry setup's ownership
markers.

What the purge proves depends on where it runs. `quick` skips the models step,
so setup selects no managed runtime and the purge runs from the tool
environment. `update` purges from inside a managed runtime, which is what proves
that the launcher finishes the removal on Windows.

The per-user control directory is not part of the home. The purge removes its
lock files, apart from the model queue's two, which a process running a model
keeps open, and keeps the purge record by design, so a stale launcher cannot
start a daemon again. Any other lock file left there, or a part of the
directory that cannot be listed, fails the check; the receipt lists every
remaining entry. A run whose exercise failed skips the
removal, so a sandbox kept with
`--keep-sandbox` still holds the failed installation. The update profile
first copies its proved model blobs out of the home, so the warm model cache
is still published after shutdown.

#### Isolation and cleanup

For pipx, the verifier provisions a pinned installer interpreter under its own
sentinel-marked, user-scoped tooling root. For uv, it uses the verifier
interpreter's installed uv package and records its version. Package download caches remain inside
each disposable run. Update may reuse content-addressed model bytes from a
bounded cache, but the verifier hashes each blob on admission and reuse,
never transfers Daecore's stamp-bound verification sidecars, and therefore makes
the candidate perform its ordinary full verification.

Every product home,
store, port, host file, and model-serving path remains per-run. Teardown happens
before the receipt seals so its result contributes to the verdict. Every profile
uses an isolated home and leaves your installation unchanged.

On Windows the disposable product roots live under `C:\daecore-sandbox`, a short
base that keeps runtime overlays below legacy path limits. One Windows account owns
it; a run from another account is refused. The verifier removes inherited
access and grants that base only to the current user, SYSTEM, and Administrators
before writing its sentinel or any run data. Persistent tooling remains under
the user's LocalAppData state directory.

An ordinary product failure still tears its sandbox down. An unexpected
verifier exception marks the sandbox retained so the state needed to diagnose
the harness itself is not destroyed. A forcibly killed run is
reaped by a later verifier invocation only after one hour, after its OS-held run
lease is free, its sentinel and resolved path match, and its daemon port is no
longer listening. `--keep-sandbox` marks the run as retained and excludes it
from that reaper.

The receipt lists its closed required-step set and cannot pass when one is
missing. Its default filename includes the run id; an explicitly reused path is
locked for the run and a concurrent owner is refused. A failed child writes its
local transcript immediately under the tooling root, outside `dist/`, so a later
hang cannot erase the earlier failure. A clean run has no transcript.
Harness defects and product defects discovered by this
boundary are fixed and committed separately.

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
