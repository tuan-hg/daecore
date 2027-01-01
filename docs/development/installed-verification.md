# Installed verification

Source tests do not prove the wheel, the installed launcher, user-level host
wiring, daemon startup or saved state. This reference covers
`scripts/verify_installation.py`, which installs one exact build into a
disposable sandbox, exercises it through public commands, removes it and writes
a receipt of what it proved. For source tests, see [tests](tests.md).

**On this page:** [Run a profile](#run-a-profile) · [Choose a profile](#choose-a-profile) · [Options](#options) · [Fresh installation](#fresh-installation) · [Published update](#published-update) · [Update from an earlier build](#update-from-an-earlier-build) · [Release lifecycle](#full-release-lifecycle) · [Removal](#complete-removal) · [Isolation](#isolation-and-cleanup)

> [!NOTE]
> Every profile runs in an isolated home and leaves your own installation
> unchanged.

## Run a profile

1. Download `release-custody` from the full CI run for the checkout into
   an empty `dist/` folder. Keep all three platform wheels, the source
   archive and the manifest together. Verify the files before installation.

   ```text
   python scripts/build_release.py --verify-manifest dist/release-custody.json
   ```

2. On a development machine, run the verifier through pytest, so the run stays
   inside pytest's isolation. Set `DAECORE_QUALIFY_INSTALLED` to the verifier's
   arguments as a JSON list, including `--receipt`, and run the qualification
   test alone. This example uses Daecore's published core:

   ```text
   DAECORE_QUALIFY_INSTALLED='["--profile", "quick", "--receipt", "dist/quick-receipt.json"]' python -m pytest -p no:xdist tests/packaging/test_installed_qualification.py
   ```

   The test passes only when the verifier does. Without the variable it is
   skipped, and a skip proves nothing. On a disposable machine, such as a CI
   runner, run `python scripts/verify_installation.py` with the same arguments
   instead.

Use the project's development interpreter, which has the `psutil` package that
test admission uses to identify processes. The receipt binds the verifier's
scripts and the source package it runs from, as well as the build it tested.

## Choose a profile

| Profile | What it proves | When to run it |
|---|---|---|
| `quick` (default) | A fresh install works, then removes cleanly | The normal development gate |
| `update` | An update from a given earlier build keeps saved state, rolls back safely and recovers from interruptions | Required when an update, setup, schema, storage, migration or activation change depends on earlier installed state |
| `published-update` | The update a user runs, from an older release to a newer one found on a package index | CI runs it every night on Windows, macOS and Linux. Run it yourself after a change to the public update path. |
| `release` | The full cold lifecycle, with measurements | CI runs it on `main` with the app's pinned Core on Windows, macOS and Linux. The tagged build must match all three receipts. |

A `quick` receipt proves a fresh install only. It never authorizes promoting a
build over an existing installation.

Every profile checks the document reader in the selected managed runtime.
The reader must already have a confirmed sandbox. The verifier repeats each
operation outside and inside the sandbox and requires it to succeed only
outside. It then reads sample PDF, Word, PowerPoint and HTML files and checks
their text and source locations. A paused reader or an inconclusive check
fails the profile, even if setup succeeded. The receipt records the results
under `installed_document_sandbox`.

## Options

| Option | Profiles | Effect |
|---|---|---|
| `--manifest PATH` | All | The custody manifest to test; default `dist/release-custody.json` |
| `--receipt PATH` | All | Where to write the receipt; default a unique path under `dist/` |
| `--installer pipx\|uv` | All | The tool installer to test; default `pipx` |
| `--python-version 3.12\|3.13\|3.14` | All | The tool interpreter, downloaded when missing |
| `--dependency-wheel WHEEL` | All | The exact core wheel, for unpublished builds; repeatable |
| `--baseline-manifest PATH` | `update`, `published-update` (required) | The earlier build to update from |
| `--baseline-dependency-wheel WHEEL` | `update`, `published-update`, with `--dependency-wheel` | The earlier build's core wheel, when it differs |
| `--accelerator cpu\|cuda\|vulkan\|metal` | `update`, `release` | The expected model mode; default `cpu` |
| `--update-crash-at BOUNDARY` | `update`, `published-update` | Interrupt the update at one boundary |
| `--after-crash WHAT` | `published-update`, with `--update-crash-at` | Take one thing away before the next update |
| `--macos-keychain` | Any, on a disposable GitHub-hosted Mac | Use an isolated strong keychain |
| `--linux-keyring` | `published-update`, `release`, on a disposable GitHub-hosted Linux runner under `dbus-run-session` | Use a private GNOME keyring |
| `--keep-sandbox` | All | Keep the sandbox for diagnosis |
| `--start-budget SECONDS` | All | Let a new service take this long to become ready, to tell a slow first start from a stuck one; the receipt is then degraded |

The verifier refuses an option the chosen profile does not take.
`python scripts/verify_installation.py --help` lists the rest: the interpreter
that owns pipx, the tooling folder, the source tree an update promotes, the
passages an update is expected to add and the number of samples per measurement.

## Fresh installation

`--profile quick` installs the exact wheel through pipx or uv into a disposable
tool environment, then:

1. prepares the required models and connects an isolated Codex host;
2. reads recent context on the first MCP call;
3. checks that every protected route of the local service refuses a request
   without credentials, while its public health check answers;
4. writes a synthetic memory and reads back its exact body by the returned ID;
5. checks the installed document sandbox and reads the sample documents;
6. waits for the daemon's health record and verifies model inference in a
   bounded Doctor run;
7. removes the installation completely and proves shutdown.

On the first run with an empty verifier cache, setup downloads and verifies the
required model files. Allow time and disk space for these downloads. Later runs
can reuse the verified files. Quick skips the document index build.

The receipt records the installer and the actual tool interpreter, and refuses
an interpreter that does not match `--python-version`. Use
`--python-version 3.14` to exercise automatic Python selection and
installation. To check an unpublished core, pass its wheel with
`--dependency-wheel`. Build that wheel for CPython 3.14 on the system under
test: the managed runtime installs it, whatever version the tool interpreter is.

The Codex check does not prove a live model session in every host:

- A new host adapter also needs fresh-session checks of instructions and tool
  use, including configuration preservation, refresh and removal.
- Switching installers needs a separate rehearsal that keeps one memory home
  through both directions.

## Published update

`--profile published-update --baseline-manifest PATH --manifest PATH --dependency-wheel WHEEL`
runs the path a user takes. It installs the older release, sets it up through
public commands, and lets a plain `daecore update` find the newer release on a
package index on disk, reached through uv's own `UV_INDEX` setting.
Give it the saved release bundles for two different stable versions,
with the older version as the baseline. Each bundle includes its own
`release-custody.json` and `packages/` folder. This command fetches the releases
that the checkout's version must update from, each with its core wheels:

```text
GH_TOKEN=$(gh auth token) python scripts/release_run.py update-baselines --repo tuan-hg/daecore --dest <new-folder>
```

It fetches the oldest release that updates start from, which `UPDATE_FLOOR` in
that script names, and the newest release with a lower version than the checkout.
A checkout numbered as the oldest release has nothing to update from, so the
command fetches nothing. The verifier checks a
previous platform release against its own archived Rust sources, Core
hashes and test list. For the candidate it also checks the current
build inputs and required tests.

Along the way it checks that:

- the managed Python leaves nothing on `PATH` or in the registry;
- a second update stops while the first is running;
- the update ignores a project's own uv settings;
- a relay started before the update reaches the new daemon, and starts it again
  after it stops;
- a real search runs after the update, an identical second update changes
  nothing, and saved memory reads back.

`--update-crash-at` stops the update at one boundary, and the next plain update
must finish it. `--after-crash` first takes one thing away:

| Value | What is taken away |
|---|---|
| `candidate-removed` | The pending new build |
| `python-removed` | The managed Python |
| `no-network` | The package index |
| `maintenance-record-torn` | The end of the maintenance record |

## Update from an earlier build

`--profile update --baseline-manifest PATH` tests an update from an earlier
build you name. The verifier never guesses a tag or treats your installation as
the predecessor.

A supported baseline must update from local source through the update protocol
the new build owns; an older baseline is refused before any state is seeded. A
release that changes models must first establish such a baseline. First-run
setup puts the predecessor in a managed runtime that `runtime/current` selects,
as an installed runtime would.

### Prepare the predecessor

The predecessor in the sandbox completes workspace and index setup through its
public `setup` command, the execution profile first and then the Codex host, and
`add`. It must already use pinned daemon connections; an older predecessor stops
before the update.

It proves a readable index before the update, so the check never builds an
invalid baseline and then blames the new build for refusing it. When the
hardware check honestly defers indexing, the verifier:

1. proves a public memory write;
2. follows the `refresh` repair the output prints;
3. requires a positive count of served passages;
4. only then proves the memory reads back.

### Rollback before the update decides

Before promotion, the profile forces a rollback at each of the four boundaries
before the update's decision: checkpoint sealed, index synchronized, runtime
selected and data verified. At each one it kills the new build and adds a
comment to the configuration, so the new build cannot certify itself.

Recovery starts from a request through the command the host is configured with,
the stable relay. When the server that starts cannot recover the update and the
relay prints `daecore restart`, the verifier runs that remedy. The receipt
records which path decided and which recovered.

- **While the change stands,** recovery must decide to roll back, yet write no
  result and serve no request, and the restart must fail.
- **Once the exact bytes return,** recovery must restore the predecessor with a
  result bound to that request and select the same managed runtime again. That
  runtime must serve a host request with its state unchanged.
- **After the first rollback,** the new build's code must fail to take the locks
  the running predecessor holds.

### The update and its repeat

The sandbox keeps only its own predecessor daemon running, then promotes the new
build through the ordinary public update. The first MCP call afterwards, through
the host's relay command, must reconnect, wait while the new build warms up, and
leave public status fully ready without a separate restart. The profile then
proves that an identical second update changes nothing.

The checkout must match its custody bundle. The update and its repeat both use
one extraction of that sealed source archive, so a later edit to the checkout
cannot change what was tested.

### Preserved state

Probes before and after the update:

- compare saved memory field by field, and its event history in order;
- compare the documents' source units;
- require the exact memory index entries;
- reject work left pending.

After a rollback, the stored rows must also match byte for byte, and the index
pointer, the update's provenance and the profile selection must equal their
state before the update.

Vectors follow the embedding identity:

- an unchanged identity requires unchanged vectors;
- a changed identity may replace vectors, but cannot excuse lost saved content;
- every document passage must have a vector of the right size with finite
  values.

### Hardware and interruptions

`--accelerator` states the mode the new build is expected to use, and the
predecessor runs it too. A pass does not establish untested hardware.

`--update-crash-at` can interrupt:

| Boundaries | Step |
|---|---|
| `update-checkpoint-sealed` | The checkpoint |
| `update-projection-converged` | Index synchronization |
| `update-runtime-selected` | Runtime selection |
| `update-data-verified` | Data verification |
| `maintenance-selected-before-reopen`, `maintenance-reopened` | Publishing the selected identity, and reopening |
| `update-proof-started`, `update-proof-journaled`, `update-proof-recalling`, `update-proof-finished` | The real search that proves the update |

Each fresh sandbox must then recover through an ordinary update and pass the
same checks, including the identical repeat. Source crash tests exercise every
boundary; an installed receipt names the exact boundaries it ran.

### Model-worker recovery

On a CUDA or Vulkan run, once the new build is running, the verifier ends the
sandbox daemon's model-worker processes from outside, as a crash would. It
touches only processes inside the sandbox. Then:

- The next search, with no retry, uses text no earlier step searched, so no
  cached query vector or rerank score can answer it. It must be fully ranked
  and find the seeded content.
- `daecore status --json` must show the query embedder and the reranker serving
  again on the configured provider, from a newer worker generation, with no
  standing failure.
- Repeating the search from before the kill must return the same results in
  the same order.

An answer from a CPU fallback cannot pass. This proves recovery from losing a
worker between calls, not from a device context that breaks during a call.

### Retiring the old runtime

The profile keeps a real predecessor Python process alive across the update.
Its installed startup hook must hold the runtime pin before the first product
import.

After a later memory write is accepted and searchable, the verifier restarts the
daemon with the sandbox's scheduled cleanup due. The cleanup must keep that
process's runtime, and a late import must still work. After the process exits,
later cleanup passes must remove the old runtime directory, including any
renamed copy awaiting disposal, while keeping:

- saved records and their ordered history;
- index entries and vectors;
- the later public memory result.

### An unsupported backup format

A synthetic fixture starts as a real public backup. The verifier changes its
format declaration and places it in the sandbox's backup list, so it is
deliberately no longer an authentic current backup.

- Public restore must refuse that format.
- Status must show it as unsupported and protected.
- Its complete bytes must survive cleanup unchanged.

This proves a refusal and retention boundary, not recovery of an old format.

### Storage measurements

Receipts separate logical, unique-file, allocated and externally shared bytes
from the free space on the containing volume. Volume free space is sampled
every 250 ms through the update and cleanup, and the largest gap between
samples is reported.

The samples include other activity on the machine, so they do not establish an
exact peak for one directory or a continuous one. Missing or partial filesystem
evidence cannot establish that files were physically removed, or that storage
was observed completely.

### External migrations

If an update needs a migration that deliberately lives outside the product,
rehearse that exact predecessor, migration, update and read-back in an isolated
home as a separate, recorded check. The update profile does not turn an
external migration into product code, or assume it happened.

## Full release lifecycle

`--profile release` runs the full cold lifecycle and its measurements:

- It skips the reusable model cache.
- It refuses the weak encryption fallback, and on Windows reads back the
  sandbox's key sealed with DPAPI, Windows' per-user data protection.
- `--accelerator` selects the runtime it expects. The Metal lane checks both
  automatic and explicit selection through public setup and status.
- It runs Doctor once more, after the same wait that setup uses, when nothing
  failed but a model test that could not run yet, such as when memory was
  short. The receipt keeps the refusal and the wait.

On `main`, CI runs this profile on Windows x64, macOS on Apple silicon and
Linux x64. Each machine installs the platform wheel through pipx with the Core
wheel that `core.lock` pins for that system. A nightly run repeats the profile
through uv. Changes under `core/` are tested separately until the app adopts
them.

The profile starts as soon as the three wheels are built, beside the relay
tests. It installs them from `release-candidate`, a bundle without relay
results that only this verifier accepts. `ci-gate` still requires the relay
tests to pass. Before uploading to TestPyPI, the release
workflow compares each platform's app and core wheels and the shared source archive
against the files that passed for that commit. It also checks each receipt
against the scenarios required on that platform, including the macOS
keychain and Linux keyring checks. Every recorded step must pass. The
workflow recalculates the timing summaries from the samples and applies
the same approved limits as the verifier. A measurement without a limit
still needs samples. [Releasing](releasing.md) has the steps.

The `isolated_update_preserves_runtime_and_memory` receipt step runs plain
`daecore update` against a local index containing only the candidate wheel. uv
asks that index first, so the candidate is the only Daecore the resolver sees,
while the launcher's locked tools still come from PyPI. The resolver must
identify and exclude a prerelease, or report a stable candidate already
current. The active runtime target and package bytes must match their
pre-update values, and exact inspection must return the same saved record.
The profile stops before intake and measurements if this check fails.
The [`published-update` profile](#published-update) covers upgrading from an
older stable release.

Every `release` and `update` run requires an indexed search that uses the
relevance mapping measured and packaged for the active runtime. A missing
mapping, or a result that cannot be confirmed, fails.

### Restore

Restore runs after a workspace is registered and its index published, so
restored records have somewhere supported to go. Memory read-back after each
lifecycle change waits, within a deadline, for a delivered structured result; a
temporary warm-up response cannot pass.

The normal restore leaves the service stopped. The next request then comes from
the [connection file for programs](../programs.md#the-connection-file), which
must start the service and return its tools. The receipt keeps how long that took
as `tools_ms`, to compare with the time limits of agent frameworks.

Normal and interrupted restore drills wait for the daemon to exit when idle
before approving a plan. A new write between approval and replacement still
invalidates the plan, and the verifier does not bypass that refusal.

### Moving memories between devices

After the timing measurements, the release profile moves memories between two
encrypted homes on the same machine. Import pauses the service and updates the
search index, so this check runs on its own before uninstall.

Both installed commands must refuse to run without a terminal. The verifier
then calls the installed export and import functions with answers for the
synthetic data. A separate process exports two memories and sends the code
through a private pipe. The receiving home already has one of the memories.

The verifier tries a wrong code before the right one and checks the preview,
the saved import result and the identities of both memories. It imports the
same file again, checks that no second arrival or duplicate event was
written and approves deletion of the file. A fully ranked search must find
the imported memory by its marker and ID. Inspection must return both exact texts.
This check leaves interactive code entry and moves between different
operating systems untested.

### Uninstall and setting up again

Public `uninstall` must leave the encrypted memory bundle and unrelated host
settings in place. A complete setup and an exact memory inspection then prove
the kept record can still be decrypted:

- Host wiring must be restored, and the orphan manifest, which describes the
  memory bundle uninstall kept, consumed.
- Adoption uses a complete setup. A setup that skips steps keeps the uninstall
  fence, which stops Daecore from starting until a complete setup passes its
  checks, by design.
- After proving the old configuration is gone, the verifier supplies its
  isolated port again before setting up. It does not restore an old runtime or
  workspace state to fake adoption.

### macOS keychain

The operating system's keychain is off by default. On a disposable GitHub-hosted
Mac, `--macos-keychain` creates a keychain the run owns and makes it the sandbox
home's only user search keychain and the default:

- Its `security` commands use the same redirected `HOME` as the installed
  processes, and keychain preferences follow that home.
- Every process uses the native macOS backend with weak encryption turned off.
- The receipt requires a strong-key read-back, restored sandbox preferences and
  the owned keychain's removal, checked before it is sealed.

The option refuses any other machine. A keychain path in an environment variable
alone does not isolate the current macOS backend.

### Linux keyring

Linux setup needs a desktop keyring. On a disposable GitHub-hosted Linux
runner, CI starts a private D-Bus session for the verifier. With
`--linux-keyring`, the verifier creates a GNOME keyring in the sandbox and
passes the session address to installed processes. The managed runtime must
store, read and remove a temporary credential. The verifier also checks that
Daecore can read its actual installation key. The session ends when the
verifier exits.

## Complete removal

Every profile ends a passed run the way a user leaves:

1. Public `uninstall --purge` must exit cleanly and leave no home, no Codex MCP
   entry or instruction block, no process running from the sandbox and nothing
   listening on its port. Synthetic user content in the host files must
   survive, and the uninstall record must read `purged`.
2. The installer that installed the package runs its own removal,
   `pipx uninstall daecore` or `uv tool uninstall daecore`. It must remove both
   launchers and the tool environment. The sandbox's `PATH` holds no installer,
   so uninstall leaves this step to the verifier, as it does on any machine
   whose installer is not on `PATH`. Uninstall's own removal is tested with a
   real installer in `tests/cli/test_launcher_command_removal.py`.
3. No file under the sandbox's host folders may still carry setup's ownership
   markers.

Both `quick` and `update` exercise removal after setup selects a managed
runtime. On Windows the launcher finishes removing the running environment.

The per-user control directory is not part of the home. The purge removes its
lock files, apart from the model queue's two, which a process running a model
keeps open. It keeps the purge record on purpose, so a stale launcher cannot
start a daemon again. Any other lock file left there, or a part of the directory
that cannot be listed, fails the check, and the receipt lists every remaining
entry.

A run whose exercise failed skips the removal, so a sandbox kept with
`--keep-sandbox` still holds the failed installation. Every profile except
`release` copies model files out of the home before removal and publishes the
verified bytes to the warm cache after shutdown.

## Isolation and cleanup

Every product home, store, port, host file and model-serving path belongs to
one run. Teardown happens before the receipt is sealed, so its result counts.

- **Installers.** For pipx, the verifier provisions a pinned installer
  interpreter under its own marked, user-level tooling folder. For uv, it uses
  the uv package installed in the verifier's interpreter and records its
  version.
- **Downloads.** Package download caches stay inside each disposable run.
- **Models.** Quick and update runs may reuse model files from a bounded cache keyed by
  content. The verifier hashes each one when it is added and reused, and never
  copies Daecore's verification records with it, so the new build runs its
  ordinary full verification.

### Test-only controls in installed runs

The verifier holds the test-only controls' lease, described in
[tests](tests.md#test-only-controls), through daemon cleanup:

- The `quick` and `update` profiles pass admission to their installed commands.
- `release` commands receive none, except explicit fault drills, and release
  verification keeps its strong-key requirement.

The real console wrappers and relay remain the entry points measured.

### Sandbox location on Windows

The disposable product folders live under `daecore-sandbox` at the root of the
system drive, normally `C:\daecore-sandbox`. The short path keeps runtime
folders below Windows' legacy path limit. One Windows account owns it, and a run
from another account is refused. Before writing its marker or any run data, the
verifier removes inherited access and grants the folder only to the current
user, SYSTEM and Administrators. Persistent tooling stays under the user's
LocalAppData folder.

### Failed and killed runs

- An ordinary product failure still tears its sandbox down.
- An unexpected verifier error keeps the sandbox, so the state needed to
  diagnose the verifier itself survives.
- A forcibly killed run is removed by a later verifier run only after one hour,
  once its run lease is free, its marker and resolved path match, and its daemon
  port is no longer listening.
- `--keep-sandbox` keeps the run and excludes it from that cleanup.

### Receipts

A receipt lists the closed set of steps it requires, and cannot pass when one is
missing. Its default file name includes the run id; a path you reuse is locked
for the run, and a concurrent owner is refused.

A failed child process writes its transcript at once under the tooling folder,
outside `dist/`, so a later hang cannot erase the earlier failure. A clean run
leaves no transcript. Under pytest the tooling folder is temporary and goes when
pytest ends, so pass `--tooling-root` with a private folder to keep a transcript.
Fix and commit a verifier defect and a product defect this check finds
separately.

## Related pages

- [Tests](tests.md): source tests and the checks before a push.
- [Releasing](releasing.md): the release profile's place in a release.
- [Schema versioning](schema-versioning.md): when an update changes a stored
  format.
