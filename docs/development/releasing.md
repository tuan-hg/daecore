# Releasing

This guide is the procedure for publishing Daecore and its compiled core,
`daecore-core`, to PyPI. It is not part of the published source archive.

**On this page:** [Version numbers](#version-numbers) · [How a release runs](#how-a-release-runs) · [First release](#before-the-first-release) · [Steps](#release-steps) · [Failures](#when-something-fails)

## Version numbers

Releases are numbered 0.3.N, and the last number may pass 99; the middle number
moves only for groundbreaking work. A breaking change can ship in any 0.3.N. The
changelog lists it first under Improved and marks it `(breaking)`. A number is
never reused once any file was uploaded under it, on TestPyPI too.

The core keeps its own numbers. Each Daecore release requires one exact core
version:

- the `daecore-core==` pin in `pyproject.toml`'s `runtime` group;
- the hashes of its three wheels in `src/daecore/_release/core.lock`.

Keep the pin and hashes in place while developing Core. You can release Daecore
with those wheels even if the checkout builds a newer Core. Change the
app pin and hashes together when you decide to ship the new Core.

If the app on `main` already needs the newer Core, `core.lock` holds the pin
without hashes. CI then tests the app with the Core it builds from the
checkout. No Daecore release can be built until the new Core is released and
its hashes are back.

A release candidate is spelled differently in each place:

| Where | Spelling |
|---|---|
| Daecore's version | `0.3.NrcK` |
| `core/Cargo.toml` | `0.3.N-rc.K` |
| The core's wheel, and so the `daecore-core==` pin | `0.3.NrcK` |
| Daecore's tag | `v0.3.NrcK`, such as `v0.3.0rc1` |
| The core's tag | `core-v0.3.N-rc.K`, such as `core-v0.3.0-rc.1` |

A candidate stops after its TestPyPI rehearsal and never reaches PyPI.

## How a release runs

Each package is released by two GitHub release events on one tag, `v<version>`
for Daecore and `core-v<version>` for the core, over one build:

1. **Publishing the GitHub release as a pre-release** runs the rehearsal. It
   refuses a tag whose commit has not passed `ci-gate`. Daecore uses the
   files that passed on that commit. Core builds during its own rehearsal.
   Each workflow keeps its build for 90 days, uploads it to TestPyPI, reads every file
   back and compares its bytes, then records a receipt of what it proved.
2. **Converting the pre-release into a release** publishes. It builds nothing,
   and refuses anything but a plain X.Y.Z tag and any release without a
   receipt. It publishes exactly the rehearsed files to PyPI and reads every
   file back. Daecore's publication also refuses to start until PyPI serves every
   core wheel its `core.lock` names. Afterwards Windows, macOS and Linux each
   install the release from PyPI as a new person does and finish first setup.

The conversion is the approval; there is no other step. GitHub releases carry
the release notes and no files. `.github/workflows/publish.yml` and
`core-publish.yml` run the two events, with
[`scripts/release_run.py`](../../scripts/release_run.py) carrying the build
between them.

## Before the first release

Each registry trusts one workflow and one GitHub environment, so the repository
holds no upload token. On PyPI and TestPyPI, register these trusted publishers:

| Package | Workflow | Environments |
|---|---|---|
| `daecore` | `publish.yml` | `pypi` and `testpypi` |
| `daecore-core` | `core-publish.yml` | `core-pypi` and `core-testpypi` |

## Release steps

Run the commands in Git Bash from the repository root, with the development
environment from [CONTRIBUTING.md](../../CONTRIBUTING.md) active.

### 1. Prepare the commit

1. Set the version in `src/daecore/_version.py`.
2. Check the [pending notes](../../changelog.d/README.md) and read the draft.
   The tests catch misplaced notes that Towncrier would miss.

   ```text
   python -m pytest -q tests/packaging/test_release_notes.py
   towncrier build --draft --version "$(python -m hatchling version)" --date "$(date '+%B %-d, %Y')"
   ```

   Combine notes that describe the same outcome. Check each section for
   repeated explanations, missing upgrade steps and changes to commands or
   agent tools. Edit the source notes and preview again, then build the entry.

   ```text
   towncrier build --yes --version "$(python -m hatchling version)" --date "$(date '+%B %-d, %Y')"
   ```

   **Pass the version every time.** Without it, Towncrier trusts an installed
   copy's metadata, which can still name the previous release.

3. Put the most important notes first under each heading of the new entry in
   `CHANGELOG.md`. Towncrier sorts them alphabetically. Keep the marked
   `(breaking)` and `(security)` notes at the top, then lead with what affects
   the most people or could lose data. Run the test from step 2 again, which also
   checks the finished entry.
4. Commit with a message such as `release: 0.3.4`. A release commit changes only
   the version, `CHANGELOG.md` and the notes it consumed.
5. Run the [before-push checks](tests.md#before-you-push), push, and wait for the
   commit's tests run to finish. A newer push to `main` cancels the older run, so
   push nothing else until it does.
6. Check that the commit may be released:

   ```text
   GH_TOKEN=$(gh auth token) python scripts/release_run.py gate --repo tuan-hg/daecore --sha <commit> --locked-core
   ```

   It prints `gate_run=` and the passing run's address. Otherwise it names the
   run that failed or says there is none yet. For Daecore, `--locked-core`
   requires the pinned wheels and all three installed verifier jobs to
   have passed on this commit. Only the Core release in step 2 omits it.
7. For a Daecore release, run the [nightly checks](tests.md#continuous-integration)
   on this commit and read their result:

   ```text
   gh workflow run nightly.yml --ref main
   ```

   Only a release commit can show the newest published release updating to the
   next one, and users meet that update first. The gate in step 6 does not
   include these checks.

> [!CAUTION]
> A tag can never be moved or deleted, so a tag the release refuses uses up that
> version number. Check the gate before you tag.

### 2. Rehearse a changed core

Skip this step if Daecore will keep its pinned Core. If you are adopting
a new Core, rehearse it before tagging Daecore.

1. Set the version in `core/Cargo.toml`, then record it in `Cargo.lock`, which
   the core build refuses to change:

   ```text
   (cd core && cargo update --workspace)
   ```

2. Check that the version's entry in `core/CHANGELOG.md` covers every change to
   the package since the last tag (`git log core-v<last>..HEAD -- core`). Leave
   the app's `daecore-core==` pin and `core.lock` intact. If `core.lock` has no
   hashes, set the new version in both instead, because a pin without hashes
   must match the Core in the checkout. Check the current locks.

   ```text
   python scripts/lock_runtime.py --check
   ```

   Commit, push and check the gate as in step 1, without `--locked-core`.
3. Publish the core pre-release on that commit:

   ```text
   gh release create core-v<version> --target <commit> --prerelease --latest=false --title "daecore-core <version>" --notes-file <notes>
   ```

4. When its `core publish` run succeeds, set the `daecore-core==` pin in
   `pyproject.toml` to the rehearsed wheel version. Write `core.lock` from
   those wheels.

   ```text
   gh run download <run-id> --pattern 'core-*' --dir <new-folder>
   mkdir <new-folder>/wheels && cp <new-folder>/core-*/*.whl <new-folder>/wheels/
   python scripts/lock_runtime.py --core-wheels <new-folder>/wheels --require-all-platforms
   ```

5. Commit `pyproject.toml` and `core.lock` together, push, and check the gate
   on that commit with `--locked-core`. CI can use the rehearsed wheels
   before they reach PyPI. Tag Daecore only after that check passes.

### 3. Rehearse Daecore

Wait for the commit's `ci-gate` on `main`. For a Daecore release it includes
the [installed release checks](installed-verification.md#full-release-lifecycle)
on Windows, macOS and Linux. Each machine installs the package with its released
core, exercises setup, use, update, backup, restore and uninstall, then keeps
its passing receipt for 90 days. The same run keeps `release-custody` for
90 days. It contains the Windows x64, Linux x64 and Apple silicon wheels
and one source archive. Each wheel includes its own Rust connection
program. All four files use the Daecore version and tag.

Use the version's section of `CHANGELOG.md` as the notes:

```text
gh release create v<version> --target <commit> --prerelease --title "Daecore <version>" --notes-file <notes>
```

The `publish` run downloads the files from the passing run on that commit.
Recompiling can change the executable even with the same source. Publication
therefore checks the original files against all three receipts and repeats
the install checks for every supported launcher Python. If those files have
expired, run full CI on the release commit again before rehearsing.

### 4. Publish, core first

1. If the app adopted a new Core, convert its pre-release and wait until its
   `core publish` run succeeds. GitHub shows the release as final as soon as you
   convert it, before PyPI has the files.

   ```text
   gh release edit core-v<version> --prerelease=false --latest=false
   ```

2. Convert Daecore's pre-release:

   ```text
   gh release edit v<version> --prerelease=false --latest
   ```

> [!WARNING]
> Never convert a release candidate. It stops at TestPyPI, and its conversion
> would be refused.

## When something fails

- **The gate refused the tag.** Re-run the commit's tests run until it passes,
  then re-run the release run with `gh run rerun <run-id>`. If the tag
  lacks a valid Core pin or any platform hash, fix the pin and lock together
  and release the next version from a passing commit.
- **A rehearsal failed after its build.** Re-run the failed jobs with
  `gh run rerun <run-id> --failed`; they reuse the same build. If the build
  itself is wrong, fix it and release the next version number.
- **A release profile failed on main.** Open the `tests` run's
  `release-profile-failure-<attempt>-<runner>` artifact for the affected
  system, such as `release-profile-failure-1-ubuntu-latest`. It holds the receipt and the
  failed commands' transcripts. Re-run failed jobs for a temporary download
  failure. For a Daecore defect, fix it and wait for the new commit to pass
  before tagging. If any passing receipt expired, run the tests workflow
  again on the release commit on `main` before rehearsing.
- **A publication stopped partway.** Re-run it. Files PyPI already holds are
  checked against the rehearsed build and skipped, and the rest are uploaded.
- **The rehearsed build expired.** A release must follow its rehearsal within 90
  days; after that, rehearse a new version.
- **The `public install` job failed after publication.** PyPI already serves the
  release. Read the job's log, and re-run the job for a temporary download
  failure. If new people cannot install it or finish setup, treat the version as
  broken.
- **A published version is broken.** Nothing published is deleted: yank the
  version on PyPI and fix forward with the next number. Yank first: every push
  runs the one-line installers, which install the newest Daecore on PyPI, so a
  version that cannot be installed or started fails `ci-gate` until it is
  yanked, and the fix cannot pass the release gate before then. A published
  core may stand alone without a Daecore release that uses it. Restoring data
  uses checkpoints, never a package downgrade.

## Related pages

- [Installed verification](installed-verification.md): the release profile in
  detail.
- [Tests](tests.md#continuous-integration): what CI runs for a release
  candidate.
- [Dependency updates](dependencies.md): the release tools' own updates.
