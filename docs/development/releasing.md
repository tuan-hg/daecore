# Releasing

This page is the procedure for publishing Daecore and its compiled core,
`daecore-core`, to PyPI. It is not part of the published source archive.

## Version numbers

Releases are numbered 0.3.N, and the last number may pass 99; the middle number
moves only for groundbreaking work. A breaking change can ship in any 0.3.N and
is listed first in the changelog, under Breaking. A number is never reused once
any file was uploaded under it, on TestPyPI too.

The core keeps its own numbers. Each Daecore release requires one exact core
version: the `daecore-core==` pin in `pyproject.toml`'s `runtime` group, and the
hashes of its three wheels in `src/daecore/_release/core.lock`.

A release candidate is `0.3.NrcK` for Daecore and `0.3.N-rc.K` in
`core/Cargo.toml`, whose wheel, and so the `daecore-core==` pin, spells it
`0.3.NrcK`. Each tag carries its own package's spelling: `v0.3.0rc1` and
`core-v0.3.0-rc.1`. A candidate stops after its TestPyPI rehearsal and never
reaches PyPI.

## How a release runs

Each package is released with two GitHub release events on one tag, `v<version>`
for Daecore and `core-v<version>` for the core, over one build:

1. **Publishing the GitHub release as a pre-release** runs the rehearsal. It
   refuses a tag whose commit has not passed `ci-gate`, builds once, keeps the
   build for 90 days, uploads it to TestPyPI, reads every file back and
   compares its bytes, then records a receipt of what it proved.
2. **Converting the pre-release into a release** publishes. It builds nothing,
   refuses anything but a plain X.Y.Z tag and any release without a receipt,
   publishes exactly the rehearsed files to PyPI, and reads every file back.
   Daecore's publication also waits until PyPI serves every core wheel its
   `core.lock` names.

The conversion is the approval; there is no other step. GitHub releases carry
the release notes and no files. `.github/workflows/publish.yml` and
`core-publish.yml` run the two events, with
[`scripts/release_run.py`](../../scripts/release_run.py) carrying the build
between them.

## Before the first release

Each registry trusts one workflow and one GitHub environment, so the repository
holds no upload token. On PyPI and TestPyPI, register `publish.yml` as the
trusted publisher of `daecore` in the `pypi` and `testpypi` environments, and
`core-publish.yml` as the trusted publisher of `daecore-core` in the
`core-pypi` and `core-testpypi` environments.

## Release steps

Run the commands in Git Bash from the repository root, with the development
environment from [CONTRIBUTING.md](../../CONTRIBUTING.md) active.

### 1. Prepare the commit

1. Set the version in `src/daecore/_version.py`.
2. Build the changelog entry from the notes in `changelog.d/`:

   ```text
   towncrier build --yes --version "$(python -m hatchling version)"
   ```

   Pass the version every time: without it, Towncrier trusts an installed
   copy's metadata, which can still name the previous release. 0.3.0 has a
   hand-written entry, so skip this step for it.
3. Commit with a message such as `release: 0.3.4`. A release commit changes only
   the version, `CHANGELOG.md` and the notes it consumed.
4. Run the [before-push checks](tests.md#validation-cadence), push, and wait for
   the commit's tests run to finish. A newer push to `main` cancels the older
   run, so push nothing else until it does.
5. Check that the commit may be released:

   ```text
   GH_TOKEN=$(gh auth token) python scripts/release_run.py gate --repo tuan-hg/daecore --sha <commit>
   ```

   A tag can never be moved or deleted, so a tag the release refuses uses up
   that version number. Check first.

### 2. Rehearse a changed core

Skip this step when the core is unchanged: Daecore's release then uses the core
version already on PyPI.

1. Set the version in `core/Cargo.toml`, then record it in `Cargo.lock`, which
   the core build refuses to change:

   ```text
   (cd core && cargo update --workspace)
   ```

   Set the matching `daecore-core==` pin in `pyproject.toml`, replace the
   contents of `core.lock` with that pin alone (its hashes come in step 3), and
   add the version's entry to `core/CHANGELOG.md`. Check with
   `python scripts/lock_runtime.py --check`, then commit, push and check the
   gate as in step 1.
2. Publish the core pre-release on that commit:

   ```text
   gh release create core-v<version> --target <commit> --prerelease --latest=false --title "daecore-core <version>" --notes-file <notes>
   ```

3. When its `core publish` run succeeds, write `core.lock` from the rehearsed
   wheels:

   ```text
   gh run download <run-id> --pattern 'core-*' --dir <new-folder>
   mkdir <new-folder>/wheels && cp <new-folder>/core-*/*.whl <new-folder>/wheels/
   python scripts/lock_runtime.py --core-wheels <new-folder>/wheels --require-all-platforms
   ```

4. Commit `core.lock`, push, and check the gate on that commit. Daecore's
   release is tagged on this commit.

### 3. Rehearse Daecore

```text
gh release create v<version> --target <commit> --prerelease --title "Daecore <version>" --notes-file <notes>
```

Use the version's section of `CHANGELOG.md` as the notes. The `publish` run
installs the wheel with the core `core.lock` names on every supported system
and Python version, then rehearses on TestPyPI.

### 4. Prove the exact files on your machine

Download the rehearsed build and the core wheels it was rehearsed with, then run
the release profile of the [installed verification](tests.md#full-release-lifecycle)
on them:

```text
gh run download <run-id> --name release-custody --dir <new-folder>/custody
gh run download <run-id> --name core-wheels --dir <new-folder>/core
python scripts/verify_installation.py --profile release --manifest <new-folder>/custody/release-custody.json --dependency-wheel <new-folder>/core/core-wheels/<the win_amd64 wheel>
```

### 5. Publish, core first

1. If the core changed, convert its pre-release, and wait until its
   `core publish` run succeeds. GitHub shows the release as final as soon as
   you convert it, before PyPI has the files.

   ```text
   gh release edit core-v<version> --prerelease=false --latest=false
   ```

2. Convert Daecore's pre-release:

   ```text
   gh release edit v<version> --prerelease=false --latest
   ```

Never convert a release candidate: it stops at TestPyPI, and its conversion
would be refused.

## When something fails

- **The gate refused the tag.** Re-run the commit's tests run until it passes,
  then re-run the release run with `gh run rerun <run-id>`.
- **A rehearsal failed after its build.** Re-run the failed jobs with
  `gh run rerun <run-id> --failed`; they reuse the same build. If the build
  itself is wrong, fix it and release the next version number.
- **A publication stopped partway.** Re-run it. Files PyPI already holds are
  checked against the rehearsed build and skipped, and the rest are uploaded.
- **The rehearsed build expired.** A release must follow its rehearsal within 90
  days; after that, rehearse a new version.
- **A published version is broken.** Nothing published is deleted: yank the
  version on PyPI and fix forward with the next number. A published core may
  stand alone without a Daecore release that uses it. Restoring data uses
  checkpoints, never a package downgrade.
