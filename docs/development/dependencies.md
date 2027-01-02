# Dependency updates

This guide covers how dependency updates arrive, what each kind needs before it
lands, and how to keep a development environment in step with the source tree.

## How updates arrive

Dependabot groups monthly updates separately for Python packages, GitHub
Actions and the Rust crates of Core, Relay and the file checker. **ONNX Runtime
arrives on its own pull request**, because it cannot land without a newly
qualified reranker score mapping ([below](#onnx-runtime)). Security updates
follow the repository's security settings.

Dependabot cannot read the storage engine that the core bundles: SQLCipher, its
Python driver and OpenSSL. The `engine pins` workflow checks them once a month
and fails when one is behind its release line
([below](#the-bundled-storage-engine)).

Dependabot also cannot read the locked lists that Daecore installs from. The
`lock advisories` workflow checks them for security notices every Monday
([below](#security-notices-in-the-locked-lists)).

## What each update needs

| Update | Before it lands |
|---|---|
| A routine Dependabot Python pin or range | The lightweight checks ([below](#routine-python-updates)) |
| Other Python updates, native packages or workflow changes | Full per-push verification, plus the changed dependency's tests |
| `mcp` | One exact pin, and the server suite's real transport and request-boundary tests |
| `huggingface-hub`, `tokenizers` | The model staging and download tests ([below](#model-download-libraries)) |
| Ruff's range | A clean `ruff check src tests tools scripts core sdk` under the new release |
| `onnxruntime` | A qualification project, not a routine update ([below](#onnx-runtime)) |
| Rust crates in `core/` | A rebuilt core and its checks ([below](#rust-crates)) |
| Rust crates in `relay/` and `filesystem/` | A locked build, a dependency review, the [file checker tests](../../filesystem/README.md#continuous-integration) and the [relay checks](../../relay/README.md#build-and-compare) |
| SQLCipher, its driver or OpenSSL in `core/` | New pins, a rebuilt core and its checks ([below](#the-bundled-storage-engine)) |
| pip, build and twine in the release workflows | A regenerated tools lock ([below](#tools-dependabot-does-not-update)) |
| cibuildwheel and the core's build tools | A regenerated lock and a rebuilt core ([below](#tools-dependabot-does-not-update)) |
| mypy | A regenerated lock and a clean check of the Python SDK ([below](#tools-dependabot-does-not-update)) |
| gitleaks and actionlint in CI | A new version and checksum ([below](#tools-dependabot-does-not-update)) |
| cargo-deny or the Relay build image | A verified archive checksum or image digest and a full Relay run |
| A new Python minor | A rebuilt environment and the full suite ([below](#a-new-python-minor)) |

Unknown and mixed changes get full per-push verification.

### Routine Python updates

A routine Dependabot change to a Python pin or range needs lint, the
dependency-constraint tests and resolution of third-party dependencies on Linux
for Python 3.12, 3.13 and 3.14. The merge push then runs the verification on all
three platforms. Only packages listed in the
[coverage policy](../../scripts/ci_policy.py) qualify.

### Security notices in the locked lists

`python scripts/check_lock_advisories.py` looks up every version pinned in
`src/daecore/_release`, `.github` and `core/build-tools.lock` in the public
vulnerability database OSV. The weekly run fails when a newer version fixes a
notice, and its summary names that version. A notice that no version fixes yet is
listed as waiting and does not fail the run.

To move one package and leave the rest:

- For the lists that Daecore ships, run
  `python scripts/lock_runtime.py --upgrade-package <name>`.
- For a list in `.github` or `core/`, run the command in its header with
  `--upgrade-package <name>` added.

Check that only the named package changed, then run its tests from the table
above. A shipped list reaches users with the next release.

### Model download libraries

Routine Dependabot updates of `huggingface-hub` alone use the lightweight checks;
other updates of these two also need the model staging and download tests.

- The `huggingface-hub` range stops below its next major version until that
  version is tested.
- The evaluation tools' `transformers` pin can hold the development environment
  on an older `huggingface-hub`.
- Dependabot skips `huggingface-hub` majors while `tokenizers` requires an older
  one.
- Dependabot skips `tokenizers` 1.0 and later, which removed calls that Daecore
  uses. The move needs a change in the code and proof that both release models
  still get the same pieces.

### Ruff

Fix the new release's findings, or ignore a rule in `pyproject.toml` with its
reason beside it. CI installs the version pinned in `.github/ci-dev.lock`,
within the range declared in `pyproject.toml`.

### ONNX Runtime

The runtime version is part of each reranker build's serving identity, and that
identity binds the packaged score mapping. A new runtime therefore needs new
mappings, qualified by real runs on CUDA, Vulkan and Metal, with their provider
startup and fallback checked.

The pin in `pyproject.toml` and `ONNX_RUNTIME_VERSION` in
`src/daecore/runtime_contracts.py` move together, with the new mappings. Two
tests stop a bump that skips this:

- `tests/packaging/test_pyproject_dependencies.py` compares the pin with the
  constant;
- `tests/inference/test_rerank_profile_staging.py` pins the serving identities.

> [!WARNING]
> Never update those identities only to make the test pass.

### NVIDIA's CUDA packages

Daecore loads only some files from five of NVIDIA's packages, so an install
fetches only those files from inside the packages. `unused_package_files` in
`src/daecore/runtime_contracts.py` lists what it leaves out.
`src/daecore/_release/overlay-cuda.records` pins the digest of each package's
own list of files, and the install checks every file against that list. If any
part of this fails, the install downloads the whole packages.

`overlay-<mode>.sizes` beside it says how much each accelerator's packages
download, which setup shows before it starts.

After a change to these versions or to the left-out files, write the locked
lists again. This needs the package index:

```text
python scripts/lock_runtime.py
```

The CUDA provider cannot load without cuFFT and, on Linux, cuRAND, although no
model calls them. Small libraries of Daecore's own take their place, in
`src/daecore/inference/_cuda`. A new ONNX Runtime can call more functions than
they have, so run both models with them on Windows and on Linux before it
lands. [The build script](../../scripts/build_cuda_stand_ins.py) holds their
source and builds them again.

### Rust crates

Update each project's `Cargo.lock` in its own directory. When a dependency
is shared with the [file checker](../../filesystem/README.md), check both
lockfiles. Use the cargo-deny version in `.github/workflows/native-build.yml`.

- In `relay/`, run `cargo deny --locked check advisories licenses sources`.
- In `filesystem/`, run `cargo deny --locked --config ../relay/deny.toml check advisories licenses sources`.
- In `core/`, run `cargo deny --locked --config ../.github/core-deny.toml check licenses sources`.

Review new dependencies and their license texts, including bundled native
libraries. Keep the Core lock unchanged for Relay-only updates.

A crate update keeps the core's package version, so an installer that compares
versions keeps the old build. Rebuild the core from source, as in
[step 1 below](#keep-your-environment-in-step). Then check that an index written
by the previous core still reopens and ranks the same:

1. With the previous core installed, run `python reopen_check.py write <dir>`
   with the copies of `core/reopen_check.py` and `core/smoke.py` in that core's
   tag.
2. With the rebuilt core, run `python core/reopen_check.py read <dir>`.

Then run `core/smoke.py` and the storage, retrieval and indexing suites.

### The bundled storage engine

`core/build_backend.py` names the engine's three sources: the SQLCipher source
commit and the driver's source archive, each with its SHA-256, and OpenSSL as a
Conan recipe revision. `python scripts/check_engine_pins.py` compares them with
the upstream releases, and the monthly `engine pins` run does the same.

To update one:

1. Set the new source and its digest in `core/build_backend.py`. For OpenSSL,
   `conan list "openssl/<version>#*" -r conancenter` prints the recipe revision.
2. Set the versions that the build's own check and `core/smoke.py` expect.
3. Rebuild the core as for a [crate update](#rust-crates), then run
   `core/smoke.py` and the storage, backup, retrieval and indexing suites.
4. Open a store that the released core wrote with the new build, and a store
   that the new build wrote with the released core. Both must pass
   `PRAGMA cipher_integrity_check`.

The change reaches an installation only with a core release.

### Tools Dependabot does not update

- **pip, build and twine in the release workflows.** Regenerate
  `.github/release-tools.lock` with the command in its header, then run the
  release-tier workflow tests in `tests/packaging`.
- **cibuildwheel in the core build.** Regenerate `.github/cibuildwheel.lock`
  with the command in its header. The lock is part of the core's wheel cache
  key, so the next push rebuilds the core on every platform.
- **The tools that build the core.** Regenerate `core/build-tools.lock` with the
  command in its header. cibuildwheel and `daecore update --source` build only
  with these versions and hashes. The list is a build input, so the next push
  and the next source update rebuild the core.
- **mypy in the nightly run.** Regenerate `.github/mypy.lock` with the command in
  its header, then run it on the [Python SDK](../../sdk/python/README.md#run-the-tests).
- **gitleaks and actionlint in CI.** In the preflight job's install step, set the new
  version and the Linux archive's SHA-256 from the release's checksums file.
  Then run the [before-push checks](tests.md#before-you-push) with the same
  releases.
- **Native build tools.** In `native-build.yml` and `nightly.yml` under `.github/workflows`,
  update cargo-deny with the SHA-256 of its Linux x64 musl archive. Pin the manylinux 2.28 x64
  image by manifest digest. Recheck the dependency policy, imported glibc
  symbols and execution in the pinned image when either changes.
  The app wheel rehearsal uses the release tools and the Hatchling packages
  selected by `python scripts/ci_policy.py relay-tools` from the development
  lock. When Hatchling's dependencies change, check that both lists install
  together with the release version of `packaging`.

### A new Python minor

Rebuild the development environment on it, run the full suite, and update the
CI matrix, `requires-python` and the classifiers. Keep the previous environment
until then: a failure that also occurs there comes from neither the new
interpreter nor the updated packages.

## Keep your environment in step

The smoke gate includes `tests/packaging/test_development_environment.py`. It
fails when an installed package misses a declared requirement, or when the
installed core was built from crates that `core/Cargo.lock` no longer names. To
bring an environment back in line, run from the repository root, naming your
development interpreter:

1. Install the locked runtime and development dependencies.

   ```text
   uv pip install --python <interpreter> --require-hashes -r src/daecore/_release/runtime.lock -r .github/ci-dev.lock
   ```

2. Build and install Core from source. The prerequisites are in
   [core/README.md](../../core/README.md). uv always rebuilds a directory named
   on its command line, so the same command refreshes the core after a crate
   update:

   ```text
   uv pip install --python <interpreter> --no-deps ./core
   ```

   The runtime group pins the Core that the app ships. Installing that group
   afterwards can replace your source build with the pinned release.

3. Prepare acceleration and check the providers in that same environment:

   ```text
   <interpreter> scripts/prepare_dev_accelerator.py
   ```

   The command uses the hardware selection and locked accelerator packages
   that Daecore ships. It executes a small model on the selected GPU and
   separately on the CPU. On a CPU-only machine it checks the CPU. Pass
   `--accelerator cpu` to run just the CPU check in an existing GPU environment.
   Source runs use the execution profile recorded in their Daecore home.
   An empty home starts on CPU. For GPU benchmarks, use an isolated home
   with a verified GPU profile.

The smoke gate's environment test should then pass. For a new Python minor,
create the environment with that interpreter first, then repeat these steps.

## Related pages

- [Tests](tests.md#before-you-push): the checks before a push.
- [Releasing](releasing.md): publishing to PyPI.
