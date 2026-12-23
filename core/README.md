# Daecore compiled core

This guide covers building, testing and releasing `daecore-core`, the compiled
core that supplies Daecore's encrypted storage, keyword search, semantic search
kernel, in-database filters, the search model's tokenizer and the document
decoder's sandbox.
[PYPI.md](PYPI.md) describes what it supplies;
that file is the package's PyPI description.

**On this page:** [Versions and pinned inputs](#versions-and-pinned-inputs) · [Build from source](#build-from-source) · [Test](#test) · [Update Daecore from source](#update-daecore-from-source) · [Release](#release)

Daecore pins this dependency, and supported platform wheels need no compiler on
the user's computer. There is no separate search service or plaintext search
directory: Daecore stores the keyword index inside its encrypted database
transaction.

## Versions and pinned inputs

- `Cargo.toml` is the one owner of the package version.
- `Cargo.lock` fixes the Rust dependencies.
- `build_backend.py` fixes the SQLCipher source, its Python wrapper and the
  OpenSSL recipe. A monthly check reports when one is behind; the
  [dependency guide](../docs/development/dependencies.md#the-bundled-storage-engine)
  has the steps to update it.

The wrapper is installed under `daecore_core.sqlcipher`, so Daecore loads one
encryption driver, and SQLCipher's encrypted-file format is unchanged. A change
to the index layout is governed by Daecore's index schema, not by a second
format counter in the core.

## Build from source

### Prerequisites

- A C compiler, make and Perl. Windows also needs the Visual Studio C++ build
  tools.
- Rust. When it is not on PATH, the standard build helper prepares it in a user
  cache; the backend activates and checks that toolchain before compiling,
  without changing the global PATH. `MATURIN_NO_INSTALL_RUST` turns this off and
  requires an existing Rust toolchain.

uv installs the Python build tools listed in `core/build-tools.lock` and refuses
any other version or file. Conan builds or fetches the pinned
static OpenSSL; a first uncached build can take several minutes.

### Build and check

From the repository root, with the development interpreter:

```text
uv build --wheel ./core --python <interpreter> --build-constraints core/build-tools.lock --require-hashes --out-dir core-wheels
python -m pip install --force-reinstall --no-deps --no-index --find-links core-wheels daecore-core
python core/smoke.py
```

`--force-reinstall` matters after a crate update: the core keeps its package
version, so pip would otherwise keep the build already installed. The smoke
script should finish without errors.

### How builds are isolated

- **Output.** Build artifacts go under `CARGO_TARGET_DIR`, or `core/target` if it
  is unset. Each run creates a fresh private build folder.
- **Sources.** Downloaded sources are checksum-checked on the same file handle
  used to extract them. Extracted sources, generated C, driver objects and Rust
  output from earlier builds are never inputs to the next build, which adds
  compilation work to source builds.
- **Retention.** Three completed builds per interpreter and architecture are
  kept. Interrupted builds stay for diagnosis, because a compiler may outlive its
  backend.
- **OpenSSL cache.** Set `CONAN_HOME` to choose a build cache. Otherwise the
  backend keeps one cache per architecture in its build folder, shared by every
  source revision, so an ordinary change never recompiles OpenSSL. A cold Windows
  OpenSSL build uses JOM 1.1.4, a pinned Conan Center build tool, with at most
  four compiler jobs; only scheduling changes, not the recipe, crypto options or
  checks.
- **The wheel.** It carries no build tools or downloaded source trees. License
  notices accompany both compiled components and their dependencies.

## Test

- **The smoke script** (`core/smoke.py`) checks encryption, reopening with the
  key, refusal without a key, the keyword tokenizer, keyword write, read and
  ranking, serial and parallel Hamming distances, and the search model's
  tokenizer. It does not replace Daecore's transaction, recovery, ranking or
  scale checks.
- **Daecore's storage, retrieval and decoder tests** run from the source tree
  after the wheel is installed.
- **`tests/storage/test_native.py`** compares the search model's tokenizer with
  the `tokenizers` library on random text and random vocabularies.
- **The crate's own unit tests**, for the sign-code kernel, the scorer's
  seek-or-scan rule, the page cache and the search model's tokenizer, run with
  `cargo test --locked` from `core/`. Set `PYO3_PYTHON` to the development
  interpreter and keep `CARGO_TARGET_DIR` apart from the wheel's build folder;
  only Maturin enables `extension-module`.

## Update Daecore from source

`daecore update --source <checkout>` builds the app with its
[Rust relay](../relay/README.md#build-from-a-checkout-or-source-archive)
and installs the app and Core wheels together. It needs no published
`daecore-core` when the source is
under `core/`, but it needs the same build tools as above. Third-party
dependencies resolve normally, the OpenSSL cache stays reusable, and temporary
wheels are removed when the update finishes or fails.

A source update keeps the last three cores it selected under `core-wheels/` in
the Daecore home, keyed by the build inputs they were built from; deleting an
entry forces a rebuild.

- The build inputs are the files `[tool.daecore-core] build-inputs` names in
  `pyproject.toml`. The backend builds only from a copy of them.
- Changing any other file here, such as this README, `CHANGELOG.md` or
  `check_release.py`, reuses the kept core. Generated files under `core/target/`
  do not count either.
- `PYPI.md`, the PyPI description, is a build input, so changing it rebuilds the
  core.
- A change to any build input also makes an installed runtime out of date with
  the source.

The standalone Daecore source archive contains only the Python package; an
update from it resolves the separately published core normally.

## Release

`core-build.yml` builds and tests CPython 3.14 wheels on Windows x64, Linux x64
and Apple silicon macOS. Wheels are cached by the exact build inputs that
produced them, so per-push verification rebuilds only when those inputs change.
Every build that covers all three platforms also runs the release's own check of
the complete set, `core/check_release.py`, so a wheel that is missing a
component or carries the wrong tags fails on a push.
Linux wheels use the manylinux 2.28 baseline, a source archive stays available to
other platforms, and the package metadata limits installation to Python 3.14.

A release uses a `core-v<version>` tag and two release events over one build:

1. **Publishing the GitHub release as a pre-release** runs `core-publish.yml`.
   Once the tag's commit has passed CI, it builds the three wheels and the source
   archive once, in its own run and without the per-push caches, and keeps them
   for 90 days. It checks the tag, the wheels'
   metadata, required components, notices and the source archive, installs and
   exercises its own Linux wheel, then uploads the files to TestPyPI and reads
   every one back by digest.
2. **Converting the pre-release into a release** publishes exactly those files
   to PyPI without building, then reads every file back.

Each registry trusts that workflow through the protected `core-testpypi` and
`core-pypi` GitHub environments, and a manual run can publish to neither.
Publish the core before the Daecore release that requires it; the steps are in
[releasing](https://github.com/tuan-hg/daecore/blob/main/docs/development/releasing.md).

An unpublished wheel can be qualified through the ordinary sandbox verifier:

```text
python scripts/verify_installation.py --manifest dist/release-custody.json --dependency-wheel core-wheels/<platform-wheel>.whl
```

The verifier copies and hashes each supplied wheel inside its sandbox, and both
pip and uv install those captured bytes. For an update that changes the core's
API, pass the earlier wheel with `--baseline-dependency-wheel` and the new one
with `--dependency-wheel`; the verifier changes bindings only after proving the
earlier build's state. Ordinary public installs resolve the released core from
PyPI.
