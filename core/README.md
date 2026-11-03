# Daecore compiled core

`daecore-core` supplies Tantivy keyword search and SQLCipher in one Python wheel.
Daecore pins this dependency. Supported platform wheels require no compiler on the
user's computer. There is no separate search service or plaintext search directory:
Daecore stores the keyword components inside its encrypted database transaction.

The package version has one owner, `Cargo.toml`. `Cargo.lock` fixes Rust dependencies;
`build_backend.py` fixes the SQLCipher source, its Python wrapper, and the OpenSSL
recipe. The wrapper is installed under `daecore_core.sqlcipher`, so Daecore loads
one encryption driver. SQLCipher's existing encrypted-file format is unchanged.
An index-layout change is governed by Daecore's index schema, not a second core
format counter.

## Development

Core source builds require a C compiler, make, and Perl. Windows also needs
the Visual Studio C++ build tools. Pip supplies Python build requirements and,
when Rust is absent from PATH, the standard build helper prepares it in a user
cache. The backend activates and checks that toolchain before compiling storage;
it does not change the global PATH. `MATURIN_NO_INSTALL_RUST` disables automatic
setup and requires an existing Rust toolchain. Conan builds or fetches the pinned
static OpenSSL dependency; a first uncached build can take several minutes.

From the repository root, with the development interpreter:

```text
python -m pip wheel ./core --no-deps --wheel-dir core-wheels
python -m pip install --force-reinstall --no-deps --no-index --find-links core-wheels daecore-core
python core/smoke.py
```

`--force-reinstall` matters after a crate update: the core keeps its package
version, so pip would otherwise keep the build already installed.

Build artifacts go under `CARGO_TARGET_DIR`, or `core/target` if unset. Each invocation
creates a fresh private build directory. Downloaded sources are checksum checked on
the same descriptor used for extraction; extracted sources, generated C, driver objects
and Rust output from earlier builds are never executable inputs to the next build.
This adds compilation work to source builds. Three completed builds per interpreter and
architecture are retained; interrupted builds remain available for diagnosis because a
compiler may outlive its backend. Set `CONAN_HOME` to select a build cache;
otherwise the backend uses one cache per architecture inside its build directory, shared
by every source revision so an ordinary change never recompiles OpenSSL. No build tools or
downloaded source trees are shipped in the wheel. License notices accompany both
compiled components and their dependencies.

Cold Windows OpenSSL builds use JOM 1.1.4, a pinned Conan Center build tool, with
at most four compiler jobs. Only build scheduling changes; the pinned OpenSSL
recipe, crypto options and qualification checks stay the same.

Run storage and retrieval tests from the Daecore source tree after installing the
wheel. The companion smoke checks encryption, keyed reopen, refusal without a key,
the keyword tokenizer, keyword write/read/rank, and serial and parallel Hamming
distances. It does not replace Daecore's transaction, recovery,
ranking, or scale checks. The crate's own unit tests (the sign-code kernel, the
scorer's seek-or-scan rule and the page cache) run with `cargo test --locked`
from `core/`, with `PYO3_PYTHON` naming the development interpreter and
`CARGO_TARGET_DIR` kept apart from the wheel's build directory; only Maturin enables `extension-module`.

`daecore update --source <checkout>` builds both local packages and installs their
wheels together. It does not need a published `daecore-core` when its source is
present under `core/`. The same source-build tools listed above must be available.
Third-party dependencies still resolve normally. The pinned OpenSSL cache remains reusable;
temporary wheels are removed when the update finishes or fails. Core source
changes affect update currency; generated files under `core/target/` do not.

The standalone Daecore source archive contains only the Python package; updating
from that archive resolves the separately distributed core dependency normally.
A source update keeps the last three cores it selected under `core-wheels/` in
the Daecore home, keyed by the core build inputs they were built from; deleting an
entry forces a rebuild. When only `core/README.md` changes, a qualified cache
entry can retain its compiled members and refresh the wheel description and
file hashes. This requires a recorded source identity and wheel digest from a
successful runtime selection. Older entries without that evidence rebuild.

## Release

`core-build.yml` builds and tests CPython 3.12, 3.13 and 3.14 wheels on
Windows x64, Linux x64, and both macOS architectures. A wheel set is cached by
the exact core build inputs that produced it, so per-push verification rebuilds
only when those inputs change, then for Linux, Windows and Apple silicon macOS;
Intel macOS is built on a release, or by running that workflow directly. Linux
wheels use the manylinux 2.28 baseline. A source archive
remains available to source builders. Package metadata limits installation to
these three Python minors.

Publish a companion release with a `core-v<version>` tag after reviewing its
platform results, in two steps on that one tag. Publishing the GitHub release as
a pre-release rehearses `core-publish.yml`: a build from the tag is verified and
uploaded to TestPyPI, then one wheel is read back from TestPyPI, compared by
digest with the one that run built, installed and exercised. Changing the
pre-release into a release builds from the tag again and publishes to PyPI. The
release run checks its own build and does not depend on the rehearsal having
run, so the two steps are the operator's procedure. Each run checks the tag, all
twelve wheels, their metadata, required components, notices, and source archive
before publication. Configure the TestPyPI and PyPI projects `daecore-core` with
that workflow as their trusted publisher, bound to the protected `core-testpypi`
and `core-pypi` GitHub environments respectively; a manual dispatch can publish
to neither. Publish this dependency before releasing a Daecore package that
requires it: the main package's own rehearsal installs the compiled core from
the public index. Main-package tags remain `v<version>`.
The main release gate installs its wheel from PyPI with a binary-only compiled
dependency and runs the core smoke check before publishing.

An unpublished wheel can be qualified through the ordinary sandbox verifier:

```text
python scripts/verify_installation.py --manifest dist/release-custody.json --dependency-wheel core-wheels/<platform-wheel>.whl
```

The verifier copies and hashes each supplied dependency inside its sandbox. Both
pip and uv use those captured bytes. For an update that changes the core API,
pass the predecessor wheel with `--baseline-dependency-wheel` and the candidate
with `--dependency-wheel`; the verifier changes bindings only after proving the
predecessor's state. Ordinary public installs resolve the released dependency from PyPI.
