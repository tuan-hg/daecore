# Dependency updates

This page says how dependency updates arrive, what each kind needs before it
lands, and how to keep a development environment in step with the source tree.

## How updates arrive

Dependabot opens one grouped pull request a month for each ecosystem: Python
packages, the compiled core's Rust crates, and GitHub Actions. **ONNX Runtime
arrives on its own pull request**, because it cannot land without a newly
qualified reranker score mapping (see below). Security updates follow the
repository's security settings.

## What each update needs

| Update | Before it lands |
|---|---|
| A routine Dependabot Python pin or range | Lint, dependency-constraint tests and third-party dependency resolution on Linux for each supported Python; the merge push runs the three-platform verification. Only packages listed in the [coverage policy](../../scripts/ci_policy.py) qualify. |
| Other Python updates, native packages or workflow changes | Full per-push verification before merge, plus the affected tests for the changed dependency. Unknown and mixed changes use this tier. |
| `mcp` | One exact pin; the server suite's real transport and request-boundary tests. |
| `huggingface-hub`, `tokenizers`, `fastembed` | Routine hub-only Dependabot updates use the lightweight tier; other updates also need the model staging and download tests. The `huggingface-hub` range stops below its next major until that major is tested, and the evaluation tools' `transformers` pin can hold the development environment on an older release. Dependabot skips `huggingface-hub` majors while `fastembed` and `tokenizers` require an older one. |
| Ruff's range | `ruff check src tests tools scripts core` clean under the new release. Fix the findings, or ignore a rule in `pyproject.toml` with its reason beside it. Continuous integration installs the range `pyproject.toml` declares. |
| `onnxruntime` | A qualification project, not a routine update (below). |
| Rust crates in `core/` | Rebuild the core, then run `core/smoke.py`, the storage, retrieval and indexing suites, and the reopen check below. |
| pip, build and twine in the release workflows | Dependabot does not update them. Regenerate `.github/release-tools.lock` with the command in its header, then run the release-tier workflow tests in `tests/packaging`. |
| gitleaks and actionlint in CI | Dependabot does not update them. Set the new version and the Linux archive's SHA-256 from the release's checksums file in the lint job's install step, then run the [before-push checks](tests.md#validation-cadence) with the same releases. |
| A new Python minor | Rebuild the development environment on it, run the full suite, and update the CI matrix, `requires-python` and the classifiers. Keep the previous environment until then: a failure that also occurs there comes from neither the new interpreter nor the updated packages. |

**ONNX Runtime.** The runtime version is part of each reranker realization's
serving identity, and that identity binds the packaged score mapping. A new
runtime therefore needs new mappings qualified by actual device execution for
CUDA, Vulkan and Metal, with their provider startup and fallback checked. The
pin in `pyproject.toml` and `ONNX_RUNTIME_VERSION` in
`src/daecore/runtime_contracts.py` move together, with the new mappings. Two
tests stop a bump that skips this:
`tests/packaging/test_pyproject_dependencies.py` compares the pin with the
constant, and `tests/inference/test_rerank_profile_staging.py` pins the serving
identities. Never update those identities only to make the test pass.

**Rust crates.** A crate update keeps the core's package version, so an
installer that compares versions keeps the old build; rebuild the core from
source as in step 1 below. Then check that an index
written by the previous core still reopens and ranks the same: with the
previous core installed run `python core/reopen_check.py write <dir>`, then
with the rebuilt core run `python core/reopen_check.py read <dir>`.

## Keep your environment in step

The smoke gate includes `tests/packaging/test_development_environment.py`,
which fails when an installed package misses a declared requirement, or when
the installed core was built from crates that `core/Cargo.lock` no longer names.
To bring an environment back in line, run from the repository root, naming your
development interpreter:

1. Build and install the core from source (the prerequisites are in
   [core/README.md](../../core/README.md)). uv always rebuilds a directory named
   on its command line, so the same command refreshes the core after a crate
   update:

   ```text
   uv pip install --python <interpreter> ./core
   ```

2. Install the `runtime` and `dev` dependency groups:

   ```text
   uv pip install --python <interpreter> --group runtime --group dev
   ```

For a new Python minor, create the environment with that interpreter first,
then run both steps.
