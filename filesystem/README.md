# Daecore file checker

The `daecore-file-check` program checks one directory at a time. The
workspace monitor uses two processes. A slow drive can occupy one
while the other checks a different workspace.

Python sends a path and any recorded identity through a private pipe.
The worker reads directory metadata and checks whether it can list the
directory. It never opens documents. Python owns the timeouts and all
changes to workspace registrations and agent memory.

- A workspace can follow a move only when the volume, file ID and creation
  time match. A different directory at the registered path needs approval.
- An agent memory folder stays at the approved path. The agent can
  recreate that folder. Daecore does not follow it to another location.
- A failed check cannot prove that a folder is missing.

## Build and test

From this directory, run the locked build with the pinned Rust toolchain.

```text
cargo test --release --locked
cargo build --release --locked --target-dir target
```

Windows builds need the Visual Studio C++ tools and Windows SDK.
A checkout runs the release binary in `filesystem/target/release/`.
Build it before you run Daecore from source. Repeat the build after
changing the checker. Daecore cannot check folders without the program.

From the repository root, test fresh and repeated checks on real folders.

```text
python -m pytest tests/filesystem/test_file_checker.py tests/workspace/test_checker_faults.py
```

## Continuous integration

The [filesystem workflow](../.github/workflows/filesystem.yml) checks
formatting, runs Clippy and tests the checker on Windows x64, Linux x64
and Apple silicon. It also tests timeouts and worker replacement.
The full CI gate requires these jobs to pass.

The [native build](../.github/workflows/native-build.yml) packages the
checker and the connection relay in one wheel per platform. On Linux,
it runs the packaged checker in a glibc 2.28 image before uploading
the wheel. The [installation tests](../relay/README.md#verify-the-three-installations-together)
check the installed programs together.

Each program has its own Cargo manifest, dependency lock and executable.
An installed checker must match its wheel record. A source update can
reuse both programs only when their inputs and installed files still
match.
