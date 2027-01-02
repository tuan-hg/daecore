# Contributing

Thanks for your interest in Daecore. I build and maintain it on my own, so
please open an issue before starting anything bigger than a small fix, and we
can agree on the approach before you spend time on it. Bug reports, ideas and
questions are all welcome as issues. Report security problems privately, as
[SECURITY.md](SECURITY.md) describes, and follow the
[code of conduct](CODE_OF_CONDUCT.md) everywhere in the project.

## License

Contributions are accepted under the [Apache License 2.0](LICENSE), as its
section 5 describes. There is nothing extra to sign.

## Using AI tools

AI-assisted contributions are welcome. Say in the pull request which tools you
used and how, and review every line yourself: you are responsible for what you
submit.

## Setting up

Daecore develops on Python 3.14 with [uv](https://docs.astral.sh/uv/). From a
clone of the repository:

```text
uv venv --managed-python --seed --python 3.14
uv pip install --require-hashes -r src/daecore/_release/runtime.lock -r .github/ci-dev.lock
uv pip install --no-deps ./core
cd filesystem
cargo build --release --locked --target-dir target
cd ..
uv pip install --no-deps --build-constraint .github/ci-dev.lock -e .
uv run --no-sync python scripts/prepare_dev_accelerator.py
```

These install the locked dependencies and build this checkout's compiled
core into `.venv`. The [file checker](filesystem/README.md) runs from
`filesystem/target/release/`. Repeat the Cargo build after changing the
checker. The [core build guide](core/README.md#prerequisites) lists the
required build tools. Activate the venv as `uv venv` prints before
running the commands below. uv's own Python builds can load SQLite extensions,
which the compiled core needs on macOS, and `--seed` adds pip, which some tests
use.

The last command checks the machine's hardware and runs a small inference on
the CPU and the selected accelerator. A machine with a supported GPU can
exercise both in the same venv. On a CPU-only machine it checks CPU inference.

## Making a change

- Keep a pull request to one change, with tests for the behavior it changes.
  The [test guide](docs/development/tests.md) explains where tests belong.
- If you change a tool's arguments or replies, run `python scripts/gen_mcp_doc.py`
  and `python scripts/gen_python_sdk.py`. They rewrite the tool reference and the
  [Python SDK](sdk/python/README.md), and tests fail until both match.
- Before opening it, run `ruff check src tests tools scripts core sdk` and the
  tests the change touches, then the quick gate: `python -m pytest -m smoke`.
- If users would notice the change, add or update a
  [release note](changelog.d/README.md) in the same commit.

Releases are numbered 0.3.N; a breaking change can ship in any of them and is
marked `(breaking)` in the changelog.

History before the first public release was cleaned up: abandoned prototypes
and some sample data were removed, so older commits may not build.
