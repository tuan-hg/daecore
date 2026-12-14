# Daecore relay pilot

This Rust project builds `daecore-relay`, a standalone program for testing the
MCP connection. The [compiled core](../core/README.md) is a Python extension.
The relay needs its own process so an open chat can stay connected while
Daecore replaces a runtime.

Setup still writes the Python relay command. The Rust executable is a local
development build. Keep it out of host configurations and release packages.
It contains paths to this checkout and the selected Python installation.

## Build and compare

Use a [development environment](../CONTRIBUTING.md) and the Rust version in
[`core/rust-toolchain.toml`](../core/rust-toolchain.toml). Run the commands
from the repository root. On Windows, select the interpreter in PowerShell.

```powershell
$env:PYTHON_SYS_EXECUTABLE = (Get-Command python.exe).Source
```

On Linux or macOS, use the absolute path to the development interpreter.

```sh
export PYTHON_SYS_EXECUTABLE="$(command -v python)"
```

Check the generated Python relay before building.

```text
python scripts/relay_bundle.py --check
cargo build --locked --release --manifest-path relay/Cargo.toml
cargo test --locked --release --manifest-path relay/Cargo.toml
```

Pass the absolute path of the trusted binary to the
[relay comparison](../docs/development/tests.md#compare-relay-commands).
Cargo normally puts it under `relay/target/release/`. Windows adds `.exe`.
For example, in PowerShell, run

```powershell
$binary = (Resolve-Path relay/target/release/daecore-relay.exe).Path
python -m pytest tests/relay/contract --relay-executable="$binary"
python -m pytest tests/relay/contract/measure.py -s --relay-executable="$binary"
```

The second command alternates Python and Rust on the same test service. It
measures launch, tool listing, calls and memory across open pipes. A second
workload uses a real model-free service. Compare identical cases on a quiet
machine. The sampled launch peak includes observed child processes and can
miss short peaks. Linux proportional memory divides shared pages among their
users. Private memory alone can drop when a second process shares code pages.

## Check a quiet connection

Run the following drill separately on a machine with prepared CPU models.
Use a trusted Python relay from an earlier release for the third connection.
All three paths must be absolute. The service opens the model directory
read-only. Run one model service at a time.

```text
python -m pytest tests/relay/contract/quiet.py --relay-executable=PATH --relay-previous=SCRIPT --relay-models=DIR
```

The drill creates a temporary home and a synthetic Codex memory file.
It checks that three processes each hold one lease and find the same
memory with both models ready. It then closes both Python connections
and leaves the candidate alone for 65 seconds. A file edit must trigger
automatic sync before the next search. The service must release the last
lease and shut down after the candidate closes.

## How the connection works

- At build time, `contract.py` takes wire constants and a ticket test vector
  from the generated Python relay. It also compiles that file once for the
  launch helper. Rebuild after changing the relay, moving the checkout or
  replacing the interpreter.
- At startup, the executable gives the helper its own input pipe. The helper
  verifies both the embedded program and the generated file before loading
  code. It resolves the home, workspace switch and endpoint, then exits.
  A missing or changed file stops the launch. A cold start or repair uses
  the existing Python election and recovery code. No helper reads MCP input.
- Rust owns the host pipe, request IDs, deadlines, cancellation, discovery
  and conversation lease. It checks the published service identity before
  sending content. Each protected operation gets a fresh challenge and
  ticket. Its health check, challenge and request can share one pinned TLS
  connection. A peer that asks to close between steps gets a new pinned
  connection. A lost reply never authorizes a second tool execution.
- Each connection uses a private random key when it asks for a conversation
  lease. If an answer goes missing, a fresh authenticated request can recover
  that same lease until it expires or the relay releases it. Earlier relays
  that omit the key can still connect.
- The service retains responsibility for permissions, workspace selection,
  tool effects and model calls. A passing comparison covers the tested
  connection behavior. Installed host, packaging, update and recovery
  qualification are separate release checks.
