# Daecore relay pilot

This Rust project builds `daecore-relay`, a standalone program for testing the
MCP connection. The [compiled core](../core/README.md) is a Python extension.
The relay needs its own process so an open chat can stay connected while
Daecore replaces a runtime.

Setup still writes the Python relay command. The Rust pilot can run with
a different installation on the same platform. Only the test harness
supplies its launch arguments. Keep it out of host configurations and
release packages.

## Build and compare

Use a [development environment](../CONTRIBUTING.md) and the Rust toolchain
in [rust-toolchain.toml](rust-toolchain.toml). From the repository root,
check the generated launcher, formatting, Clippy, Rust tests and release
build with one command.

```text
python scripts/relay_build.py check
```

The command runs Cargo inside `relay/` with the selected Python. Relay and
Core keep independent Cargo manifests, locks, compiler pins and release
profiles. Keep compiler versions aligned unless a separate compatibility
review changes the check. A Relay dependency update leaves Core's build
inputs and release lock alone.

`python scripts/relay_build.py identity` prints a fingerprint of the files
declared in [Cargo.toml](Cargo.toml), the generated launcher and the
license and notices. A build also depends on its target, compiler and
Python environment. The fingerprint alone cannot identify a binary.

Pass the absolute path of the trusted binary to the
[relay comparison](../docs/development/tests.md#compare-relay-commands).
Cargo normally puts it under `relay/target/release/`. Windows adds `.exe`.
For example, in PowerShell, run

```powershell
$binary = (Resolve-Path relay/target/release/daecore-relay.exe).Path
python -m pytest tests/relay/contract --native-relay="$binary"
python -m pytest tests/relay/contract/portable.py --native-relay="$binary"
python -m pytest tests/relay/contract/measure.py -s --native-relay="$binary"
```

The first test run compares the two commands. The second copies the
executable into a temporary installation. It exercises the launcher
publisher, runtime switch and rollback with open connections. A cold start
reaches a test program that records the arguments the service would receive.
These tests use temporary runtime layouts. They do not install a release
or update a live host.

The last command alternates Python and Rust on the same test service. It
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
python -m pytest tests/relay/contract/quiet.py --native-relay=PATH --relay-previous=SCRIPT --relay-models=DIR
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
  launch helper. The executable pins the generated script by content.
  Changing the script requires a matching build. Moving the checkout does
  not. If Python uses a different bytecode format, the helper compiles
  the verified source.
- The test harness supplies the absolute base Python path, its SHA-256
  digest and the absolute launcher path. These arguments carry the same
  trust as the host command. Use a trusted Python installation. The digest
  covers the executable alone. Before each helper runs, Rust checks the
  paths and the interpreter against the original arguments. A replacement
  interpreter with different bytes needs an updated command.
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
