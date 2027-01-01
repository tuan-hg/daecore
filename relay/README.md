# Daecore relay

This Rust project builds `daecore-relay`, a standalone program for the
MCP connection. The [compiled core](../core/README.md) is a Python extension.
The relay needs its own process so an open chat can stay connected while
Daecore replaces a runtime.

Both setup and the manual `daecore-mcp` command use this program.
An update refreshes the saved commands that Daecore manages. Reconnect
once or restart the agent app if it still tries the old Python command.
If the program or its startup helper is missing or damaged, setup stops
before editing host files. Run `daecore update` to repair the installation.

A bare checkout has no selected connection program. To test from source,
use the checks below. For ongoing use, install the checkout with
`daecore update --source <checkout>` and run setup to connect your agent.

Daecore ships one wheel per supported platform and one source archive.
The release includes the relay and a separate [file checker](../filesystem/README.md)
under the app tag. Installing a wheel needs no Rust compiler.

Each native connection runs `daecore-relay` on Linux and macOS or
`daecore-relay.exe` on Windows. Windows reads the description
**Daecore Agent Connection**. Task Manager can list it separately
from the service and workers in **Daecore (n)**. One client can open
several connections. Use [`daecore status`](../docs/usage.md) for the
combined RAM reading on all three platforms.

## Build and compare

Use a [development environment](../CONTRIBUTING.md) and the Rust toolchain
in [rust-toolchain.toml](rust-toolchain.toml). From the repository root,
check the generated launcher, formatting, Clippy, Rust tests and release
build with one command.

```text
python scripts/relay_build.py check
```

The command runs Cargo in `relay/` and `filesystem/`. Each program and
the compiled core have separate manifests, locks and release profiles. Keep compiler versions aligned unless a separate compatibility
review changes the check. A Relay dependency update leaves Core's build
inputs and release lock alone.

`python scripts/relay_build.py identity` prints a fingerprint of the files
declared in the [relay](Cargo.toml) and [file checker](../filesystem/Cargo.toml)
manifests, the generated launcher, the license and the notices. A build also depends on its target, compiler and
Python environment. The fingerprint alone cannot identify a binary.

Pass the absolute path of the trusted binary to the
[relay comparison](../docs/development/tests.md#compare-relay-commands).
Cargo normally puts it under `relay/target/release/`. Windows adds `.exe`.
For example, in PowerShell, run

```powershell
$binary = (Resolve-Path relay/target/release/daecore-relay.exe).Path
python -m pytest tests/relay/contract --native-relay="$binary"
python -m pytest tests/relay/contract/portable.py --native-relay="$binary"
python -m pytest tests/relay/contract/measure.py -s --native-relay="$binary" --relay-executable=PREVIOUS
```

The first run checks the compiled program. The second copies the
executable into a temporary installation. It exercises the launcher
publisher, runtime switch and rollback with open connections. A cold start
reaches a test program that records the arguments the service would receive.
These tests use temporary runtime layouts. They do not install a release
or update a live host.

For `PREVIOUS`, use the absolute path of a trusted older standalone
command, such as the Python script from an earlier release. The last
command alternates the two versions on the same test service. It
measures launch, tool listing, calls and memory across open pipes. A second
workload uses a real model-free service. Compare identical cases on a quiet
machine. The sampled launch peak includes observed child processes and can
miss short peaks. Linux proportional memory divides shared pages among their
users. Private memory alone can drop when a second process shares code pages.

## Build from a source archive

Use Python 3.14, the pinned Rust compiler and a C toolchain including CMake.
Run these commands in a clean checkout. Use fresh output paths outside the
checkout and replace the placeholders with actual paths.

```text
python scripts/relay_source.py export <archive.tar>
python scripts/relay_source.py unpack <archive.tar> <digest> <destination>
python scripts/relay_artifact.py <crate> <output>
python scripts/relay_source.py compare <output>
```

The first command prints the archive's SHA-256 digest. Pass that digest
separately to the machine checking the archive. The second command compares
the archive with the complete source from that checkout, then prints the
extracted crate path. The crate contains the exact generated Python helper,
its content pin, both Rust projects, their lockfiles, the license and notices.
It can build on its own with `cargo build --release --locked` from the
crate directory and `PYTHON_SYS_EXECUTABLE` set to the absolute Python path.
Cargo still needs the locked dependencies or a populated cache.

The third command tests both Rust projects, inspects each executable
and gathers their dependency notices. On Windows it needs Visual Studio C++ tools
and the Windows SDK resource compiler (`rc.exe`) for the process name.
On Linux build inside the manylinux 2.28 image. On Apple silicon use the
macOS 11 deployment target. The last command checks the generated protocol
constants and packed helper byte for byte against the checkout. Run the
connection and portable drills above with the resulting program.

## Rehearse an app wheel with Relay

Use the development environment with Hatchling and the tools from
[`release-tools.lock`](../.github/release-tools.lock). Keep the
`Relay build SHA-256` line from the trusted build above separate from
the files it produced. This digest covers the target, exported sources,
both executables and license notices. The source archive and each executable
have their own digest, which covers less.

Choose a fresh output directory outside the checkout. Run on the same
platform as the build, using the directory from `relay_artifact.py`.

```text
python scripts/build_release.py --relay-wheel NEW_DIR --relay-build BUILD_DIR --relay-sha256 DIGEST
```

The builder puts the private reference wheel, source archive and custody manifest
in `NEW_DIR/control/`. From that same source archive it builds a second
Daecore wheel for this platform. The builder adds both programs
and their shared third-party notices under `daecore/_relay/`. The wheel uses the
existing `daecore/relay.py` helper. Its platform metadata and file list
change. All other members must match the reference wheel byte for byte.

Only the checked platform wheel appears at the top of `NEW_DIR`. Keep
its reported SHA-256 for installation checks. This local build leaves
`dist/` alone and refuses a release tag.

### Share one app source archive across platforms

From a clean checkout, run the first command once. Give each builder
the resulting `CONTROL` directory and send the printed manifest SHA-256
separately. Each builder must use the same commit.

```text
python scripts/build_release.py --relay-source CONTROL
python scripts/build_release.py --relay-from CONTROL --relay-manifest-sha256 HASH --unpack-relay SOURCE
python SOURCE/scripts/relay_artifact.py SOURCE/relay BUILD_DIR
python scripts/build_release.py --relay-from CONTROL --relay-manifest-sha256 HASH --relay-wheel NEW_DIR --relay-build BUILD_DIR --relay-sha256 DIGEST
```

Use fresh directories outside the checkout. Build the Linux program in
the glibc 2.28 image as described above. Use the `Relay build SHA-256`
from that platform's build for `DIGEST`.

The shared archive includes the Rust sources, locked dependencies list,
generated helper and program builder. The platform job verifies them
before extraction. The wheel inside `CONTROL` serves only
as a reference for comparing the shared files. Build an installable
wheel from the archive with the same backend as a checkout.

### Build from a checkout or source archive

`daecore update --source <checkout>` builds the app with Relay.
The checkout and the source archive use the same build backend. It
runs the locked Rust tests, checks the program and packages it with
its notices. A Linux developer wheel targets the build machine. Only
the release builder checks the manylinux compatibility level.

Use the pinned Rust compiler, Python 3.14 and the build tools above.
After the first source update, Daecore can reuse the installed program
when the inputs, platform, startup helper, notices and program all
match. A missing or stale verification record triggers a new build.
Core has its own build inputs. Installing a prebuilt wheel requires
no Rust compiler.

To test the developer build in isolation, prepare a local directory
with this platform's wheels from `runtime.lock`, `core.lock` and the
Hatchling requirements printed by `python scripts/ci_policy.py relay-tools`.
Fetch the locked Cargo dependencies before the offline test.

```text
python -m pytest tests/relay/contract/source_install.py --relay-tools=TOOLS
```

### Test the installed wheel

Use a trusted `uv` on PATH. Download its locked wheel for the current
platform to a separate directory. The tests install that dependency
and the exact Daecore wheel offline into temporary environments. They
use private copies so tests can safely replace a damaged file.

```text
python -m pip download --no-deps --only-binary=:all: --require-hashes -r src/daecore/_release/tools.lock -d TOOLS
```

Use the absolute path to the platform wheel and the `Local Relay wheel
SHA-256` printed by the trusted release builder. A digest calculated
from an unverified download cannot establish its origin. Run the three
checks separately.

```text
python -m pytest tests/relay/contract/installed.py --relay-wheel=WHEEL --relay-wheel-sha256=DIGEST --relay-tools=TOOLS
python -m pytest tests/relay/contract --relay-wheel=WHEEL --relay-wheel-sha256=DIGEST --relay-tools=TOOLS
python -m pytest tests/relay/contract/portable.py --relay-wheel=WHEEL --relay-wheel-sha256=DIGEST --relay-tools=TOOLS
```

The first drill checks the command installed by `uv tool install` in an
isolated profile. It also checks changed files, unexpected links and
repair at the same version. The second compares the installed program
launched directly and through the permanent host command. The third
copies the installed files into temporary runtime layouts for startup,
rollback and a purge with a connection still open. It checks that the
old command cannot start after removal and that reinstall works. These checks leave the user's host commands alone.
They cover the launcher environment. Full setup and the public release
verifier remain separate checks.

### Test the permanent command during updates

Use the same wheel and digest. For the managed install drill, also put
the platform's locked runtime and Core wheels in `TOOLS`. The tests use
temporary directories and a local service that needs no models.

```text
python -m pytest tests/relay/contract/managed.py --relay-wheel=WHEEL --relay-wheel-sha256=DIGEST --relay-tools=TOOLS
python -m pytest tests/relay/contract/qualification.py --relay-wheel=WHEEL --relay-wheel-sha256=DIGEST --relay-tools=TOOLS
```

The first run exercises activation, repair, profile changes
and launches during an update. It keeps chats open through rollback and
checks their memory accounting. By default, the two installations differ
in their notices. Add `--relay-previous=PROGRAM` to that run to
exercise two different executables. Use a trusted earlier build made
with the same generated helper. Both programs run with your permissions.

The second run keeps a Rust connection open while the installed
app runs `setup --refresh-templates --yes` and `setup --check` in a
temporary profile. It reads the files
for all eight hosts, including both Copilot locations, and the
[connection file for programs](../docs/programs.md#the-connection-file).
It starts each saved command and the manual `daecore-mcp` entry. The verifier checks
the running program, its startup
helper and the selected Python interpreter against the expected
installation. A missing or damaged program must fail the check
before setup changes the host files.

Each app supplies a program, its notices and a matching startup helper.
The installer verifies them and copies them into a private folder beside
the managed Python. The folder name identifies those files and the base
interpreter. A directory junction on Windows or a symbolic link on Linux
and macOS selects the folder for new chats.

An open connection holds its original files while the command switches.
The next publication can remove unused copies after checking their
contents and taking an exclusive lock. It skips the folder it just
replaced, damaged folders and files still in use. App rollback selects
the previous app's files through the same command.

### Test installed clients

Use a disposable OS account with no credentials and trusted CLI builds.
The test redirects the profile and gives each client only its own
Daecore settings. It sends no model prompt. A temporary profile cannot
prevent a third-party app from using an OS credential store or making
network requests.

Set `READERS` to the absolute path of a local JSON file. Each key names
one client to run. Give its executable as an array with one absolute
path. For a Grok Build installation that uses Node, supply the Node
executable and its CLI script. This example selects Codex and Grok Build.

```json
{
  "codex": ["/opt/clients/codex"],
  "grok": ["/opt/clients/node", "/opt/clients/cursor-agent/index.js"]
}
```

The other keys are `claude`, `copilot`, `antigravity`, `opencode`, `devin`
and `hermes`. Use the same wheel and local dependencies as the managed
installation check.

```text
python -m pytest -s tests/relay/contract/host_readers.py --host-readers=READERS --relay-wheel=WHEEL --relay-wheel-sha256=DIGEST --relay-tools=TOOLS
```

The test runs each client twice with the same settings. A repair moves
the program between launches. The old copy stays available, so a client
that saved its location could still connect. The test checks which
program ran and which requests reached the installed service. One open
connection must keep answering throughout.

Hermes keeps its own Python environment in each Hermes home. The test first
runs `hermes pm repair` with network access to build one in the temporary
profile. It needs a Hermes release that has this command.

Read the result for each client. Codex must return a healthy tool
response. Devin must confirm discovery and open a session.
Grok Build and Hermes must show all tool names. Claude Code and OpenCode
must report a connection. Copilot must open a session and request
the tool list. The test reports when Antigravity requests the tool
list but requires sign-in to open the conversation.

CI runs this check every Monday on Linux, with the
[newest release of each client](../.github/workflows/agent-apps.yml). Each runs
on its own disposable machine.

These checks cover fresh launches. Test signed-in conversations and
clients that reuse a background process separately.

### Verify the three installations together

CI [builds the three wheels](../.github/workflows/native-build.yml), then
[runs this rehearsal](../.github/workflows/relay.yml) on Windows x64,
Linux x64 and Apple silicon. For a combined run on one
machine, pass `tests/filesystem/test_file_checker.py` and every
`tests/relay/contract/test_*.py` file in one pytest command. Include
`installed.py`, `portable.py`, `managed.py` and `qualification.py` from
the relay contract folder. Add
`--relay-evidence=FILE` to the wheel options above. Pytest records each
case and checks the installed files again before writing the results.
Selecting only some tests or skipping a case cannot produce a passing
receipt.

`scripts/relay_matrix.py record` checks the results against the exact
app and Core wheels on that machine. Send its receipt digest separately
from the wheel and receipt. The `assemble` command needs all three
digests and the shared source. It verifies that the machines ran the
same cases and that each executable matches its target. The resulting
`packages/` contains one source archive and three platform wheels.
The accompanying `release-custody.json` records the checks for each system.
CI keeps the `release-custody` bundle for 90 days on `main` when the build
uses the released Core. Other runs keep it for one day. The Daecore tag
promotes the same wheels and source archive. Relay needs no separate tag.

## Check a quiet connection

Run the following drill separately on a machine with prepared CPU models.
Use a trusted earlier build made with the same generated helper for the third
connection. All three paths must be absolute. The service opens the model directory
read-only. Run one model service at a time.

```text
python -m pytest tests/relay/contract/quiet.py --native-relay=PATH --relay-previous=PROGRAM --relay-models=DIR
```

The drill creates a temporary home and a synthetic Codex memory file.
It checks that three processes each hold one lease and find the same
imported memory and the memory saved through `remember` with both models
ready. It then closes the other two connections
and leaves the candidate alone for 65 seconds. A file edit must trigger
automatic sync before the next search. The service must release the last
lease and shut down after the candidate closes.

## How the connection works

- At build time, `contract.py` takes wire constants and a ticket test vector
  from the generated Python startup helper. An exported crate verifies its pinned
  copy first and never looks for a nearby checkout. It compiles the file for the
  launch helper. The executable pins the generated script by content.
  Changing the script requires a matching build. Moving the checkout does
  not. If Python uses a different bytecode format, the helper compiles
  the verified source.
- For a standalone test the harness supplies the absolute base Python path, its SHA-256
  digest and the absolute launcher path. These arguments carry the same
  trust as the host command. Use a trusted Python installation. The digest
  covers the executable alone. Before each helper runs, Rust checks the
  paths and the interpreter against the original arguments. Repeat a standalone test with a new digest when the interpreter
  changes. A managed
  launch reads those settings from the verified folder of the running
  program. A later switch cannot redirect an open chat to another helper.
- The private Python must have a single name on disk. The installer and
  every start refuse a file that has a second one.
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
  that same lease until it expires or the relay releases it.
- The service retains responsibility for permissions, workspace selection,
  tool effects and model calls. A passing comparison covers the tested
  connection behavior. Installed host, packaging, update and recovery
  qualification are separate release checks.
