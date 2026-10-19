# Quickstart

Set up Daecore, connect an agent, and check that a saved memory is available in
a fresh session. Workspace documents are optional; memory works without them.

> **Before the first release:** Daecore is not yet published on PyPI. The package
> installation below requires publication of both `daecore` and `daecore-core`.
> The remaining steps also apply to an existing installation.

Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies.

## Requirements

| Requirement | What to check |
|---|---|
| Windows 11 x64 | This is the supported platform. Linux and macOS have [portability checks](limitations.md#supported-operating-conditions), without full operational qualification. |
| Python `>=3.12,<3.15` | Both Daecore and `daecore-core` require this range. The commands below select Python 3.13 explicitly. |
| pipx | Installs the command in its own Python environment. Installation instructions follow below. |
| Local storage | Keep Daecore's home outside cloud-sync folders and network drives. Allow space for runtime packages, models, indexes and checkpoints. |
| Download access | Package and model downloads are needed during preparation and some updates. Local inference requires no LLM API key. |
| An installed MCP-compatible agent | Needed for agent access. The command line also works independently. |

A GPU is optional. Setup selects and verifies a profile for the available
hardware; CPU search runs without the GPU reranker. Model and runtime storage
varies by profile. Allow additional space while downloads and updates are
prepared. See [operating limits](limitations.md) before choosing storage.

## 1. Prepare Python and pipx

Open PowerShell and check for Python 3.13:

```powershell
py -3.13 --version
```

If it is missing, install the 64-bit version with
[WinGet](https://learn.microsoft.com/windows/package-manager/winget/):

```powershell
winget install --exact --id Python.Python.3.13 --architecture x64
```

Alternatively, choose the Python 3.13 **Windows installer (64-bit)** from
[python.org](https://www.python.org/downloads/windows/). Close and reopen
PowerShell, then retry the version check.

Install pipx and add its commands to PATH:

```powershell
py -3.13 -m pip install --user pipx
py -3.13 -m pipx ensurepath
```

Open a new terminal and check:

```powershell
pipx --version
```

If Python 3.12 or 3.14 is already installed, substitute that version in these
commands and in the installation below. Selecting it explicitly avoids using
an unsupported system default. See the [pipx installation guide](https://pipx.pypa.io/latest/how-to/install-pipx.html)
if pipx is still unavailable.

## 2. Install the release and run setup

Once the release is available:

```bash
pipx install --python 3.13 daecore
daecore setup
```

Setup works from any directory. It prepares a managed runtime from the installed
release, downloads and verifies the models, connects selected hosts, and checks
service readiness. It does not register the current directory as a workspace.
The first preparation includes downloads and model checks; later starts reuse
the prepared files.

The setup picker lets you choose agent connections and native-memory imports.
Detected memory sources are preselected: deselect any source that should not
be imported. Connection and import are separate choices. Original memory files
stay in place.

| Setup changes | Scope |
|---|---|
| Daecore data and runtime | Local files under the Daecore home, normally `~/.daecore`; setup reports location or storage problems. |
| Agent configuration | Daecore-owned MCP entries and supported user-level instructions or hooks. Unrelated configuration is preserved. |
| Existing agent notes | Consented Claude Code and Codex memory is mirrored and synchronized. |
| Workspace documents | Added separately through `daecore add`; setup preserves existing registrations and includes needed repairs in its plan. |

Saved and imported memories are shared across your installation; workspaces scope documents, not memory.

Read the completion result and any next action. A partial result is not full
readiness. If setup is cancelled, completed work remains available to the next
attempt. If the command is missing, follow
[PATH troubleshooting](troubleshooting.md#daecore-is-not-found-after-installation).

To choose a host explicitly, use its
[setup command](integrations/README.md#hosts). For another MCP host:

```bash
daecore setup --guide
```

This prints the connection guidance without applying changes. Add the rendered
entry through the host's supported user-level configuration.

## 3. Check the connection and first memory

Start a **new session** in a selected agent. Ask it to call Daecore's `health`
tool and report any unavailable checks. Configuration written to disk does not
prove the host loaded it; the [host guides](integrations/README.md) cover loading
and connection details.

Then use a harmless fact that should remain in memory. For example:

```text
Remember in Daecore: Cedar project documents use UK English.
```

Check that the agent actually called `remember` and received a successful save
result. Start a fresh session, or use a second connected agent, and ask:

```text
Which language style do Cedar project documents use? Check Daecore.
```

The check succeeds when the agent retrieves the saved note through Daecore and
answers from it. An answer from the current conversation alone does not check
the connection. If the agent skips the tool, ask it to use Daecore explicitly;
that verifies tool access, without proving automatic memory use.

<details>
<summary>Check memory from the command line</summary>

```bash
daecore remember "Cedar project documents use UK English."
daecore search "Cedar project language style"
```

Read the save result before relying on it. Command-line success checks the
service; repeat the agent check to verify the host's connection too.

</details>

## 4. Add documents when needed

Replace the example path with a project directory. Preview its file-intake plan,
then add it:

```bash
daecore add "C:/projects/cedar" --dry-run
daecore add "C:/projects/cedar"
```

This indexes admitted documents and leaves original files in place. Markdown
and plain-text formats are discovered automatically. Structured files such as
CSV and JSON need [declared sources](configuring.md#workspace-sources-and-discovery).
PDF, HTML and Office files are not yet native inputs.

Automatic sync follows admitted files and consented native memory. Inspect
admission decisions with `daecore sources` and service activity with
`daecore status`. [Everyday use](usage.md) covers search scope, saving,
inspection, synchronization and removal.

## Ongoing care

| Task | Next step |
|---|---|
| Update a published installation | `daecore update`, then reconnect the agent if prompted. [Update behavior](usage.md#updating-and-customized-host-files) includes replacement of Daecore-managed host content. |
| Diagnose a problem | `daecore doctor`; follow its reported action. Doctor reports findings without repairing state. |
| Remove Daecore | Preview with `daecore uninstall --dry-run`, then review the [removal and retained-memory rules](usage.md#uninstalling). |

## Agent-assisted and unattended setup

An agent that can run local commands can help with installation. Paste:

```text
Check whether the Daecore release is available before installing it.
Follow Daecore's quickstart using pipx and an explicitly supported Python
version. Ask which agent hosts to connect and which detected native-memory
sources may be imported, then show the scope before applying setup.
Use Daecore's help and setup --guide for current options. Add a workspace
only when requested. Verify setup and the host's Daecore health tool.
Report missing or partial checks instead of claiming they passed.
```

Host approval and sandbox rules still apply. For a script or tool-running agent,
explicit host selection can be approved with:

```bash
daecore setup --host detected --yes
```

This approves setup for detected hosts. It grants no new native-memory consent.
Review the [unattended setup rules](reference/approvals.md#setup-and-unattended-runs)
before adding flags or a plan file.
