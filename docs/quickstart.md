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
| Windows 11 x64 | This is the tested platform. macOS and Linux [may work but have not been fully tested](limitations.md#supported-operating-conditions). |
| Python `>=3.12` | The `daecore` command runs on any of these. Setup then fetches the exact Python Daecore runs on, `>=3.14,<3.15`, into a private folder that changes nothing else on your machine. |
| uv or pipx | Choose one persistent tool installer. The pipx route uses version 1.12 or later for automatic Python downloads. |
| Local storage | Keep Daecore's home outside cloud-sync folders and network drives. Allow space for runtime packages, models, indexes and checkpoints. |
| Download access | Package and model downloads are needed during preparation and some updates. Local inference requires no LLM API key. |
| An installed MCP-compatible agent | Needed for agent access. The command line also works independently. |

A GPU is optional. Setup selects and verifies a profile for the available
hardware. Without a GPU, search ranks on the CPU, which is much slower; see
[operating limits](limitations.md). Model and runtime storage varies by
profile. Allow additional space while downloads and updates are
prepared. See [operating limits](limitations.md) before choosing storage.

## 1. Choose an installer

Choose one route. uv can prepare the required Python even on a machine without
Python installed. pipx is also supported if it is already part of your setup.

### uv

Install uv in PowerShell with [WinGet](https://learn.microsoft.com/windows/package-manager/winget/):

```powershell
winget install --exact --id astral-sh.uv
```

Reopen the terminal and check `uv --version`. The
[official installation guide](https://docs.astral.sh/uv/getting-started/installation/)
lists alternatives when WinGet is unavailable.

### pipx

Check `pipx --version`; the download option below requires pipx 1.12 or later.
To install pipx from an existing Python, run:

```powershell
py -m pip install --user --upgrade pipx
py -m pipx ensurepath
```

If Python itself is missing and pipx is preferred, install a 64-bit Python
3.12 or newer first, such as 3.14, then run the commands above:

```powershell
winget install --exact --id Python.Python.3.14 --architecture x64
```

The [Python Windows installer](https://www.python.org/downloads/windows/) is
another option. Reopen the terminal after installation. The
[pipx guide](https://pipx.pypa.io/latest/how-to/install-pipx.html) covers other
installation methods and PATH problems.

## 2. Install the release and run setup

Once the release is available, use the chosen installer.

**uv:**

```bash
uv tool install daecore
daecore setup
```

**pipx:**

```bash
pipx install daecore
daecore setup
```

The `daecore` command runs on the Python the installer picks, 3.12 or newer,
and setup fetches the Python Daecore runs on. If your default Python is older
than 3.12, add `--python 3.14` to either command, and `--fetch-python=missing`
for pipx. If Python downloads are disabled by local policy, install Python 3.12
or newer first and supply its path with `--python`.

If `daecore` is not found, run `uv tool update-shell` or `pipx ensurepath` for
the chosen installer, then reopen the terminal. Use `Get-Command daecore -All`
in PowerShell to inspect competing commands. Do not overwrite an unknown
launcher just to silence a conflict.

Setup works from any directory. It prepares a managed runtime from the installed
release, downloads and verifies the models, connects selected hosts, and checks
service readiness. It does not register the current directory as a workspace.
The first preparation includes downloads and model checks; later starts reuse
the prepared files.

The setup picker lets you choose which agents can use Daecore and which agent memory sources to sync.
Detected memory sources are preselected. Deselect any you want to leave out.
Connecting an agent and syncing its memory are separate choices. Original memory files
stay in place.

| Setup changes | Scope |
|---|---|
| Daecore data and runtime | Local files under the Daecore home, normally `~/.daecore`; setup reports location or storage problems. |
| Agent configuration | Daecore-owned MCP entries and supported user-level instructions or hooks. Unrelated configuration is preserved. |
| Existing agent notes | Consented Claude Code and Codex memory is mirrored and synchronized. |
| Workspace documents | Added separately through `daecore add`; setup preserves existing registrations and includes needed repairs in its plan. |

Saved memories and connected agent memory are shared across your installation; workspaces scope documents, not memory.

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
<summary>Check memory from the command line (Click to expand)</summary>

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

This indexes admitted documents and leaves original files in place. Markdown,
text markup (reStructuredText, AsciiDoc and Org), PDF, DOCX and PPTX are
discovered automatically.
The [format guide](reference/document-formats.md) explains extraction limits and
omissions. Plain `.txt` files, logs, local HTML and structured files such as
CSV and JSON need
[declared sources](configuring.md#workspace-sources-and-discovery).

Automatic sync follows admitted files and connected agent memory. Inspect
admission decisions with `daecore sources` and service activity with
`daecore status`. [Everyday use](usage.md) covers search scope, saving,
inspection, synchronization and removal.

## Ongoing care

| Task | Next step |
|---|---|
| Update a published installation | `daecore update`, then reconnect the agent if prompted. [Update behavior](usage.md#updating-and-edited-host-files) includes replacement of Daecore-managed host content. |
| Diagnose a problem | `daecore doctor`; follow its reported action. Doctor reports findings without repairing state. |
| Remove Daecore | Preview with `daecore uninstall --dry-run`, then review the [removal and retained-memory rules](usage.md#uninstalling). |

## Switching installers

Keep the Daecore home and remove only the old package. uv and pipx may share
the same command directory, so uninstall the old package **before** installing
through the other manager. `daecore uninstall` is a different operation: it
removes host wiring and the managed runtime, and is not part of this handover.

**pipx to uv:**

```bash
pipx uninstall daecore
uv tool install daecore
daecore setup --refresh-templates
daecore setup --check
```

**uv to pipx:**

```bash
uv tool uninstall daecore
pipx install daecore
daecore setup --refresh-templates
daecore setup --check
```

Reopen the terminal if its PATH needs updating, then start fresh agent sessions
and verify `health` and a saved memory. Refresh preserves the selected hosts
and updates their launcher paths. If package installation fails, the memory
home remains; reinstall through the previous manager and refresh its connections.

Use `daecore update` for ordinary updates. Replacing a package-manager launcher
alone does not establish that the active managed runtime has been updated.

## Agent-assisted and unattended setup

An agent that can run local commands can help with installation. Paste:

```text
Check whether the Daecore release is available before installing it.
Follow Daecore's quickstart using uv or pipx and an explicitly supported Python
version. Ask which agent hosts to connect and which detected agent memory
sources to sync, then show the scope before applying setup.
Use Daecore's help and setup --guide for current options. Add a workspace
only when requested. Verify setup and the host's Daecore health tool.
Report missing or partial checks instead of claiming they passed.
```

Host approval and sandbox rules still apply. For a script or tool-running agent,
explicit host selection can be approved with:

```bash
daecore setup --host detected --yes
```

This approves setup for detected hosts. It grants no new permission to sync agent memory.
Review the [unattended setup rules](reference/approvals.md#setup-and-unattended-runs)
before adding flags or a plan file.
