# Quickstart

Install Daecore and connect an agent. You'll save a decision in one session,
then ask a fresh session or a different agent to explain the reason behind it.
You can try this before adding any project documents.

## Requirements

| You need | Details |
|---|---|
| Windows 11 x64, macOS on Apple silicon, or Linux x64 | The tested systems. Setup on Linux needs a desktop keyring; [platform limits](limitations.md#tested-systems-and-operating-conditions) has the details. |
| Python `>=3.12` | The `daecore` command needs Python 3.12 or newer, which uv can fetch. Setup manages its own Python for the compiled core, which requires `>=3.14,<3.15`. |
| uv, or pipx 1.12 or later | One tool installer. Step 1 installs uv if you have neither. |
| Local storage | Daecore's folder must sit outside cloud-sync folders and network drives, with room for runtime packages, models, indexes and backups; see [measured download and disk sizes](../README.md#what-to-expect). |
| Internet access | For package and model downloads during setup and some updates. |
| An agent that can start a local MCP server | Needed to use the tools from an agent such as Claude Code or Codex. The command line also works on its own. See the [host guides](integrations/README.md#hosts). |

Automatic setup times search ranking on the CPU and an eligible GPU. It can
switch to CUDA on NVIDIA GPUs, Vulkan on AMD and Intel GPUs, or Metal on Apple
silicon when the GPU is clearly faster. Search also runs on the CPU.
[Retrieval limits](limitations.md#retrieval-and-models) explain what happens
when a search has too little time to rank every candidate.

Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies.

## 1. Choose an installer

The one-line installer installs uv if it is missing, installs Daecore with uv
and puts the `daecore` command on your PATH. On macOS or Linux:

```bash
curl -LsSf https://raw.githubusercontent.com/tuan-hg/daecore/main/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/tuan-hg/daecore/main/install.ps1 | iex
```

Then open a new terminal and continue with `daecore setup` in step 2.

To install it yourself, use uv unless pipx is already part of your setup; uv
works even on a machine without Python. On Windows, install it in PowerShell with
[WinGet](https://learn.microsoft.com/windows/package-manager/winget/):

```powershell
winget install --exact --id astral-sh.uv
```

On macOS or Linux, use its standalone installer, or `brew install uv` if you use
Homebrew:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Reopen the terminal and run `uv --version`; you should see a version number. The
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)
lists other ways to install it.

<details open>
<summary>Use pipx instead</summary>

Check `pipx --version`; automatic Python downloads need pipx 1.12 or later. To
install pipx from an existing Python, run:

```powershell
py -m pip install --user --upgrade pipx
py -m pipx ensurepath
```

If Python itself is missing, install a 64-bit Python 3.12 or newer first, such
as 3.14, then run the commands above:

```powershell
winget install --exact --id Python.Python.3.14 --architecture x64
```

The [Python Windows installer](https://www.python.org/downloads/windows/) is
another option. Reopen the terminal afterwards. The
[pipx guide](https://pipx.pypa.io/latest/how-to/install-pipx.html) covers other
methods and PATH problems.

</details>

## 2. Install the release and run setup

Setup works from any directory. If you used the one-line installer, Daecore is
installed already; run only `daecore setup`. With uv:

```bash
uv tool install daecore
daecore setup
```

With pipx:

```bash
pipx install daecore
daecore setup
```

> [!TIP]
> If `daecore` is not found afterwards, run `uv tool update-shell` or
> `pipx ensurepath`, then reopen the terminal. In VS Code or another editor's
> terminal, restart the editor itself; see
> [PATH troubleshooting](troubleshooting.md#daecore-is-not-found-after-installation).

If your default Python is older than 3.12, add `--python 3.14` to the install
command, and `--fetch-python=missing` for pipx. If local policy blocks Python
downloads, install Python 3.12 or newer first and pass its path with `--python`.

Setup prepares a managed runtime, downloads and verifies the models, and checks
that the service is ready. On the way it asks two separate questions:

- **Which agents can use Daecore.** Setup connects each one you select.
- **Which agent memory to sync.** Claude Code and Codex memory it finds is
  preselected, so review the paths and untick any you want to leave out. The
  original files stay in place.

The first run includes the downloads and model checks; later starts reuse the
prepared files.

**You should see** **Ready on this device**. Captured output also names the
verified profile, such as `CUDA verified`. If it says **Set up in part** or **Setup
did not finish**, follow the step it names, usually on a line that starts
with `fix:`. Finished steps are kept, and the next setup continues from them;
cancelling keeps them too.

| Setup changes | Scope |
|---|---|
| Daecore's data and runtime | Local files in Daecore's folder, normally `~/.daecore` |
| Agent configuration | Daecore's MCP entries and supported user-level instructions or hooks; other configuration is kept |
| Existing agent memory | The Claude Code and Codex memory you approve is copied and kept in sync |
| Workspace documents | None added; existing workspaces are kept and repaired when needed |

Saved memories and connected agent memory are shared across your installation; workspaces scope documents, not memory.

To connect one agent explicitly, use its
[setup command](integrations/README.md#hosts). For an agent without a built-in
helper, print the connection details without changing anything, then add the
entry through that agent's user-level configuration:

```bash
daecore setup --guide
```

## 3. Check the connection and first memory

1. Start a **new session** in a selected agent, and ask it to call Daecore's
   `health` tool. It should report `healthy`, or name the checks that are
   unavailable. Configuration on disk does not prove the agent loaded it; the
   [agent guides](integrations/README.md) cover loading.
2. Ask the agent to save a decision for a fictional project called Cedar.

   ```text
   Remember in Daecore that Cedar keeps the last successful site build
   because a failed update once took the help pages offline during a workshop.
   ```

   Check that the agent called `remember` and got a successful save.
3. Start a fresh session or switch to another connected agent. Ask the
   following question without pasting the earlier conversation.

   ```text
   Check Daecore. Why does Cedar keep the last successful site build?
   ```

> [!IMPORTANT]
> Check that the agent found the saved decision through Daecore and mentioned
> the workshop outage. A plausible answer alone does not prove the agent
> retrieved the memory.

If the agent skips the tool, ask it to use Daecore explicitly; that proves tool
access, not that the agent uses memory unprompted.

<details open>
<summary>Check memory from the command line</summary>

```bash
daecore remember "Cedar keeps the last successful site build because a failed update once took the help pages offline during a workshop."
daecore search "Why does Cedar keep the last successful site build?"
```

Read the save result before relying on it. This checks the service; repeat the
agent check to verify the agent's connection too.

</details>

## 4. Add documents when needed

From a project folder, preview what Daecore would index:

```bash
daecore add --dry-run
```

Then add it:

```bash
daecore add
```

> [!NOTE]
> Adding a workspace also connects that project's Claude Code memory at the next
> sync, unless you disconnected it or left it unticked in setup. That memory is
> then shared across the installation like any other.

Markdown, reStructuredText, AsciiDoc, Org, PDF, Word (`.docx`) and PowerPoint
(`.pptx`) files are found automatically, within the
[extraction limits](reference/document-formats.md). Plain `.txt` files, logs,
local HTML and records such as CSV and JSON need a
[declared source](configuring.md#workspace-sources-and-discovery).

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/ingestion-mobile-dark.png">
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px)" srcset="../assets/terminal/ingestion-mobile-light.png">
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="../assets/terminal/ingestion-dark.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/terminal/ingestion-light.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/ingestion-mobile-dark.gif">
  <source media="(max-width: 600px)" srcset="../assets/terminal/ingestion-mobile-light.gif">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/ingestion-dark.gif">
  <source srcset="../assets/terminal/ingestion-light.gif">
  <img src="../assets/terminal/ingestion-light.gif" alt="Illustrated add flow: review the workspace's 781 files, answer yes, find, compare and index the files, and finish with 8,701 passages in workspace 'cedar'." width="854">
</picture>

*Illustrated add flow using the counts from a measured add of one local workspace.
Playback is condensed; elapsed times are omitted.*

Automatic sync then follows the workspace's files and connected agent memory.
`daecore sources` shows which files each workspace includes, and
`daecore status` shows the service's activity.

## Ongoing care

| Task | Command |
|---|---|
| Check the service and indexing | `daecore status` |
| Diagnose a problem | `daecore doctor`, then follow the fix it reports; Doctor reports problems and does not repair them |
| See which memories need attention | `daecore memory health` |
| Update | `daecore update`; open agent sessions reconnect by themselves. See [updates](usage.md#updating-and-edited-host-files) |
| Check Daecore's sections in your agent apps' files | `daecore setup --check` |
| Remove Daecore | `daecore uninstall --dry-run` first; see [uninstalling](usage.md#uninstalling) |

## Switching installers

Keep Daecore's folder and remove only the old package. uv and pipx may share the
same command directory, so uninstall the old package **before** installing
through the other. This is not `daecore uninstall`, which removes your agent
connections and the managed runtime.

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
and check `health` and a saved memory. The refresh keeps your selected agents and
updates their launcher paths. If installing the new package fails, Daecore's
folder remains; reinstall through the previous installer and refresh its
connections. In PowerShell, `Get-Command daecore -All` shows competing commands;
do not overwrite a launcher you don't recognize just to silence a conflict.

Use `daecore update` for ordinary updates: replacing the package's launcher alone
does not update the runtime your agents use.

## Agent-assisted and unattended setup

An agent that can run local commands can help with installation. Paste:

```text
Install and set up Daecore (https://github.com/tuan-hg/daecore) on this
machine. Daecore is a local memory that all my AI agents share. Follow its
quickstart, and these steps where they say more:
https://raw.githubusercontent.com/tuan-hg/daecore/main/docs/quickstart.md

1. Skip this step if `daecore --version` works. Otherwise install the
   `daecore` command as the quickstart describes, with uv unless I already
   use pipx. If your shell then cannot find `daecore`, its PATH is stale:
   run the command by its full path, and do not install it again.
2. Ask me which agents to connect (`daecore setup --help` lists them),
   tell me what setup will change, and wait for my approval.
3. Run setup with one `--host` per agent, such as
   `daecore setup --host claude --host codex --yes`. For an agent that is
   not listed, follow `daecore setup --guide` afterwards. Leave memory
   sync and workspaces for me to decide later.
4. Setup downloads large models, so give it a long timeout. If it is cut
   off or does not finish, do what any `fix:` line says and run the same
   command again; it continues from the steps that finished.
5. Report whether setup ended with "Ready on this device", and any check
   that did not pass. Then tell me to start a new session in each connected
   agent and ask it to call Daecore's `health` tool.
```

Your agent's approval and sandbox rules still apply. For a script or an agent
running tools, this approves setup for the agents it detects:

```bash
daecore setup --host detected --yes
```

It grants no permission to sync agent memory. Review the
[unattended setup rules](reference/approvals.md#setup-and-unattended-runs)
before adding flags or a plan file.

## Next steps

- [Everyday use](usage.md): saving, searching, documents, agent memory and updates.
- [Agent guides](integrations/README.md): what setup changes in each agent app.
- [Troubleshooting](troubleshooting.md): when a command reports a problem.
