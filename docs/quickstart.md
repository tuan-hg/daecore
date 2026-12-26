# Quickstart

Install Daecore and connect an agent. Ask it to remember a decision, then
see whether a fresh session or a different agent uses it on its own.
You can try this before adding any project documents.

## Requirements

| You need | Details |
|---|---|
| Windows 11 x64, macOS 15 or later on Apple silicon, or Linux x64 | The tested systems. Setup on Linux needs a desktop keyring; [platform limits](limitations.md#tested-systems-and-operating-conditions) has the details. |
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
that the service is ready. Its first page shows what it found on this device,
how Daecore will run there and what is still to download:

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/setup-device-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/setup-device-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/setup-device-dark.svg">
  <img src="../assets/terminal/setup-device-light.svg" alt="The first page of setup lists the system, processor, memory and GPU that it found. Beneath, it says how Daecore will run: searches on the NVIDIA GPU or the CPU, whichever proves faster, its folder, and a download of about 1.6 GiB." width="640">
</picture>

*Example device. Without an NVIDIA GPU, the download is smaller.*

The next pages ask two separate questions:

- **Which agents can use Daecore.** Setup connects each one you select.
- **Which agent memory to sync.** Claude Code and Codex memory it finds is
  preselected, so review the paths and untick any you want to leave out. The
  original files stay in place.

The first question lists every supported agent. Those whose settings it found
come first and are already selected:

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/setup-agents-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/setup-agents-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/setup-agents-dark.svg">
  <img src="../assets/terminal/setup-agents-light.svg" alt="The second page of setup lists the supported agents. Claude Code and Codex CLI come first and are selected, each with the note Settings found. The others follow, not selected, each with the note No settings found." width="640">
</picture>

*Example of a device with Claude Code and Codex.*

The first run includes the downloads and model checks; later starts reuse the
prepared files.

**You should see** **Ready on this device**. A row above it names what search
uses, such as `Search uses the NVIDIA GPU`:

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/setup-ready-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/setup-ready-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/setup-ready-dark.svg">
  <img src="../assets/terminal/setup-ready-light.svg" alt="daecore setup has finished. Its rows say that the models are ready, the agents are connected, search uses the NVIDIA GPU and everything is checked. Then come the logo with the version, Ready on this device, and two next steps: open a new agent session and add a first workspace." width="640">
</picture>

*Example of a first setup. Times are left out.*

If it says **Set up in part** or **Setup did not finish**, follow the step it
names, usually on a line that starts with `fix:`. Finished steps are kept, and
the next setup continues from them; cancelling keeps them too.

| Setup changes | Scope |
|---|---|
| Daecore's data and runtime | Local files in Daecore's folder, normally `~/.daecore` |
| Agent configuration | Daecore's MCP entries and supported user-level instructions or hooks; other configuration is kept |
| Existing agent memory | The Claude Code and Codex memory you approve is copied and kept in sync |
| Workspace documents | None added; existing workspaces are kept and repaired when needed |

Saved memories and connected agent memory are shared across your installation; workspaces scope documents, not memory.

To connect one agent explicitly, use its
[setup command](integrations/README.md#hosts).

## 3. Check the connection and first memory

The first two steps ask for specific actions so you can verify the connection.
In everyday work, your agent can [decide when to use memory](usage.md#recall-remember-and-correct)
without waiting for you to ask.

1. Start a **new session** in a selected agent, and ask it to call Daecore's
   `health` tool. It should report `healthy`, or name the checks that are
   unavailable. Configuration on disk does not prove the agent loaded it; the
   [agent guides](integrations/README.md) cover loading.
2. Ask the agent to remember a decision for a fictional project called Cedar.

   ```text
   Remember in Daecore that Cedar keeps
   the last successful build because a
   failed update took the help pages
   offline during a workshop.
   ```

   Check that the agent called `remember` and the result confirms the
   decision is in Daecore.
3. Start a fresh session or switch to another connected agent. Give it a
   task without mentioning Daecore or pasting the earlier conversation.

   ```text
   Review Cedar's disk cleanup plan.
   What could go wrong if we delete
   the last successful build before
   the next one finishes?
   ```

> [!IMPORTANT]
> Look for a Daecore search result containing the saved decision and check
> that the answer mentions the workshop outage. The agent could recommend
> keeping a backup even without reading the memory.

If the agent skips the search, ask it to call `recall` for the Cedar decision.
If that works, the connection is available even though the agent skipped it
on the first attempt. If the tool is missing, check the
[setup files for your agent](integrations/README.md#hosts).

<details open>
<summary>Check memory from the command line</summary>

```bash
daecore remember "Cedar keeps the last successful site build because a failed update once took the help pages offline during a workshop."
daecore search "Why does Cedar keep the last successful site build?"
```

Check the result of `daecore remember` before relying on it. This tests the
service. Repeat the agent check to verify the agent's connection too.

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
  <img src="../assets/terminal/ingestion-light.gif" alt="Illustrated add flow: review the workspace's 781 files, answer yes, find, compare and index the files, and finish with 8,701 passages in workspace 'cedar'." width="640">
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
| Update | `daecore update`; open agent sessions usually keep working. See [open sessions](integrations/README.md#sessions-open-during-an-update) and [updates](usage.md#updating-and-edited-host-files) |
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
updates their startup commands. If installing the new package fails, Daecore's
folder remains; reinstall through the previous installer and refresh its
connections. In PowerShell, `Get-Command daecore -All` shows competing commands;
do not overwrite a launcher you don't recognize just to silence a conflict.

Use `daecore update` for ordinary updates: replacing the package's launcher alone
does not update the runtime your agents use.

## Agent-assisted and unattended setup

An agent that can run local commands can help with installation. Paste:

```text
Install and set up Daecore (https://github.com/tuan-hg/daecore) on this
machine. Daecore is a local memory that my AI agents share. Follow its
quickstart, and these steps where they say more:
https://raw.githubusercontent.com/tuan-hg/daecore/main/docs/quickstart.md

1. Skip this step if `daecore --version` works. Otherwise install the
   `daecore` command as the quickstart describes, with uv unless I already
   use pipx. If your shell then cannot find `daecore`, its PATH is stale:
   run the command by its full path, and do not install it again.
2. Ask me which supported agents to connect (`daecore setup --help` lists them),
   tell me what setup will change, and wait for my approval.
3. Run setup with one `--host` per agent, such as
   `daecore setup --host claude --host codex --yes`. Leave memory sync
   and workspaces for me to decide later.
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

- [How Daecore works](how-daecore-works.md): the basic ideas on one page.
- [Everyday use](usage.md): saving, searching, documents, agent memory and updates.
- [Agent guides](integrations/README.md): what setup changes in each agent app.
- [Troubleshooting](troubleshooting.md): when a command reports a problem.
