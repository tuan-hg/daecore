# Installing, updating and removing

The [quickstart](quickstart.md) installs Daecore with one command. This guide
covers the other ways to install it, setup from a script, updates, switching
installers and removal.

**On this page:** [Other ways to install](#other-ways-to-install) · [Unattended setup](#unattended-setup) · [Updating](#updating) · [Switching installers](#switching-installers) · [Uninstalling](#uninstalling)

## Other ways to install

Use uv unless pipx is already part of your setup; uv works even on a machine
without Python. On Windows, install uv in PowerShell with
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

Then [install the release and run setup](quickstart.md#2-install-the-release-and-run-setup).

<a name="agent-assisted-and-unattended-setup"></a>

## Unattended setup

Setup asks which agents to connect and shows what it will change, so run it yourself
when you can. A script cannot answer those questions. This command approves setup for
every agent app that Daecore detects:

```bash
daecore setup --host detected --yes
```

It grants no permission to sync agent memory. Review the
[unattended setup rules](reference/approvals.md#setup-and-unattended-runs)
before adding flags or a plan file.

## Updating

```bash
daecore update
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/updating-dark.svg">
  <img src="../assets/diagrams/updating-light.svg" alt="Daecore prepares and verifies the new runtime. It tests a real search when the installation can serve one and records the reason for a skip. A successful check allows the switch. A failed check keeps the previous version." width="886">
</picture>

When a newer release is available, update prepares and verifies its runtime.
If the installation can serve a search, the new runtime must answer one real
search before your agents switch. If Daecore is turned off, nothing is indexed,
a security alert blocks reads or a forget request is due, the update can finish
without that search. The result names the reason. Follow the reported recovery
action if the update fails or is interrupted.

A finished update lists its steps and the old and new version:

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/update-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/update-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/update-dark.svg">
  <img src="../assets/terminal/update-light.svg" alt="daecore update has finished. Its rows run from Installed to Daecore restarted. Then come the logo with the change from v0.3.13 to v0.3.14, Updated, and a link to the release notes." width="640">
</picture>

*Example of an update to a newer release. Times are left out.*

> [!IMPORTANT]
> Upgrading the uv or pipx package alone does not update the runtime your agents
> use. Run `daecore update`.

Update also refreshes Daecore's sections in your agent apps' files, including
ones you edited, without asking per file. Keep personal instructions outside
Daecore's marked sections, and persistent Daecore settings in
[the settings file](configuring.md). Other MCP entries and your own content are
preserved.

To review those changes yourself, check for drift, then refresh:

```bash
daecore setup --check
```

```bash
daecore setup --refresh-templates
```

`--check` reports drift without changing anything. An interactive refresh shows
each diff and lets you accept, decline, accept the rest or quit. With `--yes` it
replaces every item in the plan, including unmarked content that collides with
Daecore's entries. Edits inside Daecore's markers need no approval, because
every setup run and update restores them; they are not saved as separate files.
See [edited agent app files](reference/approvals.md#edited-agent-app-files) and
[managed files](integrations/README.md#managed-files).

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

## Uninstalling

Preview the removal:

```bash
daecore uninstall --dry-run
```

Then approve it:

```bash
daecore uninstall
```

Uninstall stops Daecore and removes its connections from your agent apps. It
removes the managed runtime, indexes, model caches, settings and backups in
Daecore's folder, and keeps an encrypted memory bundle with its key material for
a later `daecore setup`, along with the keychain entries that read it. Your agent
apps and their memory files stay. After that setup, connecting an agent's memory
folder again brings back the memory Daecore kept for it, with its notes and
citations.

Once everything else is removed, uninstall removes the `daecore` command too,
through the installer that installed it: uv or pipx, found on your `PATH`. On
Windows this happens just after the command exits; elsewhere it happens before
the command ends. The last row of the receipt says which. If that row says the
command remains, or `daecore` still runs afterwards, run the command it names:
`uv tool uninstall daecore` or `pipx uninstall daecore`, matching your
installer. If the receipt says runtime files remain, follow the step it names
first; the command stays so you can run that step.
To change installers while keeping memory and settings, follow
[switching installers](#switching-installers) instead.

Uninstall affects the whole installation. To disconnect one agent, follow the
manual removal on [that agent's page](integrations/README.md#agent-apps).

> [!WARNING]
> `daecore uninstall --purge` also removes the retained bundle, its key material
> and its lock files, and cannot be undone.

A small record of the purge stays in
Daecore's per-user control folder (`%LOCALAPPDATA%\DaecoreControl` on Windows,
`~/.local/state/daecore-control` elsewhere), so an agent session still running
an older Daecore connection cannot start it again. That folder also keeps the
files Daecore processes use to take turns running models, and any lock file
another process still holds, which the purge names.

Close your agent apps before a purge. On Windows, an open chat can hold the
program that connects it to Daecore, and the purge then names the files that
remain so you can delete them once the chat is closed.

Review [purge approvals](reference/approvals.md#uninstall-and-purge) first. To
remove selected memories while keeping Daecore, use [erasure](erasure.md).

### If uninstalling stops partway

After a crash or Ctrl-C, other commands refuse until the uninstall is finished.
Run `daecore uninstall --dry-run` to see what is left, then `daecore uninstall`.
It shows its plan and asks before it removes anything more. If nothing had been
removed yet, Daecore keeps working and you can leave it installed.

Plain `daecore uninstall` keeps your memory, also after an interrupted purge, as
long as the purge had not begun to delete it. If it had, the command says so, and
only `daecore uninstall --purge` can finish. To use Daecore again, finish the
uninstall and then run `daecore setup`.

## Related pages

- [Connecting agents](integrations/README.md): what setup changes in each agent app.
- [Installation problems](troubleshooting.md#installation-and-setup): a command is not
  found, or setup or an update stops.
- [Approvals and unattended commands](reference/approvals.md): what each command asks,
  and how a script answers.
- [Backing up and restoring memory](backup.md): the backup made before each update.
