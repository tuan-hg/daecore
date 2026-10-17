# Quickstart

Daecore gives your agents shared memory and lets you search it from a terminal.
You can start with memories alone and add workspace documents later.

Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies.

## Requirements

- Windows 11 x64 for supported use; see the
  [platform limits](limitations.md#supported-operating-conditions) for Linux and macOS.
- Python `>=3.12,<3.15`. Both Daecore and its native companion, `daecore-core`,
  require this range.
- pipx for the installation below, and access to package and model downloads.
- Local, non-synced storage for Daecore's files and enough space for its models
  and indexes. A GPU is optional; setup chooses and verifies an execution profile.
- An MCP-compatible agent if you want agent access. The CLI also works on its own.

The release models are English-focused; retrieval quality in other languages
has not been qualified. See [limitations](limitations.md).

## Install and set up

```bash
pipx install daecore
daecore setup
```

Setup prepares a managed runtime from the installed release, prepares and
verifies its models, connects the hosts you select, and checks service readiness.
It works from any directory and does not register that directory as a workspace.
You do not need to run update first.

Review the host and native-memory selections before approving the changes.
Detected memory sources are preselected in the interactive picker; deselect any
source you do not want imported. Choosing an MCP host and consenting to import
its memory are separate choices. Original memory files stay in place.

Saved and imported memories are shared across your installation; workspaces scope documents, not memory.

Setup preserves existing memories, consent and workspace registrations, and
includes needed workspace repairs in its plan. Read its completion result and
any next action; a partial result is not full readiness. If you cancel, completed
work remains available to a later setup attempt.

Start a new session in your selected agent and confirm that it can call Daecore's
`health` tool. Configuration written to a file does not prove the agent loaded
it. The [host guides](integrations/README.md) cover loading and connection details.
For another MCP host, `daecore setup --guide` prints the connection guidance.

If the command is not found, follow [PATH troubleshooting](troubleshooting.md#daecore-is-not-found-after-installation).
For a script or a tool-running agent, use the explicit host-selection route:

```bash
daecore setup --host detected --yes
```

This approves setup for the detected host choices. It does not grant new
native-memory consent. Review the [unattended setup rules](reference/approvals.md#setup-and-unattended-runs)
before adding flags or a plan file.

## Let an agent help with setup

You can paste this into an agent that can run local commands:

```text
Install and set up Daecore for this account using pipx. Check the Python
requirement and pipx availability first. Ask which agent hosts to connect
and which detected native-memory sources may be imported, then show the
scope before applying setup. Use Daecore's help and setup --guide for the
current options. Do not add a workspace unless requested. Verify the
setup result and, where the host supports it, its Daecore health tool.
Report missing or partial checks instead of claiming they passed.
```

Host-specific approval or sandbox rules still apply to commands the agent runs.

## Add workspace files if you want them

```bash
daecore add /path/to/cedar --dry-run
daecore add /path/to/cedar
```

Replace the path with your project directory, or run `daecore add` inside it.
Review the file-intake plan before approval. This indexes documents and leaves
original files in place. Source and ignore rules live in
[the installation settings file](configuring.md).

## Try a first query

Use an existing topic from your imported memory or documents. For a new
installation without either, save a small note first:

```bash
daecore remember "The Cedar site builds previews in a temporary directory."
daecore search "where do Cedar preview builds write files?"
```

Read the save result before relying on it. Replace the sample with a fact and
question of your own. Your connected agent can also search through Daecore's
MCP tools. [Ongoing use](usage.md) covers search scope, exact inspection, saving,
synchronization and removal.

Run `daecore update` when you want a newer release. Use `daecore doctor` for
problems and follow its reported next action. Setup and repair details live in
[approvals](reference/approvals.md) and [troubleshooting](troubleshooting.md).
