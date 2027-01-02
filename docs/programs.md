# Using Daecore in your own programs

This guide shows how a script, or an agent you build yourself, uses the same
memory as your agent apps. The program finds Daecore through one small file that
setup writes and keeps current.

> [!WARNING]
> A program you connect can read every document Daecore has indexed, and read, save
> and correct every saved memory, from all your projects. What it saves appears in
> your agents' searches. Daecore keeps no separate memory for each program, so it
> does not suit an app that stores data about its own users.

**On this page:** [Connection file](#the-connection-file) · [First program](#a-first-program) · [Saving](#save-a-memory) · [Failed calls](#when-a-call-fails) · [Agent frameworks](#agent-frameworks) · [Failed connections](#when-a-connection-fails) · [Limits](#limits)

## The connection file

Setup and every update write this file, even when no agent app is connected:

| System | File |
|---|---|
| Windows | `%LOCALAPPDATA%\Daecore\mcp.json` |
| macOS | `~/Library/Application Support/Daecore/mcp.json` |
| Linux | `~/.local/share/daecore/mcp.json`, or `daecore/mcp.json` in the folder that `XDG_DATA_HOME` names |

It names one server, `daecore`, in the layout that MCP configuration files share.
A program needs three of its values: `command`, `args` and `env`. The file holds
no password or key.

- **Read it each time your program starts.** Setup rewrites it when something
  changes, such as the port.
- **Start exactly that command, without a shell.** Pass `args` as a list.
- **Pass on little of your program's environment.** The command needs the file's
  `env` and basic variables such as `PATH`, which MCP libraries add themselves. On
  Linux, also add the variables that begin with `XDG_`, because they name folders.
- **Keep out API keys, and settings such as `CUDA_VISIBLE_DEVICES`.** A service that
  your program starts keeps the variables it was given, and serves every agent
  with them.
- **Leave the file to Daecore.** Setup overwrites changes inside its own entry. If
  you put an entry of your own in its place, setup keeps yours and no longer
  updates it.

## A first program

This program asks Daecore one question with version 2 of the official MCP
library. It needs Python 3.11 or later.

1. Install the library:

   ```bash
   pip install "mcp>=2.4,<3"
   ```

2. Save this as `ask_daecore.py`:

   ```python
   import asyncio
   import json
   import os
   import sys
   from pathlib import Path

   from mcp import Client, Implementation, StdioServerParameters


   def connection_file() -> Path:
       if sys.platform == "win32":
           local = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
           return Path(local) / "Daecore" / "mcp.json"
       if sys.platform == "darwin":
           return Path.home() / "Library" / "Application Support" / "Daecore" / "mcp.json"
       data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
       return Path(data) / "daecore" / "mcp.json"


   def daecore() -> Client:
       entry = json.loads(connection_file().read_text(encoding="utf-8"))["mcpServers"]["daecore"]
       # The library itself passes on basic variables, such as PATH.
       folders = {name: value for name, value in os.environ.items() if name.startswith("XDG_")}
       server = StdioServerParameters(
           command=entry["command"], args=entry["args"], env=folders | entry["env"]
       )
       return Client(server, client_info=Implementation(name="ask-daecore", version="1.0"))


   async def main(question: str) -> None:
       async with daecore() as client:
           result = await client.call_tool("recall", {"query": question})
       reply = json.loads(result.content[0].text)
       if "error" in reply:
           sys.exit(reply["error"]["message"])
       for item in reply["items"]:
           print(item["id"], item["content"], sep="\n", end="\n\n")


   sys.stdout.reconfigure(encoding="utf-8")  # also when the output goes to a file
   asyncio.run(main(sys.argv[1]))
   ```

3. Ask something your agents have worked on:

   ```bash
   python ask_daecore.py "Why did we choose SQLite?"
   ```

   It prints the ID and text of each memory and document passage that Daecore
   finds, and nothing when there is no match. The first answer can take half a
   minute, because Daecore starts first when it is not running.

Two things about your program matter to Daecore:

- **Its name.** Daecore records the name in `client_info`. `daecore status -v`
  counts calls by it, and a memory keeps it as its author.
- **Its folder.** The folder the program runs in decides which workspace's
  documents it searches. Saved memory is the same everywhere.

The [tool reference](reference/mcp-tools.md) lists every tool with its arguments,
and [tool replies](reference/mcp-results.md) explains how to read an answer. MCP
libraries for other languages connect with the same three values.

## Save a memory

Inside the `async with` block, a program saves one fact at a time:

```python
result = await client.call_tool("remember", {
    "content": "The nightly report runs at 06:00 since 2026-12-31, because backups end at 05:30.",
    "model": None,
})
reply = json.loads(result.content[0].text)
print(reply["error"]["message"] if "error" in reply else f"Saved as {reply['id']}")
```

`model` names the AI model that wrote the text. `None` says that no model did, or
that nobody knows which. Read every reply: Daecore refuses some saves, for example
a text that is too long.

If the answer to a save gets lost, make exactly the same call again within an
hour, under the same name and from the same folder. Daecore then returns the
first save instead of making a second one. Text that differs, such as text with
the current time in it, counts as a new memory.

## When a call fails

A tool that refuses a call answers with an `error` object, as the example above
shows. If Daecore could not pass the call to a tool, for example because an update
is running, the library raises an `MCPError` instead, and its `data` has the same
fields. Two of them let a program decide by itself:

- **`retry_after_ms`** means that the call changed nothing. Wait that many
  milliseconds, then make the same call again.
- **`unconfirmed`** means that the change may already be saved. If `retryable` is
  `true` as well, make exactly the same call again, as you would after a lost
  answer. Otherwise follow `action`.

For any other error, show the message to a person, because it says what has to be
done first. [Outcome and errors](reference/mcp-results.md#outcome-and-errors)
explains every field.

## Agent frameworks

A framework that can start a local MCP server needs the same three values. Its
agent then gets Daecore's tools, and each tool's description says when to use it.

- **Instructions.** To guide the agent further, add the
  [shared instructions](integrations/README.md#shared-instructions) to its system
  prompt. `daecore setup --guide` prints them.
- **Name.** Some frameworks send no name of their own, so what they save appears
  under `mcp`. Add `DAECORE_CLIENT_NAME` to `env` to name your agent.

> [!IMPORTANT]
> Allow at least 60 seconds for the first connection. Some frameworks give up
> before Daecore has started. The OpenAI Agents SDK waits 5 seconds unless you set
> `client_session_timeout_seconds`.

If your framework gives up before Daecore is ready, just connect again. Daecore keeps
starting in the background, and the new connection works as soon as it's ready.

## When a connection fails

An agent app can connect while Daecore is not running and gets the tools later. A
program instead waits, for up to about a minute, while Daecore starts or an update
replaces it. If Daecore stays away, the connection fails with the reason, so a
program never works without its memory unnoticed.

The line `DAECORE_PROGRAM` in the file asks for this. In Python the reason is the
`MCPError` line of a long traceback.

| What you see | What to do |
|---|---|
| The connection file is missing | Run `daecore setup`. If the file is still missing, your version is too old: run `daecore update` |
| `Daecore is turned off` | Run `daecore enable` |
| `Daecore is updating` | Connect again when the update has finished |
| `Daecore did not start` | Connect again. On a slow computer, Daecore can take up to three minutes to start and continues in the background. If it still fails, run `daecore doctor` |
| `models are warming` | Daecore has just started. Ask again in a few seconds |

## Limits

- **Time.** A call has 30 seconds, including any wait for other calls.
- **Shared service.** Daecore runs eight calls at a time for all agent apps and
  programs together, and the rest wait. A busy program slows your agents' searches.
- **Rate.** One connection can call `recall`, and each tool that changes memory,
  180 times a minute.
- **This device only.** A program cannot reach Daecore on another computer.
- **Running time.** Daecore keeps running while a connection is open. Close yours
  when your program has nothing more to ask.

## Related pages

- [Connecting agents](integrations/README.md): agent apps that setup connects for
  you, and other apps you connect by hand.
- [Privacy and security](privacy-and-security.md): what agents and programs can
  read, and what stays on your device.
- [Files and folders](reference/files.md#outside-daecores-folder): what Daecore
  keeps beside the connection file.
- [Architecture](architecture/README.md): how a call reaches the service.
