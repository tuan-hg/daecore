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
- **Pass only the environment variables that Daecore needs.** These are the file's
  `env` and basic variables such as `PATH`, which MCP libraries add themselves. On
  Linux, also pass the variables that begin with `XDG_`, because they name folders.
- **Don't pass API keys, or settings such as `CUDA_VISIBLE_DEVICES`.** If Daecore
  isn't running, your program starts it with these variables, and Daecore then uses
  them for all your agents.
- **Don't edit the file.** Setup overwrites changes to its own entry. If you replace
  that entry with your own, setup keeps yours but no longer updates it.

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

`model` is the AI model that wrote the text. Use `None` if no AI model wrote it or
you don't know which one did. Always check the reply, because Daecore can refuse a
memory, for example if the text is too long.

If the connection breaks before you get an answer, make exactly the same call again
within an hour. Use the same program name and the same folder. Daecore recognizes
the call and doesn't save the memory twice. This only works if the text is exactly
the same, so don't put the current time in it.

## When a call fails

If a tool can't do what you asked, its reply contains an `error` object, as in the
example above. If Daecore can't run the tool at all, for example during an update,
the library raises an `MCPError` instead. Its `data` has the same fields. Two of them
tell your program what to do:

- **`retry_after_ms`:** the call changed nothing. Wait this many milliseconds, then
  make the same call again.
- **`unconfirmed`:** the call failed, but the change may have been saved anyway. If
  `retryable` is also `true`, you can safely make exactly the same call again.
  Otherwise, follow the instruction in `action`.

For any other error, show the message to a person. It explains what to do.
[Outcome and errors](reference/mcp-results.md#outcome-and-errors) describes every
field.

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

If Daecore isn't running, your program waits while it starts, for up to about a
minute. The same happens during an update. If Daecore still isn't ready after that,
the connection fails with an error that says why. In Python, look for the line with
`MCPError` in the traceback.

Agent apps work differently: they connect at once and get Daecore's tools later. The
setting `DAECORE_PROGRAM` in the connection file tells Daecore to treat yours as a
program.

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
- **Open connections.** Daecore keeps running while a connection is open, so close
  yours when your program is done. It stops 30 seconds after the last connection
  closes, and the next program has to wait while it starts again. If you run
  programs often, set [`keep_running`](configuring.md) to `true` and run
  `daecore restart` to avoid that wait. Daecore then uses RAM, and graphics memory
  if it runs on a graphics card, even when nothing is connected.

## Related pages

- [Connecting agents](integrations/README.md): agent apps that setup connects for
  you, and other apps you connect by hand.
- [Privacy and security](privacy-and-security.md): what agents and programs can
  read, and what stays on your device.
- [Files and folders](reference/files.md#outside-daecores-folder): what Daecore
  keeps beside the connection file.
- [Architecture](architecture/README.md): how a call reaches the service.
