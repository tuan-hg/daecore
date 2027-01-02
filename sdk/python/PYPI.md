# daecore-sdk

Use [Daecore](https://github.com/tuan-hg/daecore) from your own Python programs.
Daecore is a local memory that your AI agents share. With this package, a script can
search what Claude Code saved last month, and your agents can find what the script saves.

> [!WARNING]
> Your program gets full access to Daecore. It can read every saved memory and every
> indexed document from all your projects, and it can add and change memories. Don't
> use it in an app that stores data about its own users, because Daecore doesn't keep
> that data separate from yours.

## Install

You need:

- Python 3.11 or later
- Daecore 0.3.19 or later, [set up](https://github.com/tuan-hg/daecore#readme) on the
  same computer

```bash
pip install daecore-sdk
```

The package has no dependencies, so it won't conflict with the libraries you already use.

## Search

```python
from daecore_sdk import Daecore

with Daecore(app="release-notes") as memory:
    reply = memory.recall("Why did we choose SQLite?")
    for item in reply["items"]:
        print(item["id"], item["content"])
```

This connects to Daecore, asks one question and prints the memories and document
passages that match best. `app` is the name of your program. Daecore stores it with
every memory the program saves, so you can see later where a memory came from.

If Daecore isn't running, connecting starts it. That can take half a minute.

A search covers all your saved memories, but only the documents of one project. By
default that's the project in the current folder. To choose another one, pass its folder
as `workspace`:

```python
memory = Daecore(app="release-notes", workspace="C:/projects/website")
```

## Save a memory

```python
saved = memory.remember(
    "The nightly report runs at 06:00 because backups end at 05:30.",
    model=None,
)
print(saved["id"])
```

`model` is the AI model that wrote the text. Use `None` if no AI model wrote it or you
don't know which one did.

## Read a long list

Tools such as `browse` return a long list in pages. `pages` gets all of them, one after
the other:

```python
for page in memory.pages(memory.browse, query={"where": {"contains": "backup"}}):
    for item in page.get("items", []):
        print(item["id"])
```

## Handle errors

If a call fails, it raises a `DaecoreError`. Print the error to see what went wrong and
what to do about it.

```python
from daecore_sdk import DaecoreError

text = "The nightly report runs at 06:00 because backups end at 05:30."
try:
    memory.remember(text, model=None)
except DaecoreError as error:
    if error.unconfirmed and error.retryable:
        memory.remember(text, model=None)
    else:
        print(error)
```

These attributes help your program decide what to do:

| Attribute | Meaning |
|---|---|
| `code` | A short name for the problem, such as `turned_off` |
| `retryable` | The same call can succeed later |
| `unconfirmed` | The call failed, but the memory may have been saved anyway |

`unconfirmed` is true when, for example, the connection breaks before Daecore's answer
arrives. If `retryable` is also true, you can safely make the same call again within an
hour. Daecore recognizes it and doesn't save the memory twice. This only works if the
text is exactly the same, so don't put the current time in it.

You don't need to retry while Daecore starts, updates or loads its models. The package
waits and tries again by itself. A call fails after 120 seconds, unless you set another
`timeout`.

## Use the other tools

`memory` has one method for each Daecore tool:

- **To read:** `recall`, `browse`, `recent_context`, `inspect`, `explore_link`,
  `fetch_stats` and `health`
- **To make changes:** `remember`, `correct_memory`, `annotate_memory`,
  `update_citations` and `revert_correction`

The [tool reference](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md)
explains each tool and its arguments. Every method returns a dictionary, and
[Tool replies](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-results.md)
lists the keys. Some keys are only there when they apply, so use `reply.get("cursor")`
if you aren't sure. Your editor can complete the keys, and a type checker finds
misspelled ones.

## Good to know

- **Close the connection when you're done.** Daecore keeps running while a connection
  is open. A `with` block closes it for you. Otherwise, call `memory.close()`.
- **Keep Daecore running if you run programs often.** Daecore stops 30 seconds after the
  last connection closes, and the next program has to wait while it starts again. To avoid
  that wait, set
  [`keep_running`](https://github.com/tuan-hg/daecore/blob/main/docs/configuring.md) to
  `true` and run `daecore restart`. Daecore then uses RAM, and graphics memory if it runs
  on a graphics card, even when nothing is connected.
- **You can use one connection in several threads.** It runs two calls at a time, and
  the others wait. This leaves room for the searches of your agents.
- **Daecore updates separately from this package.** If your Daecore is too old, you get
  an error that tells you to update it.
- **Some agent frameworks start MCP servers themselves.** For these, call
  `daecore_sdk.connection()`. It returns the `command`, `args` and `env` that the
  framework needs.

See the [changelog](https://github.com/tuan-hg/daecore/blob/main/sdk/python/CHANGELOG.md)
for what changed in each version.
