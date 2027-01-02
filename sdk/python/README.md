# Daecore SDK for Python

This folder contains the `daecore-sdk` package, which lets Python programs use Daecore.
This page explains how the code works and how to change it. To use the package, read
[PYPI.md](PYPI.md), which is also its page on PyPI.

The package is not published yet.

## How a call works

`memory.recall("Why did we choose SQLite?")` goes through these steps:

1. The method `recall` in `tools.py` passes the arguments to `_call` in `_client.py`.
2. `_session.py` starts the [relay](../../relay/README.md) if it isn't running yet. Agent
   apps such as Claude Code use the same program to connect to Daecore.
3. `_relay.py` sends the request to the relay as one line of JSON. The relay passes it to
   the Daecore service, which does the search.
4. `_replies.py` converts the response to a dictionary, or to a `DaecoreError` if the call
   failed.

The SDK contains no search, no models and no encryption. All of that stays in the service.

## Files

These files are in `src/daecore_sdk/`:

| File | Contents |
|---|---|
| `tools.py` | One method for each Daecore tool, and the types of all arguments and replies. Generated |
| `_client.py` | The `Daecore` class: calls, retries and pages |
| `_session.py` | The connection: starting the relay, parallel calls, timeouts and closing |
| `_relay.py` | The relay process and its pipes |
| `_entry.py` | The connection file that `daecore setup` writes |
| `_replies.py`, `_errors.py` | Replies and the `DaecoreError` exception |
| `_version.py` | The version of the SDK and the Daecore versions it supports |

Only `tools.py` names individual tools. If another file seems to need a tool's name, add
the missing information to the tool's definition in Daecore and generate it from there.

## Update the SDK after a tool changes

If you change a tool's name, arguments, reply or description, generate `tools.py` again:

```bash
python scripts/gen_python_sdk.py
```

Commit the result together with your change. A test fails if you forget. Before you commit,
look at the diff of `tools.py`: a renamed or removed method, argument or key breaks
programs that use it.

Changes inside a tool, such as a faster search, don't affect the SDK.

## Run the tests

```bash
python -m pytest tests/sdk
```

Most of these tests use a small script in place of the relay. `test_real_relay.py` uses
the real relay and a real service without models.

To test the built package, install it in an empty environment and run `smoke.py`. This
also works with Python 3.11, which Daecore itself doesn't support:

```bash
python -m hatchling build -t wheel
pip install dist/daecore_sdk-*.whl
python smoke.py
```

To check the types, run mypy in this folder. It also checks `sample.py`, which contains a
few mistakes on purpose, to prove that mypy finds them:

```bash
python -m mypy
```
