"""The plugin's `connection.py` inside the harness: each call goes over the worker's pipe to the isolated Daecore."""

import json

import __main__ as worker


class Connection:
    def __init__(self, hermes_home):
        pass

    def call(self, tool, arguments):
        return json.loads(worker.request({"plugin": tool, "args": arguments})["result"])

    def save_message(self, text):
        worker.request({"plugin": "save_message", "args": {"text": text}})
