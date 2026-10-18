"""Inspect machine-output routes for the CLI contract census."""
import argparse


def json_capable(route):
    for action in route.parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            continue
        if '--json' in action.option_strings or (action.choices is not None and 'json' in action.choices):
            return True
    return False
