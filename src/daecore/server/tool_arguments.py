"""What each tool accepts, as hosts are served it, and the check of a call against that."""
from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from daecore.server.tool_codes import MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE
from daecore.server.tool_inventory import KEEP_NULL


@dataclass(frozen=True)
class ToolArguments:
    """The arguments that one application's tools accept, never shared with another."""

    # Each tool's argument schema as hosts are served it: the one source of the
    # accepted names and of the schema a refusal repeats.
    schemas: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    validation: Mapping[str, Callable[[dict[str, Any]], Any]] = field(default_factory=dict)
    content_readiness: frozenset[str] = frozenset()

    def registers(self, tool_name: str) -> bool:
        return not self.schemas or tool_name in self.schemas

    def reminder(self, tool_name: str) -> str:
        """One sentence giving the tool's served argument schema, or nothing for an unregistered tool.

        An agent app can keep showing an old description after an update, so this may be its only current copy.
        """
        schema = self.schemas.get(tool_name)
        if schema is None:
            return ''
        return (f'{tool_name} takes these arguments now, whatever an older description shows: '
                + json.dumps(schema, ensure_ascii=False, separators=(',', ':')))

    def unknown(self, tool_name: str, arguments: Mapping) -> list[str]:
        """The argument names the tool does not accept."""
        schema = self.schemas.get(tool_name)
        return [] if schema is None else sorted(set(arguments).difference(schema.get('properties', {})))

    def unknown_refusal(self, tool_name: str, unknown: list[str]) -> MCPError:
        """The refusal of unknown argument names, with the arguments the tool does accept.

        It suggests no replacement: the nearest name is too often not the one the agent meant.
        """
        schema = self.schemas[tool_name]
        accepted = sorted(schema.get('properties', {}))
        return MCPError(
            code=MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE,
            # Hosts show the model the message and not always the data, so the schema is in both.
            message=(
                f"{tool_name} received unknown argument(s): {', '.join(unknown)}. "
                f"It accepts: {', '.join(accepted) or 'no arguments'}. "
                f"{self.reminder(tool_name)}"
            ),
            data={
                'tool': tool_name,
                'unknown_arguments': unknown,
                'accepted_arguments': accepted,
                'arguments_schema': schema,
                'recovery': 'build the call from arguments_schema; argument names are not interchangeable',
            },
        )

    def problem(self, tool_name: str, arguments: Mapping) -> str | None:
        """Each invalid argument value, by field and rule, else None.

        Checked here first because the SDK's error repeats every rejected value, which can be long or private.
        """
        validate = self.validation.get(tool_name)
        if validate is None:
            return None
        try:
            validate(dict(arguments))
        except ValidationError as exc:
            return '; '.join(
                f"{'.'.join(str(part) for part in error['loc']) or 'arguments'}: {error['msg']}"
                for error in exc.errors(include_url=False, include_context=False, include_input=False)
            )
        return None


def serve(tools: Mapping[str, Any]) -> ToolArguments:
    """Make every registered tool reject unknown arguments, and publish the schema and description hosts receive."""
    schemas: dict[str, Mapping[str, Any]] = {}
    validation: dict[str, Callable[[dict[str, Any]], Any]] = {}
    for name, tool in tools.items():
        metadata = getattr(tool, 'fn_metadata', None)
        tool.parameters = _closed_schema(name, getattr(metadata, 'arg_model', None))
        tool.description = _served_description(tool.description or '')
        # The check of a call reads what hosts are served, so neither can drift from the other.
        schemas[name] = tool.parameters
        validation[name] = metadata.validate_arguments
    ready = frozenset(name for name, tool in tools.items() if getattr(tool.fn, '_daecore_content_readiness', False))
    return ToolArguments(MappingProxyType(schemas), MappingProxyType(validation), ready)


def _closed_schema(name: str, model: Any) -> dict:
    if model is None:
        raise RuntimeError(f'MCPServer tool {name!r} has no argument model')
    model.model_config['extra'] = 'forbid'
    model.model_rebuild(force=True)
    schema = _served_schema(model.model_json_schema(by_alias=True), compact_choices=name in ('browse', 'fetch_stats'))
    if schema.get('additionalProperties') is not False:
        raise RuntimeError(f'MCPServer tool {name!r} did not reject unknown arguments')
    return schema


# Keywords whose values are data rather than schemas, copied as they are.
_DATA_KEYWORDS = frozenset({'default', 'enum', 'const', 'examples', 'required'})
_UNSERVED = frozenset({'$defs', '$ref', 'title'})
_NULL = {'type': 'null'}
(_KEEP_NULL_KEY,) = KEEP_NULL


def _served_schema(schema: dict, *, compact_choices: bool = False) -> dict:
    """``schema`` as agent apps receive it: local references replaced by their definitions, without titles and
    without a null that only means "not given" (see ``KEEP_NULL``).

    Some apps handle neither references nor nullable unions well, and every byte is sent with each model request.
    """
    return _Inlined(schema.get('$defs', {}), compact_choices).node(schema, ())


@dataclass(frozen=True)
class _Inlined:
    """Rewrites a schema's nodes; ``path`` holds the definitions that enclose the node."""

    definitions: Mapping[str, Any]
    compact_choices: bool

    def node(self, node: Any, path: tuple[str, ...]) -> Any:
        if isinstance(node, list):
            return [self.node(item, path) for item in node]
        if not isinstance(node, dict):
            return node
        shown = {key: self._keyword(key, value, path) for key, value in node.items() if key not in _UNSERVED}
        reference = node.get('$ref')
        if reference is not None:
            # Keys beside the reference, such as its description, describe this use.
            shown = {**self._definition(reference, path), **shown}
        if self.compact_choices and path and _is_choice(shown):
            # Exact queries inline many closed string choices. Their literal values already enforce the type.
            # Only compact nested definitions, so shared top-level arguments still publish the same schema.
            shown.pop('type')
        return shown if shown.pop(_KEEP_NULL_KEY, False) else _without_null(shown)

    def _keyword(self, key: str, value: Any, path: tuple[str, ...]) -> Any:
        if key == 'properties':
            return {name: self.node(child, path) for name, child in value.items()}
        return value if key in _DATA_KEYWORDS else self.node(value, path)

    def _definition(self, reference: str, path: tuple[str, ...]) -> dict:
        name = reference.removeprefix('#/$defs/')
        if name == reference or name not in self.definitions or name in path:
            raise RuntimeError(f'argument schema reference {reference!r} cannot be inlined')
        return self.node(self.definitions[name], (*path, name))


def _is_choice(node: dict) -> bool:
    return node.get('type') == 'string' and not {'enum', 'const'}.isdisjoint(node)


def _without_null(node: dict) -> dict:
    """``node`` with a null branch, and the null default that goes with it, left out."""
    branches = node.get('anyOf')
    if not isinstance(branches, list) or _NULL not in branches:
        return node
    kept = [branch for branch in branches if branch != _NULL]
    shown = {key: value for key, value in node.items()
             if key != 'anyOf' and not (key == 'default' and value is None)}
    return {**kept[0], **shown} if len(kept) == 1 else {**shown, 'anyOf': kept}


# A description line that starts a list item keeps its own line.
_LIST_ITEM = re.compile(r'(?:[-*+]|\d+[.)]) ')


def _served_description(docstring: str) -> str:
    """A tool's docstring as agent apps are served it: without indentation, one line for each paragraph or list item.

    Apps cut long descriptions (Claude Code 2.1.296 shows 4,096 characters), and a line break costs a token.
    """
    lines: list[str] = []
    for line in inspect.cleandoc(docstring).split('\n'):
        text = line.strip()
        if _continues(lines, text):
            lines[-1] += ' ' + text
        else:
            lines.append(text)
    return '\n'.join(lines)


def _continues(lines: list[str], text: str) -> bool:
    """Whether ``text`` goes on with the paragraph or list item that ``lines`` ends with."""
    inside = bool(lines) and lines[-1] != ''
    return inside and text != '' and not _LIST_ITEM.match(text)


__all__ = ['ToolArguments', 'serve']
