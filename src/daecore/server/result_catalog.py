"""The JSON Schemas of the replies that MCP delivers, built from the packet and view types that own the fields."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import get_type_hints

from daecore.agent_use.capabilities import RESULT_CONTRACTS_URI
from daecore.evidence_dates import ContentDate
from daecore.server import packets
from daecore.server.reply_contracts import (
    EMPTY_READ_LISTS,
    EVIDENCE_FIELDS,
    FAILURE_DETAIL_FIELDS,
    INTERNAL_FIELDS,
    BrowseView,
    CorrectionInspectionView,
    DocumentPageView,
    LinkInspectionView,
    MemoryInspectionView,
    PassageInspectionView,
    StatsView,
    include_sections,
    public_schema_names,
    result_schema,
)
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

_DIALECT = 'https://json-schema.org/draft/2020-12/schema'
# Packet declarations also admit failures and intermediate projections. These
# final read guarantees apply only to a successful public reply.
_READ_REQUIREMENTS = {
    'health': {(): ('readiness', 'content', 'models')},
    'browse': {(): ('count',), ('items', '[]'): ('id', 'recorded_at', 'time_basis', 'current'),
               ('full_text', '[]'): ('id', 'content'), ('record_facts', '[]'): ('id',)},
    'explore_link': {(): ('root', 'levels', 'counts', 'complete')},
}
_VIEW_REQUIREMENTS = {MemoryInspectionView: {(): ('memory_revision', 'current', 'created_at')}}
# The id's lane distinguishes otherwise overlapping inspection shapes.
# Tokens and reference suffixes remain opaque to this result schema.
_ID_PATTERNS = {MemoryInspectionView: '^(mem|imp)_', PassageInspectionView: '^corp_', DocumentPageView: '^doc_'}
_FAILURE_FIELDS = ('code', 'error', 'retryable', 'unconfirmed', 'by', 'action', 'field')
_DEFINITIONS = '#/$defs/'


def _nodes(root, node, path=()):
    """Walk declared structural fields only, resolving local schema references."""
    if '$ref' in node:
        yield from _nodes(root, root['$defs'][node['$ref'].removeprefix(_DEFINITIONS)], path)
    elif 'anyOf' in node:
        for branch in node['anyOf']:
            yield from _nodes(root, branch, path)
    elif not path:
        yield node
    else:
        key, *tail = path
        child = node.get('items') if key == '[]' else node.get('properties', {}).get(key)
        if isinstance(child, dict):
            yield from _nodes(root, child, tail)


def _remove(root, paths):
    for *path, key in paths:
        for parent in _nodes(root, root, path):
            parent.get('properties', {}).pop(key, None)
            if key in parent.get('required', ()):
                parent['required'].remove(key)
            # Dynamic maps, such as health.models, otherwise admit any key.
            if parent.get('type') == 'object' and parent.get('additionalProperties') is not False:
                parent.setdefault('properties', {})[key] = False


def _require(root, requirements):
    for path, fields in requirements.items():
        bound = False
        for parent in _nodes(root, root, path):
            # A requirement binds an open shape and those declaring its fields: a listed link is no record item.
            declared = parent.get('properties')
            if declared and not set(fields) <= set(declared):
                continue
            required = parent.setdefault('required', [])
            required.extend(field for field in fields if field not in required)
            bound = True
        if not bound:
            raise ValueError(f'no declared shape at {path} carries {", ".join(fields)}')


def _references(value):
    """The definitions that a schema uses, leaving out its literal values and the definitions themselves."""
    if isinstance(value, dict):
        reference = value.get('$ref')
        if isinstance(reference, str) and reference.startswith(_DEFINITIONS):
            yield reference.removeprefix(_DEFINITIONS)
        value = [item for key, item in value.items() if key not in {'$defs', 'const', 'enum', 'default', 'examples'}]
    if isinstance(value, list):
        for item in value:
            yield from _references(item)


def _prune_definitions(schema):
    """Omitted packet fields must not leave their unused definitions published."""
    definitions = schema.pop('$defs', {})
    used, pending = set(), set(_references(schema))
    while pending:
        name = pending.pop()
        used.add(name)
        pending.update(set(_references(definitions[name])) - used)
    if used:
        schema['$defs'] = {key: value for key, value in definitions.items() if key in used}
    return schema


def _add_envelope(schema):
    """The fields of every successful reply, whichever view it shows."""
    envelope = result_schema(packets.ToolPacket)
    properties = schema.setdefault('properties', {})
    properties['duration_ms'] = envelope['properties']['duration_ms']
    properties['outcome'] = {'type': 'string', 'not': {'enum': list(packets.FAILURE_OUTCOMES)}}
    required = schema.setdefault('required', [])
    required.extend(key for key in ('duration_ms', 'outcome') if key not in required)
    if 'notices' not in properties:
        properties['notices'] = {'type': 'array', 'items': result_schema(packets.Notice)}


def _name_workspace(node):
    """Publish a workspace by name, beside the id that is removed afterwards."""
    fields = node.get('properties', {})
    if 'workspace_id' in fields:
        fields['workspace'] = deepcopy(fields['workspace_id'])
    return fields


def _name_workspaces(schema, field):
    """Give each item of an evidence list, and each other location of its text, its workspace by name."""
    for item in _nodes(schema, schema, (field, '[]')):
        fields = _name_workspace(item)
        if 'origin_workspace_ids' in fields:
            origin = result_schema(MemoryInspectionView)['properties']
            fields.update({key: deepcopy(origin[key]) for key in ('origin_workspaces', 'origin_workspaces_total')})
    _remove(schema, [(field, '[]', name) for name in ('details', 'workspace_id', 'origin_workspace_ids')])
    files = (field, '[]', 'also_in', 'files', '[]')
    for location in _nodes(schema, schema, files):
        _name_workspace(location)
        if 'workspace_id' in location.get('required', ()):
            location['required'].append('workspace')
    _remove(schema, [(*files, 'workspace_id')])


def _add_read_fields(schema, tool):
    for field in EMPTY_READ_LISTS.get(tool, ()):
        if field in schema['required']:
            schema['required'].remove(field)
    schema['properties']['workspace'] = {'type': 'string'}
    if tool in EVIDENCE_FIELDS or tool == 'inspect':
        schema['properties']['evidence_policy'] = {'type': 'string'}
    for field in EVIDENCE_FIELDS.get(tool, ()):
        _name_workspaces(schema, field)


def _identify_view(schema, view_type):
    """What tells one inspection shape from the others."""
    _require(schema, _VIEW_REQUIREMENTS.get(view_type, {}))
    if view_type in _ID_PATTERNS:
        schema['properties']['id']['pattern'] = _ID_PATTERNS[view_type]
    if view_type is LinkInspectionView:
        # Every root names what it is and when it was recorded.
        schema['properties']['of'] = {
            'type': 'object', 'required': ['id', 'kind', 'recorded_at', 'time_basis'],
            'properties': {'id': {'type': 'string'}, 'kind': {'type': 'string'},
                           **result_schema(ContentDate)['properties']}}


def _success(tool, packet_type, view_type=None, *, reference=None):
    schema = result_schema(view_type or packet_type)
    _add_envelope(schema)
    _remove(schema, [(key,) for key in (*INTERNAL_FIELDS, *_FAILURE_FIELDS)])
    _add_read_fields(schema, tool)
    _require(schema, _READ_REQUIREMENTS.get(tool, {}))
    _identify_view(schema, view_type)
    if 'more' in schema['properties']:
        sections = include_sections(tool, reference)
        schema['properties']['more'] = {'type': 'array', 'items': {'enum': list(sections)}, 'minItems': 1, 'uniqueItems': True}
    if tool == 'fetch_stats':
        schema['oneOf'] = [
            {'required': ['totals'], 'not': {'required': ['complete']}},
            {'required': ['complete', 'reason'], 'properties': {'complete': {'const': False}},
             'not': {'anyOf': [{'required': ['totals']}, {'required': ['groups']}]}}
        ]
    return schema


def _failure(packet_type):
    schema = result_schema(packet_type)
    fields = schema['properties']
    error = {'type': 'object', 'additionalProperties': False,
             'properties': {key: fields[key] for key in ('code', 'field', 'retryable', 'action', 'by', 'unconfirmed')},
             'required': ['code', 'message', 'retryable', 'action', 'by']}
    error['properties']['message'] = fields['error']
    schema['properties'] = {
        'duration_ms': fields['duration_ms'], 'outcome': {'enum': list(packets.FAILURE_OUTCOMES)},
        'error': error, **{key: fields[key] for key in FAILURE_DETAIL_FIELDS if key in fields},
    }
    schema['required'] = ['duration_ms', 'outcome', 'error']
    return schema


def public_result_schema(tool, packet_type):
    """The success, refusal and error shapes for one registered tool."""
    if tool == 'inspect':
        views = [(MemoryInspectionView, 'mem_'), (PassageInspectionView, 'corp_'),
                 (DocumentPageView, 'doc_'), (LinkInspectionView, None), (CorrectionInspectionView, None)]
    else:
        views = [({'browse': BrowseView, 'fetch_stats': StatsView}.get(tool), None)]
    identity = f'{RESULT_CONTRACTS_URI}/{tool}'
    variants = [*(_success(tool, packet_type, view, reference=reference)
                  for view, reference in views), _failure(packet_type)]
    return {'$schema': _DIALECT, '$id': identity,
            'anyOf': [{'$id': f'{identity}/v{index}', **public_schema_names(_prune_definitions(schema))}
                      for index, schema in enumerate(variants)]}


def result_catalog(functions, *, include_schemas=False):
    """Compile the current application, refusing drift from its real inventory."""
    functions = dict(functions)
    if set(functions) != PUBLIC_MCP_TOOL_NAMES:
        raise ValueError('result contract tools differ from the registered public inventory')
    schemas = {name: public_result_schema(name, get_type_hints(function, include_extras=True)['return'])
               for name, function in sorted(functions.items())}
    encoded = json.dumps(schemas, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return {'schema_dialect': _DIALECT, 'digest': hashlib.sha256(encoded).hexdigest(),
            'channel': 'one JSON object in MCP content[0].text',
            'tools': {name: {'uri': f'{RESULT_CONTRACTS_URI}/{name}',
                             **({'schema': schema} if include_schemas else {})}
                      for name, schema in schemas.items()}}


__all__ = ['public_result_schema', 'result_catalog']
