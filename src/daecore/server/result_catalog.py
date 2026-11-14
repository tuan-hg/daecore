"""Content-free JSON Schemas for the replies actually delivered in MCP text.

Packet return annotations and final-view declarations remain their owners.
This compiler applies the shared disclosure rules to those definitions; it
does not advertise internal packets as public results or add a result channel.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import get_type_hints

from daecore.agent_use.capabilities import RESULT_CONTRACTS_URI
from daecore.agent_use.features import AgentFeatures
from daecore.classifier.agent_contract import CLASSIFIER_ONLY_PATHS
from daecore.evidence_dates import ContentDate
from daecore.server import packets
from daecore.server.reply_contracts import (
    EMPTY_READ_LISTS,
    EVIDENCE_FIELDS,
    FAILURE_DETAIL_FIELDS,
    INTERNAL_FIELDS,
    BrowseView,
    DocumentPageView,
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
    'browse': {(): ('count',), ('items', '[]'): ('id', 'recorded_at', 'time_basis', 'current', 'roles'),
               ('full_text', '[]'): ('id', 'content'), ('record_facts', '[]'): ('id',)},
    'explore_link': {(): ('root', 'levels', 'counts', 'complete')},
}


def _nodes(root, node, path=()):
    """Walk declared structural fields only, resolving local schema references."""
    if '$ref' in node:
        yield from _nodes(root, root['$defs'][node['$ref'].removeprefix('#/$defs/')], path)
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


def _prune_definitions(schema):
    """Omitted packet fields must not leave their unused definitions published."""
    def references(value):
        if isinstance(value, list):
            for item in value:
                yield from references(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key == '$ref' and isinstance(item, str) and item.startswith('#/$defs/'):
                    yield item.removeprefix('#/$defs/')
                elif key not in {'$defs', 'const', 'enum', 'default', 'examples'}:
                    yield from references(item)

    definitions = schema.pop('$defs', {})
    used, pending = set(), set(references(schema))
    while pending:
        name = pending.pop()
        if name not in used:
            used.add(name)
            pending.update(references(definitions[name]))
    if used:
        schema['$defs'] = {key: value for key, value in definitions.items() if key in used}
    return schema


def _success(tool, packet_type, view_type=None, *, reference=None, features):
    schema = result_schema(view_type or packet_type)
    envelope = result_schema(packets.ToolPacket)
    properties = schema.setdefault('properties', {})
    properties.update({key: envelope['properties'][key] for key in ('duration_ms', 'outcome')})
    properties['outcome'] = {'type': 'string', 'not': {'enum': list(packets.FAILURE_OUTCOMES)}}
    required = schema.setdefault('required', [])
    required.extend(key for key in ('duration_ms', 'outcome') if key not in required)
    # Notices are produced by every read family, independently of its view.
    if 'notices' not in properties:
        notice = result_schema(packets.Notice)
        properties['notices'] = {'type': 'array', 'items': notice}
    _remove(schema, [(key,) for key in (*INTERNAL_FIELDS, 'code', 'error', 'retryable', 'by', 'action', 'field')])
    for field in EMPTY_READ_LISTS.get(tool, ()):
        if field in schema['required']:
            schema['required'].remove(field)
    properties['workspace'] = {'type': 'string'}
    if tool in EVIDENCE_FIELDS or tool == 'inspect':
        properties['evidence_policy'] = {'type': 'string'}
    for field in EVIDENCE_FIELDS.get(tool, ()):
        for item in _nodes(schema, schema, (field, '[]')):
            fields = item.get('properties', {})
            if 'workspace_id' in fields:
                fields['workspace'] = deepcopy(fields['workspace_id'])
            if 'origin_workspace_ids' in fields:
                origin = result_schema(MemoryInspectionView)['properties']
                fields.update({key: deepcopy(origin[key]) for key in
                               ('origin_workspaces', 'origin_workspaces_total', 'origin_details')})
        _remove(schema, [(field, '[]', name) for name in ('details', 'workspace_id', 'origin_workspace_ids')])
    _require(schema, _READ_REQUIREMENTS.get(tool, {}))
    if tool == 'browse':
        for fact in _nodes(schema, schema, ('record_facts', '[]')):
            fact.setdefault('properties', {})['id'] = {'type': 'string'}
    if view_type is MemoryInspectionView:
        _require(schema, {(): ('memory_revision', 'current', 'created_at')})
    if tool == 'inspect' and view_type is not None:
        # The id's lane distinguishes otherwise overlapping inspection shapes.
        # Tokens and reference suffixes remain opaque to this result schema.
        properties['id']['pattern'] = ('^(mem|imp)_' if view_type is MemoryInspectionView else
                                        '^corp_' if view_type is PassageInspectionView else '^doc_')
    if tool == 'inspect' and view_type is None:
        # The links view intentionally retains its existing nested envelope.
        _require(schema, {(): ('inspection',)})
        for inspection in _nodes(schema, schema, ('inspection',)):
            keep = {'kind', 'lane', 'links'}
            inspection['properties'] = {key: value for key, value in inspection['properties'].items() if key in keep}
            inspection['required'] = sorted(keep)
            inspection['properties']['kind'] = {'const': 'link_inspection'}
            inspection['properties']['lane'] = {'const': 'links'}
            inspection['properties']['links'] = {
                'type': 'object', 'required': ['of', 'items', 'continuation'],
                'properties': {
                    'of': {'type': 'object', 'required': ['id', 'kind', 'recorded_at', 'time_basis'],
                           'properties': {'id': {'type': 'string'}, 'kind': {'type': 'string'},
                                          **result_schema(ContentDate)['properties']}},
                    'items': {'type': 'array', 'items': {'type': 'object'}},
                    'continuation': {'anyOf': [{'type': 'string'}, {'type': 'null'}]},
                },
            }
    if not features.classifier_installed:
        _remove(schema, CLASSIFIER_ONLY_PATHS.get(tool, ()))
    if 'more' in properties:
        sections = include_sections(tool, reference, features=features)
        properties['more'] = {'type': 'array', 'items': {'enum': list(sections)}, 'minItems': 1, 'uniqueItems': True}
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
             'properties': {key: fields[key] for key in ('code', 'field', 'retryable', 'action', 'by')},
             'required': ['code', 'message', 'retryable', 'action', 'by']}
    error['properties']['message'] = fields['error']
    schema['properties'] = {
        'duration_ms': fields['duration_ms'], 'outcome': {'enum': list(packets.FAILURE_OUTCOMES)},
        'error': error, **{key: fields[key] for key in FAILURE_DETAIL_FIELDS if key in fields},
    }
    schema['required'] = ['duration_ms', 'outcome', 'error']
    return schema


def public_result_schema(tool, packet_type, features: AgentFeatures):
    """The success, refusal and error shapes for one registered tool."""
    if tool == 'inspect':
        views = [(MemoryInspectionView, 'mem_'), (PassageInspectionView, 'corp_'),
                 (DocumentPageView, 'doc_'), (None, None)]
    else:
        views = [({'browse': BrowseView, 'fetch_stats': StatsView}.get(tool), None)]
    profile = 'with-labels' if features.classifier_installed else 'core'
    identity = f'{RESULT_CONTRACTS_URI}/{profile}/{tool}'
    variants = [*(_success(tool, packet_type, view, reference=reference, features=features)
                  for view, reference in views), _failure(packet_type)]
    return {'$schema': _DIALECT, '$id': identity,
            'anyOf': [{'$id': f'{identity}/v{index}', **public_schema_names(_prune_definitions(schema))}
                      for index, schema in enumerate(variants)]}


def result_catalog(functions, features: AgentFeatures, *, include_schemas=False):
    """Compile the current application, refusing drift from its real inventory."""
    functions = dict(functions)
    if set(functions) != PUBLIC_MCP_TOOL_NAMES:
        raise ValueError('result contract tools differ from the registered public inventory')
    schemas = {name: public_result_schema(name, get_type_hints(function, include_extras=True)['return'], features)
               for name, function in sorted(functions.items())}
    encoded = json.dumps(schemas, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return {'profile': 'with-labels' if features.classifier_installed else 'core',
            'schema_dialect': _DIALECT, 'digest': hashlib.sha256(encoded).hexdigest(),
            'channel': 'one JSON object in MCP content[0].text',
            'tools': {name: {'uri': f'{RESULT_CONTRACTS_URI}/{name}',
                             **({'schema': schema} if include_schemas else {})}
                      for name, schema in schemas.items()}}


__all__ = ['public_result_schema', 'result_catalog']
