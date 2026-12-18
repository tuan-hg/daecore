"""JSON convergence removes owned output without claiming foreign content."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from daecore.setup.execute import apply_plans
from daecore.setup.merge.json_patch import SETUP_HASH_BASIS_KEY, JsonPatchEngine
from daecore.setup.merge.types import MergeAction
from daecore.setup.plan import HostPlan, PlanItem
from daecore.setup.uninstall import apply_uninstall, resolve_uninstall_plan
from daecore.setup.uninstall_types import UninstallItem


def _key(path='/mcpServers/daecore', sentinel='example.mcp@1', **values):
    return {
        'op': 'upsert-by-key', 'path': path, 'sentinel': sentinel,
        'value': {'_daecore_owned': sentinel, 'command': 'managed', **values},
    }


def _array(path='/hooks/start', sentinel='example.hook@1', **values):
    return {
        **_key(path, sentinel, **values),
        'op': 'upsert-by-sentinel',
    }


def _plan(existing, patches, *, version='1', template_hash='template'):
    return JsonPatchEngine().plan(
        existing, json.dumps({'patches': patches}), version,
        template_hash=template_hash,
    )


@pytest.mark.parametrize('container', ['object', 'array'])
@pytest.mark.parametrize('sentinel', ['example.retired@1', 'example.mcp@1'])
def test_undeclared_position_is_pruned_even_when_sentinel_is_still_declared(
    container, sentinel,
):
    current = _key()
    doc = json.loads(_plan(None, [current]).payload)
    obsolete = {'_daecore_owned': sentinel, 'command': 'obsolete'}
    peer = {'command': 'user'}
    doc['extra'] = (
        {'old': obsolete, 'peer': peer} if container == 'object'
        else [peer, obsolete, 7]
    )
    original = copy.deepcopy(doc)

    plan = _plan(json.dumps(doc), [current])

    assert plan.action is MergeAction.STALE_REFRESH
    result = json.loads(plan.payload)
    assert result['extra'] == ({'peer': peer} if container == 'object' else [peer, 7])
    assert result['mcpServers']['daecore'] == current['value']
    assert doc == original
    assert 'obsolete' in plan.diff_preview
    assert _plan(plan.payload, [current]).action is MergeAction.NOOP


@pytest.mark.parametrize('op', ['key', 'array'])
def test_declared_entry_is_an_opaque_owned_subtree(op):
    make = _key if op == 'key' else _array
    current = make(nested={'_daecore_owned': 'example.nested@1', 'value': 7})
    installed = _plan(None, [current]).payload
    assert _plan(installed, [current]).action is MergeAction.NOOP


@pytest.mark.parametrize('marker', ['', None, False, 1, [], {'_daecore_owned': 'data'}])
def test_malformed_marker_does_not_authorize_pruning(marker):
    current = _key()
    doc = json.loads(_plan(None, [current]).payload)
    doc['foreign'] = {'_daecore_owned': marker, 'value': 7}
    assert _plan(json.dumps(doc), [current]).action is MergeAction.NOOP


@pytest.mark.parametrize('changed', ['sentinel', 'path'])
@pytest.mark.parametrize('edited', [False, True])
def test_key_identity_change_converges_without_losing_edit_detection(changed, edited):
    old = _key()
    doc = json.loads(_plan(None, [old]).payload)
    if edited:
        doc['mcpServers']['daecore']['command'] = 'operator-edit'
    new = _key(
        path='/servers/daecore' if changed == 'path' else old['path'],
        sentinel='example.mcp@2' if changed == 'sentinel' else old['sentinel'],
    )

    plan = _plan(json.dumps(doc), [new], version='2', template_hash='new')

    assert plan.action is MergeAction.STALE_REFRESH
    assert ('restoring' in plan.rationale) is edited
    result = json.loads(plan.payload)
    if changed == 'path':
        assert 'daecore' not in result['mcpServers']
        assert result['servers']['daecore'] == new['value']
    else:
        assert result['mcpServers']['daecore'] == new['value']
    assert _plan(plan.payload, [new], version='2', template_hash='new').action is MergeAction.NOOP


@pytest.mark.parametrize('edited', [False, True])
def test_retirement_preserves_edit_detection_of_original(edited):
    current, retired = _key(), _array()
    doc = json.loads(_plan(None, [current, retired]).payload)
    if edited:
        doc['mcpServers']['daecore']['command'] = 'operator-edit'
    plan = _plan(json.dumps(doc), [current], version='2', template_hash='new')
    assert plan.action is MergeAction.STALE_REFRESH
    assert ('restoring' in plan.rationale) is edited
    assert json.loads(plan.payload)['hooks']['start'] == []


def test_edit_confined_to_a_retired_entry_is_detected_and_restored():
    current, retired = _key(), _array()
    doc = json.loads(_plan(None, [current, retired]).payload)
    doc['hooks']['start'][0]['command'] = 'operator-edit'
    plan = _plan(json.dumps(doc), [current], version='2', template_hash='new')
    assert plan.action is MergeAction.STALE_REFRESH and 'restoring' in plan.rationale
    assert 'operator-edit' in plan.diff_preview


def test_move_into_a_retired_owned_parent_uses_the_original_ownership_boundary():
    old = _key('/parent', 'example.outer@1', child={'command': 'old'})
    installed = _plan(None, [old]).payload
    new = _key('/parent/child', 'example.inner@1', command='new')
    plan = _plan(installed, [new], version='2', template_hash='new')
    assert plan.action is MergeAction.STALE_REFRESH
    assert json.loads(plan.payload)['parent'] == {'child': new['value']}


def test_new_array_under_a_retired_parent_does_not_repair_the_old_hash():
    old = _key('/parent', 'example.outer@1', child=None)
    installed = _plan(None, [old]).payload
    new = _array('/parent/child', 'example.inner@1')
    plan = _plan(installed, [new], version='2', template_hash='new')
    assert plan.action is MergeAction.STALE_REFRESH
    assert json.loads(plan.payload)['parent'] == {'child': [new['value']]}


@pytest.mark.parametrize('basis', [None, 3])
@pytest.mark.parametrize('change', ['template', 'edit'])
def test_an_unsupported_hash_basis_still_restores_owned_content(basis, change):
    installed = _key(command='old')
    doc = json.loads(_plan(None, [installed]).payload)
    if basis is None:
        del doc[SETUP_HASH_BASIS_KEY]
    else:
        doc[SETUP_HASH_BASIS_KEY] = basis
    if change == 'edit':
        doc['mcpServers']['daecore']['command'] = 'operator-edit'
    target = _key(command='new') if change == 'template' else installed

    plan = _plan(json.dumps(doc), [target], version='2', template_hash='new')

    assert plan.action is MergeAction.STALE_REFRESH
    assert 'operator-edit' not in plan.payload


def test_decoded_pointer_and_direct_array_membership_define_ownership():
    current = _array('/hooks/a~1b~0c')
    doc = json.loads(_plan(None, [current]).payload)
    peer = {'nested': [copy.deepcopy(current['value'])], 'user': 7}
    doc['hooks']['a/b~c'].insert(0, peer)
    plan = _plan(json.dumps(doc), [current])
    assert plan.action is MergeAction.STALE_REFRESH
    assert json.loads(plan.payload)['hooks']['a/b~c'] == [
        {'nested': [], 'user': 7}, current['value'],
    ]


@pytest.mark.parametrize('stamps', [{}, {'_daecore_setup_version': '1'}])
@pytest.mark.parametrize('marker', ['absent', '', None, []])
def test_an_approved_refresh_cannot_replace_an_unowned_key_collision(
    tmp_path, host_configuration_authority, stamps, marker,
):
    foreign = {'command': 'hand-rolled', 'args': []}
    if marker != 'absent':
        foreign['_daecore_owned'] = marker
    before = json.dumps({'mcpServers': {'daecore': foreign}, **stamps})
    target = tmp_path / 'mcp.json'
    target.write_text(before, encoding='utf-8')
    merge = _plan(before, [_key()])
    assert merge.action is MergeAction.ORPHAN_FILE_NO_MARKER
    item = PlanItem(
        target_path=target, engine=JsonPatchEngine(), template_text='',
        template_hash='template', merge_plan=merge, expected_exists=True,
        expected_content_hash=hashlib.sha256(target.read_bytes()).hexdigest(),
    )
    # An approved refresh uses this exact executor path with customization skipping disabled.
    report = apply_plans([HostPlan('example', True, [item])], skip_customized=False)
    assert report.outcomes[0].status == 'skipped'
    assert target.read_text(encoding='utf-8') == before


def test_proven_markerless_key_can_refresh_but_partial_stamps_cannot_claim_it():
    current = _key()
    doc = json.loads(_plan(None, [current]).payload)
    del doc['mcpServers']['daecore']['_daecore_owned']
    replacement = _key(command='new-managed')
    assert _plan(json.dumps(doc), [replacement]).action is MergeAction.STALE_REFRESH
    del doc['_daecore_setup_content_hash']
    assert _plan(json.dumps(doc), [replacement]).action is MergeAction.ORPHAN_FILE_NO_MARKER


def _removal(path, kind='json-remove-by-key'):
    return UninstallItem(
        target_path=path, kind=kind, sentinels=['example.mcp@1'],
        json_paths=['/mcpServers/daecore'],
    )


@pytest.mark.parametrize('before', ['{broken', '[]', 'null'])
def test_unreadable_or_non_object_json_is_an_error(tmp_path, before):
    target = tmp_path / 'config.json'
    target.write_text(before, encoding='utf-8')
    item = resolve_uninstall_plan([_removal(target)])[0]
    assert item.planned_status == 'error'
    assert apply_uninstall([item])[0].status == 'error'
    assert target.read_text(encoding='utf-8') == before


@pytest.mark.parametrize('doc', [{}, {'user': {}}, {'user': 7}, {'mcpServers': None}])
def test_absent_owned_key_never_creates_parents_or_deletes_foreign_file(tmp_path, doc):
    before = json.dumps(doc)
    target = tmp_path / 'config.json'
    target.write_text(before, encoding='utf-8')
    item = resolve_uninstall_plan([_removal(target)])[0]
    assert item.planned_status == 'noop'
    assert apply_uninstall([item])[0].status == 'noop'
    assert target.read_text(encoding='utf-8') == before


@pytest.mark.parametrize('kind', ['json-remove-by-key', 'json-remove-by-sentinel'])
def test_uninstall_prunes_every_marked_entry_without_historical_declarations(tmp_path, kind):
    target = tmp_path / 'config.json'
    peer = {'_daecore_owned': None, 'user': 9}
    target.write_text(json.dumps({
        'objects': {'old': _key()['value'], 'user': peer},
        'array': [_array()['value'], 'user'],
        '_daecore_setup_version': '1',
    }), encoding='utf-8')
    item = resolve_uninstall_plan([UninstallItem(target, kind)])[0]
    assert item.planned_status == 'removed'
    assert item.kind == kind
    assert not item.unlink
    assert apply_uninstall([item])[0].status == 'removed'
    assert json.loads(target.read_text(encoding='utf-8')) == {
        'objects': {'user': peer}, 'array': ['user'],
    }


@pytest.mark.parametrize('stamps_only', [False, True])
def test_owned_json_husk_unlinks_without_changing_the_recipe(tmp_path, stamps_only):
    doc = json.loads(_plan(None, [_key()]).payload)
    if stamps_only:
        del doc['mcpServers']
    target = tmp_path / 'config.json'
    target.write_text(json.dumps(doc), encoding='utf-8')
    item = resolve_uninstall_plan([_removal(target)])[0]
    assert item.kind == 'json-remove-by-key'
    assert item.planned_status == 'removed'
    assert item.unlink
    assert item.payload is None
    assert apply_uninstall([item])[0].status == 'removed'
    assert not target.exists()


@pytest.mark.parametrize('peer', [{}, [], {'nested': {}}])
@pytest.mark.parametrize('stamps_only', [False, True])
def test_preexisting_empty_foreign_containers_survive_owned_removal(
    tmp_path, peer, stamps_only,
):
    doc = json.loads(_plan(None, [_key()]).payload)
    if stamps_only:
        del doc['mcpServers']
    doc['user'] = peer
    target = tmp_path / 'config.json'
    target.write_text(json.dumps(doc), encoding='utf-8')
    item = resolve_uninstall_plan([_removal(target)])[0]
    assert item.planned_status == 'removed'
    assert not item.unlink
    assert apply_uninstall([item])[0].status == 'removed'
    assert json.loads(target.read_text(encoding='utf-8'))['user'] == peer


@pytest.mark.parametrize('edited', [False, True])
def test_uninstall_removes_only_stamp_proven_markerless_keys(tmp_path, edited):
    doc = json.loads(_plan(None, [_key()]).payload)
    del doc['mcpServers']['daecore']['_daecore_owned']
    doc['user'] = 7
    if edited:
        doc['mcpServers']['daecore']['command'] = 'hand-rolled'
    target = tmp_path / 'config.json'
    target.write_text(json.dumps(doc), encoding='utf-8')
    item = resolve_uninstall_plan([_removal(target)])[0]
    assert apply_uninstall([item])[0].status == 'removed'
    result = json.loads(target.read_text(encoding='utf-8'))
    assert ('daecore' in result['mcpServers']) is edited
    assert result['user'] == 7
    assert not any(key.startswith('_daecore_setup_') for key in result)


@pytest.mark.parametrize('edited', [False, True])
def test_review_binds_the_markerless_key_even_when_setup_stamps_stay_identical(tmp_path, edited):
    doc = json.loads(_plan(None, [_key()]).payload)
    del doc['mcpServers']['daecore']['_daecore_owned']
    target = tmp_path / 'config.json'
    target.write_bytes(json.dumps(doc).encode())
    [item] = resolve_uninstall_plan([_removal(target)])
    if edited:
        doc['mcpServers']['daecore']['command'] = 'personal'
    saved = json.dumps({'new': 'peer', **doc}).encode()
    target.write_bytes(saved)

    [report] = apply_uninstall([item])

    if edited:
        assert report.status == 'error'
        assert target.read_bytes() == saved
    else:
        assert report.status == 'removed'
        assert json.loads(target.read_bytes()) == {'new': 'peer', 'mcpServers': {}}
