"""Capacity disclosure preserves known lower bounds and unknown remainders."""
from __future__ import annotations

import shutil
from types import SimpleNamespace

import pytest

from daecore.inference.model_preparation import (
    MODEL_PREPARATION_HEADROOM_BYTES,
    PlannedTransfer,
    PreparePlan,
    preparation_plan,
)

_HEADROOM = MODEL_PREPARATION_HEADROOM_BYTES


@pytest.mark.parametrize(('download', 'installed', 'free', 'expected'), [
    (10, 20, _HEADROOM + 29, False), (10, 20, _HEADROOM + 30, True), (10, 20, _HEADROOM + 31, True),
    (10, 20, None, None), (None, 20, _HEADROOM + 19, False), (None, 20, _HEADROOM + 20, None),
    (10, None, _HEADROOM + 9, False), (10, None, _HEADROOM + 10, None),
    (None, None, _HEADROOM + 100, None), (0, 0, 0, False), (0, 0, _HEADROOM, True),
])
def test_required_bytes_and_capacity_certainty(download, installed, free, expected):
    plan = PreparePlan((PlannedTransfer('embedder', 'model', ('file',), download, installed),), free)
    assert plan.disk_sufficient is expected
    assert plan.known_download_bytes == (download or 0)
    assert plan.known_required_disk_bytes == _HEADROOM + (download or 0) + (installed or 0)
    assert plan.has_unknown_sizes is (download is None or installed is None)


def test_unknown_role_does_not_erase_another_roles_shortfall():
    plan = PreparePlan((
        PlannedTransfer('embedder', 'model-a', ('a',), 100, 200),
        PlannedTransfer('reranker', 'model-b', ('b',), None, None),
    ), _HEADROOM + 299)
    assert plan.known_required_disk_bytes == _HEADROOM + 300
    assert plan.has_unknown_sizes is True
    assert plan.disk_sufficient is False


@pytest.mark.parametrize('unavailable', [False, True])
def test_preparation_probes_existing_model_ancestor_and_preserves_unknown(tmp_path, monkeypatch, unavailable):
    from daecore import paths
    from daecore.inference import model_status

    model_root = tmp_path / 'new-home' / 'models'
    monkeypatch.setattr(paths, 'models_home', lambda: model_root)
    status_calls = []

    def statuses(config, **kwargs):
        status_calls.append((config, kwargs))
        return [
            SimpleNamespace(state='verified'), SimpleNamespace(state='not-applicable'),
            SimpleNamespace(state='missing', role='embedder', model_id='model', realization='cpu',
                            missing=('missing-file',), corrupt=('corrupt-file',),
                            missing_download_bytes=10, missing_installed_bytes=20),
        ]

    monkeypatch.setattr(model_status, 'model_role_statuses', statuses)
    probes = []

    def probe(path):
        probes.append(path)
        if unavailable:
            raise OSError('capacity unavailable')
        return SimpleNamespace(free=_HEADROOM + 30)

    monkeypatch.setattr(shutil, 'disk_usage', probe)
    config = object()
    plan = preparation_plan(config, classifier_requested=False)
    assert status_calls == [(config, {'trust_persisted_stamp': True, 'classifier_installed': False})]
    assert probes == [tmp_path]
    assert not model_root.exists()
    assert plan.transfers == (PlannedTransfer(
        'embedder', 'model [cpu]', ('missing-file', 'corrupt-file'), 10, 20),)
    assert plan.free_disk_bytes == (None if unavailable else _HEADROOM + 30)
    assert plan.disk_sufficient is (None if unavailable else True)
