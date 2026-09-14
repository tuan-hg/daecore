"""Embedding execution identity is part of the served index contract."""
import pytest

from daecore import storage
from tests.storage import test_drift_report as drift_base


@pytest.fixture
def case(tmp_path):
    instance = drift_base.CheckVersionDriftTests()
    instance.db_path = tmp_path / 'index.db'
    instance.setUp()
    yield instance
    instance.tearDown()


def test_current_execution_contract_serves_dense(case):
    case._build()
    report = case._report()
    assert report.is_ok
    assert (report.kind, report.severity) == ('ok', 'ok')
    assert report.dense_usable and report.bm25_usable
    assert not report.refuse and not report.degraded


def test_compat_contract_mismatch_suppresses_dense(case):
    case._build()
    storage.set_meta(case.conn, 'embed_compat_contract', 'future.embed.v9')
    case.conn.commit()
    report = case._report()
    assert report.kind == 'embed-compat'
    assert not report.dense_usable and report.bm25_usable
    assert 'refresh --all' in report.message


def test_missing_compat_contract_suppresses_dense(case):
    case._build()
    case.conn.execute(
        "DELETE FROM daecore_meta WHERE key = 'embed_compat_contract'",
    )
    case.conn.commit()
    report = case._report()
    assert not report.dense_usable
    assert report.kind == 'embed-compat'
