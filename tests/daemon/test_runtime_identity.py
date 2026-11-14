"""Runtime fingerprint regression coverage."""
from __future__ import annotations

import hashlib
import os

import pytest


@pytest.fixture(autouse=True)
def _restore_process_runtime_fingerprint():
    """A fake installed runtime must never survive this test module."""
    from daecore.daemon import identity

    identity.runtime_fingerprint.cache_clear()
    try:
        yield
    finally:
        identity.runtime_fingerprint.cache_clear()


class _FakeDist:
    version = "0.1.0"

    def __init__(self, record: str) -> None:
        self.record = record

    def read_text(self, name: str) -> str | None:
        return self.record if name == "RECORD" else None


def test_runtime_fingerprint_changes_when_installed_record_changes(monkeypatch, tmp_path):
    from daecore.daemon import identity

    pkg = tmp_path / "site-packages" / "daecore" / "__init__.py"
    pkg.parent.mkdir(parents=True)
    pkg.write_text("", encoding="utf-8")

    import daecore

    monkeypatch.setattr(daecore, "__file__", str(pkg))
    monkeypatch.setattr(
        identity.metadata,
        "distribution",
        lambda name: _FakeDist("daecore/__init__.py,sha256=old,12\n"),
    )
    identity.runtime_fingerprint.cache_clear()
    first = identity.runtime_fingerprint()

    monkeypatch.setattr(
        identity.metadata,
        "distribution",
        lambda name: _FakeDist("daecore/__init__.py,sha256=new,12\n"),
    )
    identity.runtime_fingerprint.cache_clear()
    second = identity.runtime_fingerprint()

    assert first != second


def test_runtime_fingerprint_is_cached_for_running_process(monkeypatch, tmp_path):
    from daecore.daemon import identity

    pkg = tmp_path / "site-packages" / "daecore" / "__init__.py"
    pkg.parent.mkdir(parents=True)
    pkg.write_text("", encoding="utf-8")

    import daecore

    record = {"value": "daecore/__init__.py,sha256=old,12\n"}
    monkeypatch.setattr(daecore, "__file__", str(pkg))
    monkeypatch.setattr(
        identity.metadata,
        "distribution",
        lambda name: _FakeDist(record["value"]),
    )
    identity.runtime_fingerprint.cache_clear()

    first = identity.runtime_fingerprint()
    record["value"] = "daecore/__init__.py,sha256=new,12\n"
    second = identity.runtime_fingerprint()

    assert second == first


def test_runtime_fingerprint_for_install_matches_runtime_algorithm(tmp_path):
    from daecore.daemon import identity

    runtime = tmp_path / "runtime"
    site = runtime / "Lib" / "site-packages"
    package = site / "daecore"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    dist = site / "daecore-0.1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.4\nName: daecore\nVersion: 0.1.0\n",
        encoding="utf-8",
    )
    record = "daecore/__init__.py,sha256=payload,12\n"
    (dist / "RECORD").write_text(record, encoding="utf-8")

    digest = hashlib.sha256()
    digest.update(str(package.resolve()).encode("utf-8", errors="surrogateescape"))
    digest.update(b"\0")
    digest.update(b"0.1.0")
    digest.update(b"\0")
    digest.update(record.encode("utf-8", errors="surrogateescape"))

    assert identity.runtime_fingerprint_for_install(runtime) == digest.hexdigest()[:32]
    assert identity.runtime_version_for_install(runtime) == "0.1.0"


def test_runtime_version_revalidates_changed_candidate_metadata(tmp_path):
    from daecore.daemon import identity

    runtime = tmp_path / "runtime"
    site = runtime / "Lib" / "site-packages"
    package = site / "daecore"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    dist = site / "daecore-0.1.0.dist-info"
    dist.mkdir()
    metadata = dist / "METADATA"
    metadata.write_text("Name: daecore\nVersion: 0.1.0\n", encoding="utf-8")
    (dist / "RECORD").write_text("record-v1\n", encoding="utf-8")

    assert identity.runtime_version_for_install(runtime) == "0.1.0"
    metadata.write_text("Name: daecore\nVersion: 0.2.0\n", encoding="utf-8")
    assert identity.runtime_version_for_install(runtime) == "0.2.0"


def test_runtime_fingerprint_uses_exact_receipt_when_dist_info_is_unreadable(
    tmp_path, monkeypatch,
):
    from daecore.daemon import identity
    from daecore.daemon.update import state as update_state

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    runtime = tmp_path / 'runtime' / 'daecore-0.2.0'
    package = runtime / 'Lib' / 'site-packages' / 'daecore'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('__version__ = "0.2.0"\n', encoding='utf-8')
    update_state.write_update_state(update_state.UpdateState(
        source_kind='published', installed_version='0.2.0',
        runtime_target=str(runtime),
    ))

    stat = (package / '__init__.py').stat()
    source_evidence = f'__init__.py:{stat.st_size}:{stat.st_mtime_ns}'
    payload = '\0'.join((str(package.resolve()), '0.2.0', source_evidence))
    expected = hashlib.sha256(payload.encode('utf-8')).hexdigest()[:32]
    assert identity.runtime_fingerprint_for_install(runtime) == expected


def test_payload_digest_covers_code_below_windows_junctions(tmp_path):
    from daecore.daemon.identity import installed_payload_sha256

    runtime = tmp_path / 'runtime'
    package = runtime / 'Lib' / 'site-packages' / 'daecore'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    component = package / 'component'
    if os.name == 'nt':
        import _winapi

        linked = runtime / 'linked-code'
        linked.mkdir()
        _winapi.CreateJunction(str(linked), str(component))
    else:
        component.mkdir()
    module = component / '__init__.py'
    module.write_text('VALUE = 1\n')
    before = installed_payload_sha256(runtime)
    module.write_text('VALUE = 2\n')
    assert installed_payload_sha256(runtime) != before
