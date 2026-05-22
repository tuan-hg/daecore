"""Runtime fingerprint regression coverage."""
from __future__ import annotations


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
