"""Unit tests for `daecore.inference.lora_bundle` — manifest, verify, pull, publish.

Covers the security-critical surface (parse_bundle_ref allow-list,
verify_bundle hash mismatch, lift gate refusal) and the deterministic
plumbing (write/read round-trip, manifest schema).

Network paths (`pull_bundle`) are exercised via a `urllib.request.urlopen`
monkey-patch so no real network call fires in CI.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from daecore.inference import lora_bundle as lb


def _mktmp() -> Path:
    """tempfile.mkdtemp wrapper returning a Path."""
    return Path(tempfile.mkdtemp(prefix="daecore-bundle-test-"))


def _make_fake_bundle(dir_path: Path, *, payload: bytes = b"fake-onnx-bytes") -> None:
    """Drop the three required files into dir_path with deterministic content."""
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "model.onnx").write_bytes(payload)
    (dir_path / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (dir_path / "config.json").write_text('{"hidden_size": 768}', encoding="utf-8")


def _make_manifest_for(bundle_dir: Path, *, name: str = "tuan-hg/test", base_model: str = "BAAI/bge-base-en-v1.5") -> lb.BundleManifest:
    return lb.build_manifest(
        bundle_dir=bundle_dir,
        name=name,
        daecore_version="0.2.0",
        base_model=base_model,
        embed_dim=768,
        lora={"r": 16, "alpha": 32},
        eval_payload={"k": 10, "this_lora_recall": 0.7, "base_model_recall": 0.6, "delta_pp": 10.0},
    )


# ----------------------------------------------------------------------
# Schema + hash + verify (pure functions)
# ----------------------------------------------------------------------


class ManifestRoundTripTests(unittest.TestCase):
    def test_write_and_read_identity(self):
        d = _mktmp()
        try:
            _make_fake_bundle(d)
            m_before = _make_manifest_for(d)
            lb.write_manifest(m_before, d)
            m_after = lb.read_manifest(d)
            self.assertEqual(m_before, m_after)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_unknown_schema_version_rejected(self):
        d = _mktmp()
        try:
            _make_fake_bundle(d)
            m = _make_manifest_for(d)
            data = m.to_json()
            data["schema_version"] = 99
            (d / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(lb.BundleManifestError):
                lb.read_manifest(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_missing_required_fields_rejected(self):
        d = _mktmp()
        try:
            (d / "manifest.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            with self.assertRaises(lb.BundleManifestError):
                lb.read_manifest(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_non_hex_sha256_rejected(self):
        d = _mktmp()
        try:
            payload = {
                "schema_version": 1,
                "daecore_version": "0.2.0",
                "name": "ns/n",
                "base_model": "BAAI/bge-base-en-v1.5",
                "embed_dim": 768,
                "sha256": {"model.onnx": "ZZ" * 32, "tokenizer.json": "a" * 64, "config.json": "b" * 64},
            }
            (d / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(lb.BundleManifestError):
                lb.read_manifest(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_path_traversal_in_sha256_key_rejected(self):
        """A hostile manifest can't coerce verify_bundle into hashing arbitrary
        files via path-like keys (`../etc/passwd`, `subdir/x`, absolute path).
        """
        d = _mktmp()
        try:
            for evil_key in (
                "../../../etc/passwd",
                "subdir/model.onnx",
                "..\\windows\\system32\\config.json",
                "/abs/model.onnx",
            ):
                payload = {
                    "schema_version": 1,
                    "daecore_version": "0.2.0",
                    "name": "ns/n",
                    "base_model": "BAAI/bge-base-en-v1.5",
                    "embed_dim": 768,
                    "sha256": {
                        evil_key: "a" * 64,
                        "model.onnx": "b" * 64,
                        "tokenizer.json": "c" * 64,
                        "config.json": "d" * 64,
                    },
                }
                (d / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(lb.BundleManifestError) as ctx:
                    lb.read_manifest(d)
                self.assertIn("plain filename", str(ctx.exception))
        finally:
            shutil.rmtree(d, ignore_errors=True)


class VerifyBundleTests(unittest.TestCase):
    def test_round_trip_passes(self):
        d = _mktmp()
        try:
            _make_fake_bundle(d)
            m = _make_manifest_for(d)
            lb.write_manifest(m, d)
            lb.verify_bundle(d)  # raises on mismatch
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_tampered_file_fails_verify(self):
        d = _mktmp()
        try:
            _make_fake_bundle(d)
            m = _make_manifest_for(d)
            lb.write_manifest(m, d)
            # Tamper with model.onnx after manifest is signed.
            (d / "model.onnx").write_bytes(b"DIFFERENT-bytes-now")
            with self.assertRaises(lb.BundleVerificationError) as ctx:
                lb.verify_bundle(d)
            self.assertIn("model.onnx", str(ctx.exception))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_missing_required_file_fails_verify(self):
        d = _mktmp()
        try:
            _make_fake_bundle(d)
            m = _make_manifest_for(d)
            lb.write_manifest(m, d)
            (d / "tokenizer.json").unlink()
            with self.assertRaises(lb.BundleVerificationError):
                lb.verify_bundle(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_optional_files_hashed_when_present(self):
        d = _mktmp()
        try:
            _make_fake_bundle(d)
            (d / "tokenizer_config.json").write_text('{"do_lower_case": true}', encoding="utf-8")
            hashes = lb.compute_bundle_hashes(d)
            self.assertIn("tokenizer_config.json", hashes)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class ParseBundleRefTests(unittest.TestCase):
    def test_canonical_form(self):
        self.assertEqual(lb.parse_bundle_ref("tuan-hg/bge-base-eng-v1"),
                         ("tuan-hg", "bge-base-eng-v1", "latest"))

    def test_with_tag(self):
        self.assertEqual(lb.parse_bundle_ref("tuan-hg/bge-base-eng-v1@v0.2.0"),
                         ("tuan-hg", "bge-base-eng-v1", "v0.2.0"))

    def test_path_traversal_rejected(self):
        with self.assertRaises(lb.BundlePullError):
            lb.parse_bundle_ref("../etc/passwd/foo")

    def test_missing_namespace_rejected(self):
        with self.assertRaises(lb.BundlePullError):
            lb.parse_bundle_ref("just-a-name")

    def test_special_chars_rejected(self):
        with self.assertRaises(lb.BundlePullError):
            lb.parse_bundle_ref("ns/name; rm -rf /")


class PullAllowListTests(unittest.TestCase):
    def setUp(self):
        # Save + clear env so a parent-shell setting doesn't taint the test.
        self._old_env = {
            k: os.environ.pop(k, None)
            for k in ("DAECORE_ALLOW_ARBITRARY_BUNDLES", "DAECORE_BUNDLE_REGISTRY_OWNER")
        }

    def tearDown(self):
        for k, v in self._old_env.items():
            if v is not None:
                os.environ[k] = v

    def test_canonical_owner_allowed(self):
        self.assertTrue(lb.is_allowed_pull("tuan-hg"))

    def test_other_owner_rejected_by_default(self):
        self.assertFalse(lb.is_allowed_pull("evil-typo-squat"))

    def test_env_opt_out_bypasses_allow_list(self):
        os.environ["DAECORE_ALLOW_ARBITRARY_BUNDLES"] = "1"
        self.assertTrue(lb.is_allowed_pull("evil-typo-squat"))

    def test_env_override_owner(self):
        os.environ["DAECORE_BUNDLE_REGISTRY_OWNER"] = "self-host"
        self.assertTrue(lb.is_allowed_pull("self-host"))
        self.assertFalse(lb.is_allowed_pull("tuan-hg"))


# ----------------------------------------------------------------------
# Lift gate
# ----------------------------------------------------------------------


def _eval_json(recall_at_10: float) -> dict:
    """Mirror the on-disk shape `evaluation.py` writes: ci_low/ci_high (not lo/hi).

    Locked against `evaluation.py:444`:
      overall[metric_name] = {"point": point, "ci_low": lo, "ci_high": hi}
    """
    return {
        "schema_version": 1,
        "metrics": {
            "overall": {
                "recall@10": {
                    "point": recall_at_10,
                    "ci_low": recall_at_10 - 0.05,
                    "ci_high": recall_at_10 + 0.05,
                }
            }
        },
    }


class LiftGateTests(unittest.TestCase):
    def test_lift_above_gate_returns_block(self):
        d = _mktmp()
        try:
            this_p = d / "this.json"
            base_p = d / "base.json"
            this_p.write_text(json.dumps(_eval_json(0.683)), encoding="utf-8")
            base_p.write_text(json.dumps(_eval_json(0.612)), encoding="utf-8")
            block = lb.assert_lift_gate(this_eval_json=this_p, base_eval_json=base_p)
            self.assertEqual(block["k"], 10)
            self.assertAlmostEqual(block["base_model_recall"], 0.612, places=4)
            self.assertAlmostEqual(block["this_lora_recall"], 0.683, places=4)
            self.assertAlmostEqual(block["delta_pp"], 7.1, places=2)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_lift_below_gate_refuses(self):
        d = _mktmp()
        try:
            this_p = d / "this.json"
            base_p = d / "base.json"
            this_p.write_text(json.dumps(_eval_json(0.620)), encoding="utf-8")
            base_p.write_text(json.dumps(_eval_json(0.612)), encoding="utf-8")
            with self.assertRaises(lb.BundleLiftGateError) as ctx:
                lb.assert_lift_gate(this_eval_json=this_p, base_eval_json=base_p)
            self.assertIn("0.80pp", str(ctx.exception))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_publish_refuses_below_gate(self):
        d = _mktmp()
        try:
            bundle = d / "bundle"
            _make_fake_bundle(bundle)
            this_p = d / "this.json"
            base_p = d / "base.json"
            this_p.write_text(json.dumps(_eval_json(0.62)), encoding="utf-8")
            base_p.write_text(json.dumps(_eval_json(0.61)), encoding="utf-8")
            with self.assertRaises(lb.BundleLiftGateError):
                lb.publish_bundle(
                    bundle_dir=bundle,
                    name="tuan-hg/test",
                    base_model="BAAI/bge-base-en-v1.5",
                    embed_dim=768,
                    this_eval_json=this_p,
                    base_eval_json=base_p,
                )
            # The bundle dir should NOT have a manifest from the failed run.
            self.assertFalse((bundle / "manifest.json").exists())
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_publish_writes_manifest_when_gate_passes(self):
        d = _mktmp()
        try:
            bundle = d / "bundle"
            _make_fake_bundle(bundle)
            this_p = d / "this.json"
            base_p = d / "base.json"
            this_p.write_text(json.dumps(_eval_json(0.683)), encoding="utf-8")
            base_p.write_text(json.dumps(_eval_json(0.612)), encoding="utf-8")
            golden = d / "golden.jsonl"
            golden.write_text('{"id":"a","question":"q","expected":[]}\n', encoding="utf-8")
            manifest, out_dir = lb.publish_bundle(
                bundle_dir=bundle,
                name="tuan-hg/test",
                base_model="BAAI/bge-base-en-v1.5",
                embed_dim=768,
                this_eval_json=this_p,
                base_eval_json=base_p,
                golden_path=golden,
                lora={"r": 16},
                training={"queries": 187},
                corpus={"url": "https://example.test/corpus.tar.gz", "license": "Apache-2.0"},
            )
            self.assertEqual(out_dir, bundle)
            self.assertEqual(manifest.eval["delta_pp"], round(7.1, 4))
            self.assertEqual(manifest.golden_set["size"], 1)
            self.assertEqual(len(manifest.golden_set["sha256"]), 64)
            # Round-trip through disk.
            on_disk = lb.read_manifest(bundle)
            self.assertEqual(manifest, on_disk)
            # And verify still passes.
            lb.verify_bundle(bundle, manifest)
        finally:
            shutil.rmtree(d, ignore_errors=True)


# ----------------------------------------------------------------------
# Pull (network mocked)
# ----------------------------------------------------------------------


@contextmanager
def _patched_urlopen(handlers: dict):
    """`handlers` is {url → bytes-or-callable-that-returns-bytes}.

    Returned context manager replaces urllib.request.urlopen with a
    fake whose response object exposes `.read()`, `.status`, `.__enter__`,
    and `.__exit__`. Any URL not in the dict raises so tests fail loud.
    """
    class _FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)
            self.status = 200

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n) if n != -1 else self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url not in handlers:
            raise AssertionError(f"unexpected URL in test: {url}")
        h = handlers[url]
        payload = h() if callable(h) else h
        return _FakeResp(payload)

    with mock.patch("urllib.request.urlopen", _fake_urlopen):
        yield


def _make_bundle_archive(tmp: Path, bundle_name: str) -> tuple[bytes, lb.BundleManifest]:
    """Build a tar.gz that pull_bundle can consume + a matching manifest."""
    src = tmp / "src" / bundle_name
    _make_fake_bundle(src)
    manifest = _make_manifest_for(src, name=f"tuan-hg/{bundle_name}")
    lb.write_manifest(manifest, src)

    archive_buf = io.BytesIO()
    with tarfile.open(fileobj=archive_buf, mode="w:gz") as tf:
        tf.add(src, arcname=bundle_name)
    return archive_buf.getvalue(), manifest


class PullBundleTests(unittest.TestCase):
    def setUp(self):
        self._old_env = {
            k: os.environ.pop(k, None)
            for k in ("DAECORE_ALLOW_ARBITRARY_BUNDLES",
                      "DAECORE_BUNDLE_REGISTRY_OWNER",
                      "DAECORE_BUNDLE_REGISTRY_REPO",
                      "DAECORE_BUNDLE_CACHE")
        }
        self.tmp = _mktmp()
        os.environ["DAECORE_BUNDLE_CACHE"] = str(self.tmp / "cache")

    def tearDown(self):
        for k, v in self._old_env.items():
            if v is not None:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_disallowed_namespace_refuses(self):
        with self.assertRaises(lb.BundlePullError) as ctx:
            lb.pull_bundle("evil-typo/bundle@latest", cache_root=self.tmp / "cache")
        self.assertIn("allow-list", str(ctx.exception))

    def test_happy_path_installs(self):
        bundle_name = "bge-base-eng-v1"
        archive_bytes, manifest = _make_bundle_archive(self.tmp, bundle_name)
        manifest_bytes = json.dumps(manifest.to_json()).encode("utf-8")

        api_url = "https://api.github.com/repos/tuan-hg/daecore/releases/tags/v0.2.0"
        manifest_url = f"https://github.com/tuan-hg/daecore/releases/download/v0.2.0/{bundle_name}.manifest.json"
        archive_url = f"https://github.com/tuan-hg/daecore/releases/download/v0.2.0/{bundle_name}.tar.gz"

        api_payload = json.dumps({
            "assets": [
                {"name": f"{bundle_name}.manifest.json", "browser_download_url": manifest_url},
                {"name": f"{bundle_name}.tar.gz", "browser_download_url": archive_url},
                {"name": "noise.txt", "browser_download_url": "https://example.test/noise.txt"},
            ]
        }).encode("utf-8")

        with _patched_urlopen({
            api_url: api_payload,
            manifest_url: manifest_bytes,
            archive_url: archive_bytes,
        }):
            dest = lb.pull_bundle(f"tuan-hg/{bundle_name}@v0.2.0", cache_root=self.tmp / "cache")
        self.assertTrue((dest / "model.onnx").is_file())
        self.assertTrue((dest / "manifest.json").is_file())
        # Verifies cleanly afterwards.
        lb.verify_bundle(dest)

    def test_tampered_archive_quarantined(self):
        """If the manifest hashes don't match what's in the tar, pull refuses to install."""
        bundle_name = "tampered"
        # Build a clean manifest first…
        archive_bytes, manifest = _make_bundle_archive(self.tmp, bundle_name)
        # …then forge a different archive with the same name but altered bytes.
        bad_src = self.tmp / "bad" / bundle_name
        _make_fake_bundle(bad_src, payload=b"TAMPERED-bytes")
        bad_buf = io.BytesIO()
        with tarfile.open(fileobj=bad_buf, mode="w:gz") as tf:
            tf.add(bad_src, arcname=bundle_name)
        bad_archive_bytes = bad_buf.getvalue()
        manifest_bytes = json.dumps(manifest.to_json()).encode("utf-8")

        api_url = "https://api.github.com/repos/tuan-hg/daecore/releases/tags/v0.2.0"
        manifest_url = f"https://github.com/tuan-hg/daecore/releases/download/v0.2.0/{bundle_name}.manifest.json"
        archive_url = f"https://github.com/tuan-hg/daecore/releases/download/v0.2.0/{bundle_name}.tar.gz"
        api_payload = json.dumps({
            "assets": [
                {"name": f"{bundle_name}.manifest.json", "browser_download_url": manifest_url},
                {"name": f"{bundle_name}.tar.gz", "browser_download_url": archive_url},
            ]
        }).encode("utf-8")

        cache = self.tmp / "cache"
        with _patched_urlopen({
            api_url: api_payload,
            manifest_url: manifest_bytes,
            archive_url: bad_archive_bytes,
        }):
            with self.assertRaises(lb.BundlePullError) as ctx:
                lb.pull_bundle(f"tuan-hg/{bundle_name}@v0.2.0", cache_root=cache)
        # Quarantine sibling exists; install path doesn't.
        rejected = cache / "tuan-hg" / bundle_name / "v0.2.0.rejected"
        self.assertTrue(rejected.is_dir())
        self.assertFalse((cache / "tuan-hg" / bundle_name / "v0.2.0").exists())
        self.assertIn("verify failed", str(ctx.exception))

    def test_missing_release_assets_raises(self):
        api_url = "https://api.github.com/repos/tuan-hg/daecore/releases/tags/v0.2.0"
        api_payload = json.dumps({"assets": [{"name": "wrong.txt", "browser_download_url": "x"}]}).encode("utf-8")
        with _patched_urlopen({api_url: api_payload}):
            with self.assertRaises(lb.BundlePullError) as ctx:
                lb.pull_bundle("tuan-hg/missing@v0.2.0", cache_root=self.tmp / "cache")
        self.assertIn("missing expected assets", str(ctx.exception))


class TarTraversalTests(unittest.TestCase):
    """`_extract_tar_gz` must reject tar members that escape the dest dir.

    Belt-and-braces: the manual prefix check + `filter='data'` (Python 3.12+)
    both stop traversal. This locks in the prefix-check path so a future
    refactor can't remove the manual guard without test failure.
    """
    def test_path_traversal_member_rejected(self):
        d = _mktmp()
        try:
            archive = d / "evil.tar.gz"
            payload = b"PWN"
            with tarfile.open(archive, "w:gz") as tf:
                info = tarfile.TarInfo(name="../escape.txt")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            extract = d / "extract"
            with self.assertRaises((lb.BundlePullError, tarfile.AbsolutePathError, ValueError)):
                lb._extract_tar_gz(archive, extract)
            # Either the extract dir was never created, OR it was created but
            # contains nothing dangerous. Critically, the parent of `extract`
            # must NOT have an `escape.txt` materialized.
            self.assertFalse((d / "escape.txt").exists())
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_absolute_path_member_rejected(self):
        d = _mktmp()
        try:
            archive = d / "evil-abs.tar.gz"
            with tarfile.open(archive, "w:gz") as tf:
                info = tarfile.TarInfo(name="/tmp/abs-escape.txt")
                info.size = 0
                tf.addfile(info, io.BytesIO(b""))
            extract = d / "extract"
            with self.assertRaises((lb.BundlePullError, tarfile.AbsolutePathError, ValueError)):
                lb._extract_tar_gz(archive, extract)
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
