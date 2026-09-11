"""Shared fixtures for reranker bundle-staging tests.

Fixture specs register digests computed from the fixture bytes, so the
registered identities match by construction (or deliberately do not, once a
test replaces one). `_ModelHome` isolates DAECORE_HOME per test without
leaking the models-home overrides between tests.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from unittest import mock

_REV = "0123abcd" * 5

_COMPANIONS = ("tokenizer.json", "config.json", "tokenizer_config.json",
               "special_tokens_map.json")


def _content(filename: str) -> bytes:
    return f"content-of-{filename}".encode()


def _fixture_realization(onnx_file: str = "onnx/model_int8.onnx", **overrides):
    from daecore.inference.batch_geometry import RealizationGeometry
    from daecore.inference.lora_reranker import RerankRealization

    return RerankRealization(**{
        "onnx_file": onnx_file,
        "precision": "int8",
        "required_provider": "CPUExecutionProvider",
        "runtime_requirement": "onnxruntime==1.24.4",
        "geometry": RealizationGeometry(
            max_tokens=512, floor_rows=1, max_rows=8,
            session_bytes=64 << 20, bytes_per_row_token=64 << 10,
            reference_ms_per_row=100,
        ),
        **overrides,
    })


def _fixture_spec(*, onnx_file: str = "onnx/model_int8.onnx", **overrides):
    from daecore.inference import lora_reranker as L
    from daecore.inference.model import assets as ma

    sources = (onnx_file, *_COMPANIONS)

    def artifact(source: str) -> ma.ArtifactFile:
        data = _content(source)
        return ma.ArtifactFile(
            source, Path(source).name,
            hashlib.sha256(data).hexdigest(), len(data),
        )

    return L.RerankBundleSpec(
        bundle_id="daecore/test-rr", hf_repo="org/test-rr",
        realizations=(_fixture_realization(onnx_file),), revision=_REV,
        artifacts=tuple(artifact(source) for source in sources),
        **overrides,
    )


class _ModelHome:
    def __enter__(self):
        # ignore_cleanup_errors: the profile side-channel may hold
        # `<home>/profile.log` open past the test on Windows.
        self._td = tempfile.TemporaryDirectory(
            prefix="rr-home-", ignore_cleanup_errors=True,
        )
        self._patch = mock.patch.dict(
            "os.environ", {"DAECORE_HOME": self._td.name}, clear=False,
        )
        self._patch.start()
        os.environ.pop("DAECORE_MODELS_HOME", None)
        os.environ.pop("DAECORE_MODELS_READ_ONLY", None)
        return Path(self._td.name)

    def __exit__(self, *exc):
        self._patch.stop()
        self._td.cleanup()
        return False


def build_pair_tokenizer(path: Path) -> Path:
    """Save a minimal WordLevel tokenizer with a CLS/SEP pair template."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    tokenizer = Tokenizer(
        WordLevel(
            vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tokenizer.save(str(path))
    return path


def copy_download(source: Path):
    """A `hf_hub_download` stub that copies one fixture file into local_dir."""
    import shutil

    def download(_repo, filename, *, local_dir=None, **_kw):
        target = Path(local_dir) / Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return str(target)

    return download
