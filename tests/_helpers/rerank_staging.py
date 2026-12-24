"""Shared fixtures for reranker bundle-staging tests.

Fixture specs register digests computed from the fixture bytes, so the
registered identities match by construction (or deliberately do not, once a
test replaces one). `_ModelHome` isolates DAECORE_HOME per test without
leaking the models-home overrides between tests.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import tempfile
from pathlib import Path
from unittest import mock

import pytest

_REV = "0123abcd" * 5

_COMPANIONS = ("tokenizer.json", "config.json", "tokenizer_config.json",
               "special_tokens_map.json")


def _content(filename: str) -> bytes:
    return f"content-of-{filename}".encode()


def _fixture_realization(onnx_file: str = "onnx/model_int8.onnx", **overrides):
    from daecore.inference.hardware import ONNX_RUNTIME_BASE_REQUIREMENT
    from daecore.inference.model.registry import RealizationGeometry
    from daecore.inference.roles.reranker_bundle import RerankRealization

    return RerankRealization(**{
        "onnx_file": onnx_file,
        "precision": "int8",
        "required_provider": "CPUExecutionProvider",
        "runtime_requirement": ONNX_RUNTIME_BASE_REQUIREMENT,
        "geometry": RealizationGeometry(
            max_tokens=512, floor_rows=1, max_rows=8, bytes_per_row_token=64 << 10,
            reference_ms_per_row=100,
        ),
        **overrides,
    })


def _fixture_spec(*, onnx_file: str = "onnx/model_int8.onnx", **overrides):
    from daecore.inference.model import assets
    from daecore.inference.roles import lora_reranker as L

    sources = (onnx_file, *_COMPANIONS)

    def artifact(source: str) -> assets.ArtifactFile:
        data = _content(source)
        return assets.ArtifactFile(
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
        self._td = tempfile.TemporaryDirectory(
            prefix="rr-home-",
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


_INSTALLED_MODEL = Path(".daecore/models/managed/ettin-150m-memory-reranker-ft-v1")
_RELEASE_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "fixtures/model_records/packaging/ettin-150m-memory-reranker-ft-v1/cuda-vulkan"
    / "publication-manifest.json"
)


def _account_home() -> Path:
    """The account's own home, which the suite's sandboxed HOME and USERPROFILE hide.

    Only read here, to find the operator's installed model; its hash is checked below.
    """
    if os.name == "nt":
        found = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x28, None, 0, found):  # CSIDL_PROFILE
            pytest.skip("the Windows profile folder is unavailable")
        return Path(found.value)
    import pwd

    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def registered_tokenizer_path() -> Path:
    """The published tokenizer from installed models; a clean machine skips."""
    release = json.loads(_RELEASE_MANIFEST.read_text(encoding="utf-8"))
    expected = release["files"]["tokenizer.json"]["sha256"]
    for path in sorted((_account_home() / _INSTALLED_MODEL).glob("*/tokenizer.json")):
        if hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            return path
    pytest.skip("published Ettin tokenizer is not installed on this machine")


def registered_reranker_envelope():
    from daecore.inference.roles import lora_reranker as reranker_module
    from daecore.inference.sequence_budget import PRODUCTION_RERANK_SEQUENCE_PROFILE

    tokenizers = pytest.importorskip("tokenizers")
    tokenizer_path = registered_tokenizer_path()
    instance = reranker_module.LoraOnnxReranker.__new__(
        reranker_module.LoraOnnxReranker
    )
    instance.tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    instance.tokenizer.no_padding()
    instance.tokenizer.no_truncation()
    instance.sequence_profile = PRODUCTION_RERANK_SEQUENCE_PROFILE
    return instance
