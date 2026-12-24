"""What the release's reranker is: its files, the graph each device runs, and the identities its scores belong to."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from daecore.inference import vulkan_scorer
from daecore.inference.batch_geometry import RealizationGeometry
from daecore.inference.hardware import (
    CUDA_RUNTIME_REQUIREMENT,
    ONNX_RUNTIME_BASE_REQUIREMENT,
    WEBGPU_RUNTIME_REQUIREMENT,
)
from daecore.inference.model.assets import ArtifactFile, ManagedBundle
from daecore.inference.sequence_budget import (
    MODERNBERT_CONTENT_TOKENIZER_SHA256,
    MODERNBERT_PAIR_TEMPLATE_SHA256,
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    PRODUCTION_RERANK_SEQUENCE_PROFILE,
    RerankSequenceProfile,
    rerank_contract_identity,
)
from daecore.model_ids import RERANKER_MODEL_ID


def _identity_with_sha256(material: dict[str, object]) -> dict[str, object]:
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {**material, "sha256": hashlib.sha256(encoded).hexdigest()}


@dataclass(frozen=True)
class RerankRealization:
    """One qualified graph and execution policy within a shared model bundle."""

    onnx_file: str
    precision: str
    required_provider: str
    runtime_requirement: str
    geometry: RealizationGeometry
    include_cpu_control_provider: bool = False
    plugin_requirement: str = ""
    # Historical qualification input retained only in the published identity.
    # Admission and batch planning use measured capacity, never this value.
    qualified_session_bytes: int | None = None
    # A WebGPU provider has distinct native backends. The existing Vulkan
    # identity predates this discriminator and must retain its calibration.
    backend: str | None = None
    pad_multiple_of_four: bool = False
    # The graph in this package that serves in place of ``onnx_file``, whose
    # weights it reads. Its scores differ, so it is part of the identity.
    packaged_graph_sha256: str | None = None

    @property
    def local_onnx_file(self) -> str:
        return Path(self.onnx_file).name

    @property
    def realization(self) -> str:
        """Short realization key for status output, e.g. ``cuda-fp16``."""
        provider = self.backend or {
            "CUDAExecutionProvider": "cuda",
            "WebGpuExecutionProvider": "vulkan",
            "CPUExecutionProvider": "cpu",
        }.get(self.required_provider, self.required_provider.lower())
        return f"{provider}-{self.precision}"


@dataclass(frozen=True)
class RerankBundleSpec:
    """One immutable artifact set shared by its qualified execution policies.

    Graphs may differ by provider while sharing weights, tokenizer, staging,
    and cache ownership. Passage geometry is independent of graph selection.
    """

    bundle_id: str
    hf_repo: str
    revision: str
    realizations: tuple[RerankRealization, ...]
    artifacts: tuple[ArtifactFile, ...] = ()
    max_seq_len: int = 512
    sequence_profile: RerankSequenceProfile | None = None
    content_tokenizer_sha256: str | None = None
    pair_template_sha256: str | None = None

    def __post_init__(self) -> None:
        providers = [(item.required_provider, item.backend) for item in self.realizations]
        if not providers or len(set(providers)) != len(providers):
            raise ValueError("reranker requires one realization per supported provider/backend")

    def managed_bundle(self) -> ManagedBundle:
        if not self.artifacts:
            raise ValueError(
                f"reranker bundle {self.bundle_id} has no registered artifact manifest"
            )
        return ManagedBundle(
            bundle=self.bundle_id.removeprefix("daecore/"),
            hf_repo=self.hf_repo,
            revision=self.revision,
            artifacts=self.artifacts,
        )

    def serving_identity(self, realization: RerankRealization) -> dict[str, object]:
        if realization not in self.realizations:
            raise ValueError("reranker realization does not belong to this bundle")
        artifact = next(
            (item for item in self.artifacts if item.local_path == realization.local_onnx_file),
            None,
        )
        if artifact is None:
            raise ValueError("reranker graph is absent from the registered manifest")
        return _identity_with_sha256(
            {
                "schema": "daecore.rerank-serving-realization.v2",
                "artifact_sha256": artifact.source_sha256,
                "include_cpu_control_provider": realization.include_cpu_control_provider,
                "batch_geometry": {
                    **asdict(realization.geometry),
                    # The v2 qualification record included these memory inputs.
                    # They bind its score mapping, not current admission policy.
                    **({'session_bytes': realization.qualified_session_bytes,
                        'headroom_fraction': 0.10,
                        'headroom_floor_bytes': 512 << 20}
                       if realization.qualified_session_bytes is not None else {}),
                },
                "onnx_file": realization.onnx_file,
                "precision": realization.precision,
                "required_provider": realization.required_provider,
                "runtime_requirement": realization.runtime_requirement,
                **({"plugin_requirement": realization.plugin_requirement}
                   if realization.plugin_requirement else {}),
                **({'backend': realization.backend} if realization.backend else {}),
                **({'sequence_padding': 'avoid-multiple-of-four'} if realization.pad_multiple_of_four else {}),
                **({'packaged_graph_sha256': realization.packaged_graph_sha256}
                   if realization.packaged_graph_sha256 else {}),
            }
        )

    def ranking_contract_identity(self) -> dict[str, object] | None:
        if self.sequence_profile is None:
            return None
        if not self.content_tokenizer_sha256 or not self.pair_template_sha256:
            raise ValueError("registered reranker sequence profile is incomplete")
        return rerank_contract_identity(
            profile=self.sequence_profile,
            reranker_model=self.hf_repo,
            reranker_revision=self.revision,
            content_tokenizer_sha256=str(self.content_tokenizer_sha256),
            pair_template_sha256=str(self.pair_template_sha256),
        )

    def passage_geometry_identity(self) -> dict[str, object] | None:
        """Return only the reranker fields that can change stored passages."""

        if self.sequence_profile is None:
            return None
        if not self.content_tokenizer_sha256:
            raise ValueError("registered reranker passage geometry is incomplete")
        return _identity_with_sha256(
            {
                "schema": "daecore.rerank-passage-geometry.v1",
                "content_tokenizer_sha256": self.content_tokenizer_sha256,
                "passage_total_tokens": self.sequence_profile.passage_total_tokens,
                "single_template_tokens": self.sequence_profile.single_template_tokens,
            }
        )


RERANK_BUNDLE_SPECS: dict[str, RerankBundleSpec] = {
    RERANKER_MODEL_ID: RerankBundleSpec(
        bundle_id=RERANKER_MODEL_ID,
        hf_repo="Daecore/ettin-150m-memory-reranker-ft-v1",
        revision="f037e4840872b0cc83ce995e14b7fec52d3c4dde",
        realizations=(RerankRealization(
            onnx_file="model.onnx",
            precision="fp16",
            required_provider="CUDAExecutionProvider",
            include_cpu_control_provider=True,
            runtime_requirement=CUDA_RUNTIME_REQUIREMENT,
            qualified_session_bytes=768 << 20,
            geometry=RealizationGeometry(
                max_tokens=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS, floor_rows=1, max_rows=16,
                bytes_per_row_token=256 << 10,
                reference_ms_per_row=47,
            ),
        ), RerankRealization(
            onnx_file="model.vulkan.onnx",
            precision="fp32",
            required_provider="WebGpuExecutionProvider",
            include_cpu_control_provider=True,
            runtime_requirement=ONNX_RUNTIME_BASE_REQUIREMENT,
            plugin_requirement=WEBGPU_RUNTIME_REQUIREMENT,
            qualified_session_bytes=1024 << 20,
            packaged_graph_sha256=vulkan_scorer.GRAPH_SHA256,
            geometry=RealizationGeometry(
                max_tokens=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS, floor_rows=1, max_rows=4,
                bytes_per_row_token=512 << 10,
                reference_ms_per_row=200,
            ),
        ), RerankRealization(
            onnx_file="model.vulkan.onnx",
            precision="fp32",
            required_provider="WebGpuExecutionProvider",
            backend="metal",
            pad_multiple_of_four=True,
            include_cpu_control_provider=True,
            runtime_requirement=ONNX_RUNTIME_BASE_REQUIREMENT,
            plugin_requirement=WEBGPU_RUNTIME_REQUIREMENT,
            geometry=RealizationGeometry(
                max_tokens=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS, floor_rows=1, max_rows=1,
                bytes_per_row_token=512 << 10,
                reference_ms_per_row=200,
            ),
        ), RerankRealization(
            # The bundle's FP32 graph and shared weights on the CPU itself. One
            # passage at a time is faster and uses less memory than a group,
            # with identical scores. Its relevance mapping binds these exact
            # values (1043.0 stays a float).
            onnx_file="model.vulkan.onnx",
            precision="fp32",
            required_provider="CPUExecutionProvider",
            runtime_requirement=ONNX_RUNTIME_BASE_REQUIREMENT,
            geometry=RealizationGeometry(
                max_tokens=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS, floor_rows=1, max_rows=1,
                bytes_per_row_token=384 << 10,
                reference_ms_per_row=1043.0,
            ),
        )),
        artifacts=(
            ArtifactFile(
                'model.onnx', 'model.onnx',
                '7df4a3b3cd89d216c016abd7d169f0fd215e9f79c06a2ffed57bac1abf556073', 2231565,
            ),
            ArtifactFile(
                'model.onnx.data', 'model.onnx.data',
                '78ddab681c2f506d62bbcd475fec5c10c62d867ed60d97a0170828efaff5bdde', 299270144,
            ),
            ArtifactFile(
                'model.vulkan.onnx', 'model.vulkan.onnx',
                'cf27725a15982be3a0c329aec48486e5e048de5b4d3028f0cf88915eafa79b40', 2243288,
            ),
            ArtifactFile(
                'serving.vulkan.json', 'serving.vulkan.json',
                '908e092f9c2197fe1028ece2aa8aa142dc088528dacc7237b25c81bfdd44a837', 946,
            ),
            ArtifactFile(
                'config.json', 'config.json',
                'a897acffc99f97238bb5bc0e1bccd6b7fe8fdfebe1450d4db3a9ab026cce6795', 2020,
            ),
            ArtifactFile(
                'serving.json', 'serving.json',
                '381c2fba69bd65cd1e90eac10b4048f1bcaac35f77bac358709194e05432f742', 704,
            ),
            ArtifactFile(
                'tokenizer.json', 'tokenizer.json',
                '6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30', 3583228,
            ),
            ArtifactFile(
                'tokenizer_config.json', 'tokenizer_config.json',
                '49f7e9eb9f8224fb11a34784684bfff2dd896f5f7941be3b56f5be54b194685d', 488,
            ),
            ArtifactFile(
                'vulkan-derivation.json', 'vulkan-derivation.json',
                'e3b08005807fb6b9974d327fa8db1d90df317109879762be55397d8a4c42baa3', 972,
            ),
        ),
        max_seq_len=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
        sequence_profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
        content_tokenizer_sha256=MODERNBERT_CONTENT_TOKENIZER_SHA256,
        pair_template_sha256=MODERNBERT_PAIR_TEMPLATE_SHA256,
    ),
}


__all__ = ["RERANK_BUNDLE_SPECS", "RerankBundleSpec", "RerankRealization"]
