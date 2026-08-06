from __future__ import annotations

from unittest import mock

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from daecore.inference import lora_reranker as reranker
from daecore.inference.sequence_budget import (
    RerankSequenceProfile,
    tokenizer_identity_fingerprints,
)


def test_registered_reranker_can_stage_only_its_tokenizer(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source-tokenizer.json"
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
    tokenizer.save(str(source))
    content_sha256, template_sha256 = tokenizer_identity_fingerprints(source)
    model_id = "daecore/tokenizer-only-test"
    spec = reranker.RerankBundleSpec(
        bundle_id=model_id,
        hf_repo="example/tokenizer-only-test",
        onnx_file="onnx/model.onnx",
        revision="1" * 40,
        sequence_profile=RerankSequenceProfile(
            passage_total_tokens=512,
            query_content_tokens=64,
            single_template_tokens=2,
            pair_template_tokens=3,
            query_overflow_action="bypass",
        ),
        content_tokenizer_sha256=content_sha256,
        pair_template_sha256=template_sha256,
    )
    destination = tmp_path / "bundle"
    monkeypatch.setitem(reranker.RERANK_BUNDLE_SPECS, model_id, spec)
    monkeypatch.setattr(
        reranker,
        "_bundle_dir_for_model_id",
        lambda _model_id: destination,
    )

    with mock.patch("huggingface_hub.hf_hub_download", return_value=str(source)) as download:
        staged = reranker.stage_reranker_tokenizer(model_id)
        repeated = reranker.stage_reranker_tokenizer(model_id)

    assert staged == destination / "tokenizer.json"
    assert repeated == staged
    assert staged.read_bytes() == source.read_bytes()
    assert not (destination / ".staged-ok").exists()
    download.assert_called_once()
