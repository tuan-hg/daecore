"""Role-specific input geometry over one managed FastEmbed session."""
from __future__ import annotations

from fastembed.text.custom_text_embedding import CustomTextEmbedding
from tokenizers import Tokenizer

from daecore.inference.model.registry import EmbedModelSpec


class _RoleEncoder(CustomTextEmbedding):
    def __init__(self, spec: EmbedModelSpec, **kwargs):
        super().__init__(spec.model_id, **kwargs)
        self.input_spec = spec
        # The passage tokenizer retains the constructor/padding controls used
        # by admission and DirectML. Queries own a separate fixed tokenizer;
        # concurrent calls never swap or resize a session's tokenizer.
        self.tokenizer.enable_truncation(max_length=spec.max_seq_len)
        self._query_tokenizer = Tokenizer.from_str(self.tokenizer.to_str())
        self._query_tokenizer.enable_truncation(max_length=spec.query_max_seq_len or spec.max_seq_len)

    def tokenize(self, documents, *, input_role='passage', **kwargs):
        if input_role == 'passage':
            tokenizer, prefix = self.tokenizer, self.input_spec.document_prefix
        elif input_role == 'query':
            tokenizer, prefix = self._query_tokenizer, self.input_spec.query_prefix
        else:
            raise ValueError('embedding input_role must be passage or query')
        # Prefix and special tokens are inside the role's total envelope.
        return tokenizer.encode_batch([prefix + text for text in documents])


class ManagedTextEmbedding:
    """One session, explicit query/passage inputs, and bounded caller batches.

    Registration and bundle verification belong to the factory. This object
    owns input roles and delegates inference/pooling to the same FastEmbed
    encoder qualified by the release. Nested model workers are not used.
    """

    def __init__(self, spec: EmbedModelSpec, *, providers, threads, specific_model_path):
        self.model = _RoleEncoder(
            spec, providers=providers, threads=threads, specific_model_path=specific_model_path,
        )
        self.input_spec = spec

    def embed(self, texts, batch_size=64, parallel=None, *, input_role='passage'):
        if parallel is not None:
            raise ValueError('managed embedding does not use nested model workers')
        if input_role not in ('passage', 'query'):
            raise ValueError('embedding input_role must be passage or query')
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('embedding batch size must be positive')
        yield from self.model.embed(texts, batch_size=batch_size, parallel=None, input_role=input_role)
