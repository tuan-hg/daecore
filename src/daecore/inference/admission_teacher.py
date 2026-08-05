"""Deterministic input geometry for the semantic admission teacher."""
from __future__ import annotations

ADMISSION_TEACHER_GEOMETRY = (
    "full-sample-head-half-middle-quarter-late-quarter-roundtrip-v2"
)
ADMISSION_TEACHER_BATCH_SIZE = 1


class AdmissionTeacherEmbedder:
    def __init__(
        self,
        inner,
        *,
        tokenizer,
        max_tokens: int,
        separator_text: str = "\n[...]\n",
    ) -> None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 4:
            raise ValueError("admission teacher token budget must be at least four")
        self._inner = inner
        self._tokenizer = tokenizer
        self._max_tokens = max_tokens
        self._separator_text = separator_text

    @staticmethod
    def _ids(encoding) -> list[int]:
        values = getattr(encoding, "ids", encoding)
        return [int(value) for value in values]

    def _special_token_count(self) -> int:
        counter = getattr(self._tokenizer, "num_special_tokens_to_add", None)
        if callable(counter):
            return int(counter(False))
        with_special = self._ids(self._tokenizer.encode("", add_special_tokens=True))
        without_special = self._ids(self._tokenizer.encode("", add_special_tokens=False))
        return max(0, len(with_special) - len(without_special))

    @property
    def effective_batch_size(self) -> int:
        """The qualified teacher scores each sample independently."""

        return ADMISSION_TEACHER_BATCH_SIZE

    @staticmethod
    def _select_regions(
        content_ids: list[int],
        separator_ids: list[int],
        payload_budget: int,
    ) -> list[int]:
        if payload_budget <= 0:
            return []
        head_count = (payload_budget + 1) // 2
        remaining = payload_budget - head_count
        middle_count = remaining // 2
        tail_count = remaining - middle_count
        middle_start = max(0, (len(content_ids) - middle_count) // 2)

        selected = list(content_ids[:head_count])
        if middle_count:
            selected.extend(separator_ids)
            selected.extend(content_ids[middle_start:middle_start + middle_count])
        if tail_count:
            selected.extend(separator_ids)
            selected.extend(content_ids[-tail_count:])
        return selected

    def _prepare(self, text: str) -> str:
        content_ids = self._ids(
            self._tokenizer.encode(text, add_special_tokens=False)
        )
        content_budget = self._max_tokens - self._special_token_count()
        if content_budget < 1:
            raise RuntimeError("admission teacher has no content-token budget")
        if len(content_ids) <= content_budget:
            return text

        separator_ids = self._ids(
            self._tokenizer.encode(
                self._separator_text,
                add_special_tokens=False,
            )
        )
        payload_budget = content_budget - 2 * len(separator_ids)
        if payload_budget < 3:
            separator_ids = []
            payload_budget = content_budget

        # Tokenizer decode -> encode is not guaranteed to preserve length.
        # Shrink the selected payload until the exact text handed to the model
        # re-encodes within the registered total-token envelope.
        while payload_budget >= 0:
            selected = self._select_regions(
                content_ids,
                separator_ids,
                payload_budget,
            )
            prepared = str(
                self._tokenizer.decode(selected, skip_special_tokens=True)
            )
            prepared_tokens = len(self._ids(self._tokenizer.encode(
                prepared,
                add_special_tokens=True,
            )))
            if prepared_tokens <= self._max_tokens:
                return prepared
            if payload_budget == 0:
                break
            scaled = (payload_budget * self._max_tokens) // prepared_tokens
            payload_budget = min(payload_budget - 1, max(0, scaled))
        raise RuntimeError("admission teacher could not satisfy its token budget")

    def embed(self, texts, batch_size: int = 1, parallel=None):
        prepared = [self._prepare(str(text)) for text in texts]
        yield from self._inner.embed(
            prepared,
            batch_size=ADMISSION_TEACHER_BATCH_SIZE,
            parallel=parallel,
        )

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


__all__ = [
    "ADMISSION_TEACHER_BATCH_SIZE",
    "ADMISSION_TEACHER_GEOMETRY",
    "AdmissionTeacherEmbedder",
]
