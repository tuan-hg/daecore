"""Inspect the same captured bytes a prose reader will use for its facts."""
from daecore.document_formats import TEXT_HEAD_BYTES, text_format_refusal
from daecore.documents.ranges import DocumentText
from daecore.text_decoding import decode_text


def inspect_text(raw: bytes) -> tuple[DocumentText, str | None]:
    document = DocumentText.from_bytes(raw)
    # Only the captured prefix participates in the media check. Its last
    # character may straddle the byte boundary, especially in marked text.
    head = document.text if len(raw) <= TEXT_HEAD_BYTES else decode_text(raw[:TEXT_HEAD_BYTES], final=False).text
    return document, text_format_refusal(head)
