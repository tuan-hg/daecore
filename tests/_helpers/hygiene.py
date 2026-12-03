"""A small measured document for testing the review of an authored index."""
from daecore.documents.hygiene import HygieneEvidence
from daecore.documents.outline import outline_document
from daecore.storage.index.document_writers import IndexedDocument


def measured_markdown(workspace, path, result):
    return IndexedDocument(workspace_id=workspace, source_path=path, corpus_state='live',
                           input_sha256=result.document.input_digest.hex(),
                           outline=outline_document(result.document.text, markdown=True),
                           hygiene=HygieneEvidence.from_reader(result))
