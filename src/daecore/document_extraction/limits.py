"""Fixed bounds for deterministic native-document extraction."""
from __future__ import annotations

TEXT_BYTES = 8 * 1024 * 1024
RESULT_BYTES = 16 * 1024 * 1024
WORKER_BYTES = 512 * 1024 * 1024
WORKER_SECONDS = 30.0
PDF_PAGES = 2000
PPTX_SLIDES = 1000
ZIP_BYTES = 128 * 1024 * 1024
XML_BYTES = 8 * 1024 * 1024
PACKAGE_PARTS = 4096
XML_NODES = 250_000
NESTING = 64


class ExtractionRefused(ValueError):
    """A readable input has an unsupported or malformed representation."""

    def __init__(self, reason: str, disposition: str = 'unsupported'):
        super().__init__(reason)
        self.reason = reason
        self.disposition = disposition


class ExtractionLimit(RuntimeError):
    """An incomplete extraction cannot replace published content."""
