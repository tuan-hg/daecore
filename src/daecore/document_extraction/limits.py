"""Fixed bounds for deterministic document extraction."""
from __future__ import annotations

RESULT_BYTES = 16 * 1024 * 1024
WORKER_BYTES = 512 * 1024 * 1024
WORKER_SECONDS = 30.0
STARTUP_SECONDS = WORKER_SECONDS
LOOPBACK_CONNECT_SECONDS = 2.0
DOCUMENTS_PER_WORKER = 32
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


def limit_posix_memory():
    import resource
    import sys

    limit = WORKER_BYTES
    if sys.platform == 'darwin':
        import psutil

        # Darwin's shared libraries already map more than the cap. Bound additional mappings there.
        # If the reported size understates those mappings, setrlimit refuses it and the decoder
        # stops before ready. It never continues without the memory bound.
        limit += psutil.Process().memory_info().vms
    _lower(resource, resource.RLIMIT_AS, limit)
    _lower(resource, resource.RLIMIT_FSIZE, RESULT_BYTES)


def _lower(resource, kind, limit):
    """Bring both values down to ``limit``. A stricter inherited value stays, since raising a hard limit is refused."""
    soft, hard = resource.getrlimit(kind)
    hard = limit if hard == resource.RLIM_INFINITY else min(hard, limit)
    soft = hard if soft == resource.RLIM_INFINITY else min(soft, hard)
    resource.setrlimit(kind, (soft, hard))
