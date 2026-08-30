"""Read-only typed observation snapshots for operator reports."""

from daecore.reports.snapshots import (
    MEMORY_REPORT_SCHEMA_VERSION,
    SOURCES_REPORT_SCHEMA_VERSION,
    STATS_REPORT_SCHEMA_VERSION,
    TELEMETRY_REPORT_SCHEMA_VERSION,
    ReportError,
    build_memory_snapshot,
    build_sources_snapshot,
    build_stats_snapshot,
    build_telemetry_snapshot,
)

__all__ = [
    'MEMORY_REPORT_SCHEMA_VERSION',
    'SOURCES_REPORT_SCHEMA_VERSION',
    'STATS_REPORT_SCHEMA_VERSION',
    'TELEMETRY_REPORT_SCHEMA_VERSION',
    'ReportError',
    'build_memory_snapshot',
    'build_sources_snapshot',
    'build_stats_snapshot',
    'build_telemetry_snapshot',
]
