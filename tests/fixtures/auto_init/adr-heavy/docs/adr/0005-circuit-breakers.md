---
title: Circuit breakers on outbound HTTP
date: 2026-03-19
status: accepted
---

# Circuit breakers on outbound HTTP

## Context

Outbound calls to vendor APIs occasionally hang for minutes when the
vendor degrades. Hung calls back up worker threads.

## Decision

Wrap every outbound HTTP client in a circuit breaker (closed → open →
half-open) with per-vendor budgets.

## Consequences

- One new dependency: `opossum` for Node-side, `pybreaker` for Python.
- Dashboards need new gauges: `cb_open_count`, `cb_half_open_probes`.
