---
title: Use Redis cluster mode
date: 2026-02-10
---

# Use Redis cluster mode

## Context

Single-primary Redis hits CPU saturation around 80K ops/sec; the system is
approaching that ceiling.

## Decision

Move to Redis cluster (3 primaries, 3 replicas) for horizontal scale.

## Consequences

- Multi-key transactions require keys to hash-slot to the same node.
- Application code must handle `MOVED` redirects.
