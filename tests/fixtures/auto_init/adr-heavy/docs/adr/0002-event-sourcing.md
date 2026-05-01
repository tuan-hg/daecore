---
title: Adopt event sourcing for ledger
date: 2026-02-04
status: accepted
---

# Adopt event sourcing for ledger

## Context

The ledger is the source of truth for monetary state; mutations need a
durable, auditable trail.

## Decision

All ledger writes go through an append-only event store; read models
project from the stream.

## Consequences

- Replay is the canonical recovery path.
- Schema evolution requires versioned event upcasters.
