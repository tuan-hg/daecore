---
title: Async job runner choice
date: 2026-02-25
---

# Async job runner choice

## Context

Delayed + scheduled job execution is required outside the request path.

## Decision

Adopt BullMQ (Redis-backed) over Sidekiq + Resque + custom solutions.

## Consequences

- Jobs are JSON-serializable and tied to Redis availability.
- Retries + backoff + repeat patterns are first-class.
