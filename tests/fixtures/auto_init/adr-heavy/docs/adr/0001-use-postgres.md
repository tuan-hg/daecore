---
title: Use PostgreSQL for primary store
date: 2026-01-15
status: accepted
---

# Use PostgreSQL for primary store

## Context

A relational store is required for strong consistency guarantees, JSONB for
semi-structured payloads, and mature replication.

## Decision

Adopt PostgreSQL 17 as the canonical primary database.

## Consequences

- Operational expertise required: backups, vacuum, replication.
- pg_stat_statements becomes the canonical query-perf source.
