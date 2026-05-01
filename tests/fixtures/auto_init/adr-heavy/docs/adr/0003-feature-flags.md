---
title: Centralize feature flags via LaunchDarkly
date: 2026-02-18
status: superseded
---

# Centralize feature flags via LaunchDarkly

## Context

Feature flags were scattered across env vars, config tables, and
hardcoded constants.

## Decision

LaunchDarkly is the single source of truth for runtime toggles.

## Consequences

- Flags ship with metadata: owner, expiry, kill-switch level.
- Old env-var flags get a 30-day deprecation window.
