---
title: Blue/green deploy strategy
date: 2026-03-02
status: accepted
---

# Blue/green deploy strategy

## Context

Rolling deploys couple the deploy lifecycle to the warm-up of new
instances. Long warm-ups stretch the deploy window.

## Decision

Blue/green: full new fleet warmed before traffic switch.

## Consequences

- Doubled steady-state instance count during cutover (~5 min).
- Rollback is one config change, not a redeploy.
