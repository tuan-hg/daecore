---
title: Billing runbooks
---

# Billing runbooks

## Stuck dunning

When dunning escalations stall, check the queue depth and the
`Stripe.Invoice.payment_failed` webhook backlog.

## Failed renewal

`subscription_state=past_due` for >7 days triggers grace expiry.
