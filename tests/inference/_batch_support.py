"""Known fast holds for tests whose subject is the independent memory ceiling."""


def warm_background_holds(plan):
    """Give every length measured time headroom so memory/OOM decides the batch."""
    for tokens in range(1, plan.geometry.max_tokens + 1):
        plan.observe_hold(plan.geometry.max_rows, tokens, .001)
    return plan
