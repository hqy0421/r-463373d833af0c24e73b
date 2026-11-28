"""Effective deadline shared by nested resilient calls.

A protected call that runs inside another protected call inherits the
remaining time of the enclosing call's total deadline: its effective
deadline is the earlier of its own total budget and the inherited deadline.
Bulkhead waits, retry sleeps and the start of new attempts are all bounded
by that effective deadline, so the whole chain finishes inside the outer
budget. Independent calls see no deadline, and the context is reset when a
call returns, raises or is cancelled.
"""

from __future__ import annotations

import contextvars

# (absolute monotonic deadline, budget in seconds at call entry); (0.0, 0.0) = none
deadline_var: contextvars.ContextVar[tuple[float, float]] = contextvars.ContextVar(
    "pyresilience_deadline", default=(0.0, 0.0)
)
