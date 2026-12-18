"""A fast decision clock for FlowCore tests.

FlowCore's search has wall-clock safety nets (``CoreParams.rerun_budget_ms``, ``rebuild_max_ms``,
``recheck_max_ms``, ``pair_max_ms``): once a decision has used that long, it skips further reruns, rebuilds,
re-checks and pair searches and keeps what it has. On a shared CI runner a decision can take two to four times as
long as on a desktop, so the same test reaches a different route. The tests check the search logic, not the
runner's speed: with :func:`pin_fast_clock` the decision clock reads 0 ms, as on a fast machine.
"""
from __future__ import annotations

from arena_bot import flow_core

_saved: list = []


def pin_fast_clock() -> None:
    _saved.append(flow_core.FlowCore.__dict__["_used_ms"])
    flow_core.FlowCore._used_ms = lambda self: 0.0


def unpin_fast_clock() -> None:
    if _saved:
        flow_core.FlowCore._used_ms = _saved.pop()
