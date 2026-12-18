"""Snake v18.2 integration: the controller's fatal-cell checks agree with the core
about which items are passable. Part B's core takes the lightning at every level (flow_core.SPEED_ANY_LEVEL_V18C) and
the helmet again (HELMET_TARGET_V18C); flow_items.speed_target / harmless_kinds now follow the core's lightning flag
(SPEED_FOLLOW_CORE_V18C), and the turn-now helper's turn options read the fatal view (FLOW_TURN_VIEW_V18C).
"""
import os
import sys
import unittest

os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from arena_bot import flow_core, flow_items as FI  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_core import FlowCore, grid_of  # noqa: E402
from arena_bot.model import Direction as D  # noqa: E402
import test_flow_v18a as A  # noqa: E402
from test_flow_v18b import switch  # noqa: E402

LEVEL_TICK_MS = {1: 190.0, 2: 179.0, 3: 170.0, 4: 160.0, 5: 149.5}
KINDS = ("extra10", "extra50", "triple", "shield", "shrink", "speed", "freeze", "unknown")
SNAKE = [(3, 2), (2, 2), (1, 2)]


def ctrl(tick_ms, items):
    c = A.ctrl()
    c.FLOW_ITEMS = True
    c.timing._tick = tick_ms
    c.flow_items_seen = dict(items)
    return c


class LightningPolicyFollowsTheCore(unittest.TestCase):

    def test_speed_target_at_every_tick(self):
        switch(self, flow_core, "SPEED_ANY_LEVEL_V18C", True)
        for tick in (0.19, 0.16, 0.1495 / 1.43):
            self.assertTrue(FI.speed_target(tick))
            self.assertIn("speed", FI.harmless_kinds(tick))
            self.assertIsNotNone(FI.item_value("speed", 5, None, tick))

    def test_core_flag_off_keeps_the_tick_rule(self):
        switch(self, flow_core, "SPEED_ANY_LEVEL_V18C", False)
        self.assertTrue(FI.speed_target(0.19))
        self.assertFalse(FI.speed_target(0.16))
        self.assertNotIn("speed", FI.harmless_kinds(0.16))

    def test_switch_off(self):
        switch(self, flow_core, "SPEED_ANY_LEVEL_V18C", True)
        switch(self, FI, "SPEED_FOLLOW_CORE_V18C", False)
        self.assertFalse(FI.speed_target(0.16))
        self.assertNotIn("speed", FI.harmless_kinds(0.16))


class FatalViewAgreesWithTheCore(unittest.TestCase):
    """Every item kind at every level, normal and boosted tick: an item cell the core may enter is not fatal in the
    controller's fatal view, and one the core blocks is (the snowflake, unknown sprites).  v18.3: pinned to the v18.2
    lightning rule (SPEED_GATE_V18D off); with the gate the core may block a lightning the controller still treats as
    passable, the non-fatal direction (test_flow_v18d_b.GateAgainstTheFatalView)."""

    def setUp(self):
        old = flow_core.SPEED_GATE_V18D
        flow_core.SPEED_GATE_V18D = False
        self.addCleanup(setattr, flow_core, "SPEED_GATE_V18D", old)
        switch(self, flow_core, "SPEED_NEVER_L5_V18D", False)   # v18.3 integration: the L5 ban is its own switch
        # v18.5: an extra10 left for the extra50 combo (COMBO_X50_V18G) is blocked in the core only: the non-fatal
        # direction, as a combo-skipped item always was (test_flow_v18g.ComboX50)
        switch(self, flow_core, "COMBO_X50_V18G", False)

    def _check(self):
        g = grid_of(21, 14)
        cells = [(5 + 2 * i, 8) for i in range(len(KINDS))]
        items = dict(zip(cells, KINDS))
        st = A.gs(SNAKE, food=[(18, 12)], obst=cells, heading=D.RIGHT)
        snake_set = {c[1] * g.w + c[0] for c in SNAKE}
        for level, tick in LEVEL_TICK_MS.items():
            for boosted in (False, True):
                t = tick / 1.43 if boosted else tick
                core = FlowCore()
                blocked, _grow, _shrink, _targets = core._classify(
                    g, snake_set, cells, [(18, 12)], {c: (k, 5.0) for c, k in items.items()}, 0, level, len(SNAKE))
                view = ctrl(t, items)._flow_fatal_view(st)
                for c, k in items.items():
                    self.assertEqual(c[1] * g.w + c[0] in blocked, c in view.obstacles,
                                     f"L{level} boosted={boosted} {k}: core blocked != controller fatal")

    def test_shipping_switches(self):
        self.assertTrue(flow_core.SPEED_ANY_LEVEL_V18C and flow_core.HELMET_TARGET_V18C)
        self._check()

    def test_with_the_controller_backstops_off(self):
        # the agreement comes from flow_items itself, not from part A's lightning backstops
        switch(self, Controller, "FLOW_FATAL_ITEMS_V18C", False)
        switch(self, Controller, "FLOW_PLAN_SPEED_V18C", False)
        self._check()

    def test_plan_state_frees_the_lightning_at_l4_and_boosted(self):
        st = A.gs(SNAKE, obst=[(10, 8), (12, 8)], heading=D.RIGHT)
        items = {(10, 8): "speed", (12, 8): "shield"}
        switch(self, Controller, "FLOW_PLAN_SPEED_V18C", False)
        for t in (160.0, 104.5):
            obs = ctrl(t, items)._flow_plan_state(st, items, 10.0).obstacles
            self.assertNotIn((10, 8), obs)
            self.assertNotIn((12, 8), obs)


class TurnOptionsReadTheFatalView(unittest.TestCase):
    """The head at the right wall: up is an item cell, down a bar. On the raw state (frozen frames dead-reckon from
    _flow_last_good, the raw state) the item read as a wall, so the turn-now helper found no turn."""

    S = [(20, 5), (19, 5), (18, 5), (17, 5)]

    def _last(self, kind):
        c = ctrl(160.0, {(20, 4): kind})
        st = A.gs(self.S, obst=[(20, 4), (20, 6), (19, 6)], heading=D.RIGHT)
        c.state = st
        return c._flow_last_turn(st), c._flow_frozen_turn(st, st)

    def test_lightning_and_helmet_cells_are_free_turns(self):
        for kind in ("speed", "shield", "extra50", "triple"):
            self.assertEqual(self._last(kind), (D.UP, D.UP), kind)

    def test_snowflake_stays_a_wall(self):
        self.assertEqual(self._last("freeze"), (None, None))

    def test_switch_off(self):
        switch(self, Controller, "FLOW_TURN_VIEW_V18C", False)
        self.assertEqual(self._last("speed")[0], None)       # v18.2-A: no turn, the item read as a wall
        self.assertEqual(self._last("shield")[0], None)


if __name__ == "__main__":
    unittest.main()
