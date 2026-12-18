"""Snake v12: chained S keys (the second turn of a left-down-left), and a length estimate that keeps the planner
from running on a body shorter than the real one. Each test fails with its change switched off."""
import unittest
from types import SimpleNamespace

from arena_bot.controller import Controller, Decision
from arena_bot.dispatch import should_send
from arena_bot.model import Direction, GameState, Plan

D = Direction


class ChainSTests(unittest.TestCase):
    def setUp(self):
        Controller.FLOW_CHAIN_S = True

    def tearDown(self):
        Controller.FLOW_CHAIN_S = False

    def test_s_key_is_chained(self):
        c = Controller.__new__(Controller)
        # heading left on screen, down in flight, left again next: an S (edge-row entry, or leaving a pocket)
        self.assertEqual(c._flow_chain_key(D.LEFT, D.DOWN, D.LEFT), (True, True))
        Controller.FLOW_CHAIN_S = False
        self.assertEqual(c._flow_chain_key(D.LEFT, D.DOWN, D.LEFT), (False, False))

    def test_other_chains_unchanged(self):
        c = Controller.__new__(Controller)
        for on in (True, False):
            Controller.FLOW_CHAIN_S = on
            self.assertEqual(c._flow_chain_key(D.UP, D.LEFT, D.DOWN), (True, False))     # a U
            self.assertEqual(c._flow_chain_key(D.RIGHT, D.LEFT, D.DOWN), (False, False))  # reverses the turn
            self.assertEqual(c._flow_chain_key(D.LEFT, D.LEFT, D.DOWN), (False, False))   # repeats it
            self.assertEqual(c._flow_chain_key(None, D.LEFT, D.DOWN), (False, False))

    def test_s_key_passes_dispatch(self):
        ctl = SimpleNamespace(state=GameState(21, 14, ((5, 5), (6, 5)), frozenset(), frozenset(), D.LEFT, False),
                              timing=SimpleNamespace(tick_ms=180.0), kind="flow")
        plan = Plan(D.LEFT, ((4, 5),), "x")
        self.assertTrue(should_send(ctl, Decision(plan, "chained", retry=True)))
        self.assertFalse(should_send(ctl, Decision(plan, "chained")))

    def test_s_key_not_chained_when_a_late_landing_is_fatal(self):
        # left on screen, down in flight into the bottom row: a late "left" would run down into the wall
        fc = GameState(21, 14, ((5, 13), (5, 12), (6, 12)), frozenset(), frozenset(), D.DOWN, False)
        self.assertFalse(Controller._flow_chain_late_ok(fc, D.DOWN))
        fc = GameState(21, 14, ((5, 11), (5, 10), (6, 10)), frozenset(), frozenset(), D.DOWN, False)
        self.assertTrue(Controller._flow_chain_late_ok(fc, D.DOWN))

    def test_s_chain_not_taken_as_landed_while_going_straight(self):
        from arena_bot.flow_timing import FlowTiming
        prev = GameState(21, 14, ((5, 5), (6, 5), (7, 5)), frozenset(), frozenset(), D.LEFT, False)
        straight = GameState(21, 14, ((4, 5), (5, 5), (6, 5)), frozenset(), frozenset(), D.LEFT, False)
        both = GameState(21, 14, ((3, 6), (4, 6), (4, 5)), frozenset(), frozenset(), D.LEFT, False)
        self.assertFalse(FlowTiming._both_turns_seen(prev, straight, (5, 5), D.LEFT))
        self.assertTrue(FlowTiming._both_turns_seen(prev, both, (5, 5), D.LEFT))
        up = GameState(21, 14, ((5, 4), (5, 5), (6, 5)), frozenset(), frozenset(), D.UP, False)
        self.assertTrue(FlowTiming._both_turns_seen(prev, up, (5, 5), D.UP))     # a U chain: unchanged


def st(snake, food=()):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(), D.RIGHT, False)


class LengthEstimateTests(unittest.TestCase):
    def setUp(self):
        self._saved = Controller.FLOW_LENGTH_EST
        self._saved196 = Controller.LEN_CONFIRM_V196
        Controller.LEN_CONFIRM_V196 = False     # v19.6: a one-frame +1 waits a frame (tests/test_flow_v196.LenConfirm)

    def tearDown(self):
        Controller.FLOW_LENGTH_EST = self._saved
        Controller.LEN_CONFIRM_V196 = self._saved196

    def ctrl(self):
        c = Controller.__new__(Controller)
        c._flow_picked = ()
        return c

    def test_missed_growth_and_false_shrink_are_padded(self):
        c = self.ctrl()
        body = [(5, 5), (4, 5), (3, 5), (2, 5), (1, 5)]
        self.assertEqual(c._flow_length_update(st(body, [(6, 5)]), 1.0), 0)
        moved = [(6, 5)] + body[:-1]                    # reached the food, tracker still shows 5
        self.assertEqual(c._flow_length_update(st(moved, [(12, 3)]), 1.2), 1)
        self.assertEqual(c._flow_length_update(st(moved, [(12, 3)]), 1.25), 1)   # counted once per meal
        self.assertEqual(c._flow_length_update(st(moved[:3], [(12, 3)]), 1.3), 3)  # false shrink: 3 hidden
        self.assertEqual(c._flow_length_update(st(moved + [(0, 5), (0, 6)], [(12, 3)]), 1.4), 0)   # found again

    def test_long_deficit_is_believed(self):
        c = self.ctrl()
        c._flow_length_update(st([(5, 5), (4, 5), (3, 5), (2, 5)]), 1.0)
        self.assertEqual(c._flow_length_update(st([(6, 5), (5, 5)]), 1.1), 2)
        self.assertEqual(c._flow_length_update(st([(7, 5), (6, 5)]), 4.5), 0)

    def test_shrink_item_halves(self):
        c = self.ctrl()
        c._flow_length_update(st([(x, 5) for x in range(10, 0, -1)]), 1.0)
        c._flow_picked = ("shrink",)
        c._flow_len_picked = ("shrink",)
        self.assertEqual(c._flow_length_update(st([(11, 5), (10, 5)]), 1.1), 3)      # 10 -> 5, two seen

    def test_scissors_survive_the_score_update(self):
        # the score update runs first in a frame and consumes _flow_picked; the halving must still happen
        c = self.ctrl()
        c._flow_length_update(st([(x, 5) for x in range(10, 0, -1)]), 1.0)
        c._flow_len_picked = ("shrink",)
        c._flow_picked = ("shrink",)
        c._flow_score_update(st([(11, 5), (10, 5), (9, 5), (8, 5)]))
        self.assertEqual(c._flow_length_update(st([(11, 5), (10, 5), (9, 5), (8, 5)]), 1.1), 1)   # 10 -> 5, 4 seen

    def test_new_level_and_fresh_snake_reset(self):
        c = self.ctrl()
        c.flow_hud_hint = {"level": 1}
        c._flow_length_update(st([(x, 5) for x in range(10, 0, -1)]), 1.0)
        self.assertEqual(c._flow_length_update(st([(11, 5), (10, 5), (9, 5)]), 1.1), 7)
        c.flow_hud_hint = {"level": 2}                   # next level: the body starts short again
        self.assertEqual(c._flow_length_update(st([(5, 6), (4, 6), (3, 6)]), 1.2), 0)
        c._flow_length_update(st([(x, 5) for x in range(10, 0, -1)]), 1.3)
        self.assertEqual(c._flow_length_update(st([(6, 6)]), 1.4), 0)       # a fresh snake (length 1)
        c._flow_length_update(st([(x, 5) for x in range(10, 0, -1)]), 1.5)
        self.assertEqual(c._flow_length_update(st([(11, 5), (10, 5)]), 9.0), 0)  # after a long gap (menu, pause)

    def test_misread_meal_does_not_inflate_for_long(self):
        c = self.ctrl()
        body = [(5, 5), (4, 5), (3, 5)]
        c._flow_length_update(st(body, [(6, 5)]), 1.0)
        moved = [(6, 5), (5, 5), (4, 5)]                  # "food" at (6,5) was a misread: the body does not grow
        self.assertEqual(c._flow_length_update(st(moved, []), 1.2), 1)
        t = 1.2
        for k in range(20):
            t += 0.2
            moved = [(moved[0][0] + 1, 5)] + moved[:-1]
            gap = c._flow_length_update(st(moved, []), t)
        self.assertEqual(gap, 0)

    def test_planner_gets_the_gap(self):
        seen = []

        class P:
            hidden_tail = 0
            safety = False

            def choose(self, s):
                seen.append(self.hidden_tail)
                return SimpleNamespace(direction=D.RIGHT, reason="x")

        c = Controller.__new__(Controller)
        c.flow_planner = P()
        c.FLOW_ITEMS = False
        c.tracker = SimpleNamespace(last_detection=None)
        c.state = st([(3, 3)])
        c.flow_length_gap = 4
        on = Controller.FLOW_LENGTH_EST
        c._choose_flow(c.state)
        self.assertTrue(on)
        Controller.FLOW_LENGTH_EST = False
        c._choose_flow(c.state)
        self.assertEqual(seen, [4, 0])


if __name__ == "__main__":
    unittest.main()
