"""Snake v5 changes, one test group per change (each fails with the change switched off or absent)."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")

from arena_bot import flow_items, iqos_flow  # noqa: E402
from arena_bot.flow_items import ItemTracker, ShieldBorder, choose_target, planning_items  # noqa: E402
from arena_bot.iqos_flow import FlowDetection, FlowError, IQOSFlowConfig, IQOSFlowTracker, Sprite  # noqa: E402
from arena_bot.model import Direction, GameState  # noqa: E402


def gs(snake, food=(), direction=Direction.RIGHT, obstacles=(), w=21, h=14):
    return GameState(w, h, tuple(snake), frozenset(food), frozenset(obstacles), direction, False)


def manhattan_dist(state):
    head = state.snake[0]
    return lambda c: abs(c[0] - head[0]) + abs(c[1] - head[1])


def det_for(head, rings, items=()):
    h = Sprite("head", 0, 0, float(head[0]), float(head[1]), 1)
    rs = tuple(Sprite("ring", 0, 0, float(c[0]), float(c[1]), 1, angle=30.0, strength=0.1) for c in rings)
    return FlowDetection((0, 0, 1, 1), (1.0, 1.0), h, rs, (), items=tuple(items))


# --------------------------------------------------------------------------- 1. body continuity

class ContinuityTests(unittest.TestCase):
    """A broken body chain is rebuilt from the previous snake and the head's motion (live: 44 length_drop
    rejections per round, 23 % of the time without a board)."""

    SNAKE = ((10, 6), (9, 6), (8, 6), (7, 6), (7, 7), (7, 8))

    def tracker(self, continuity=True):
        tr = IQOSFlowTracker(IQOSFlowConfig(continuity=continuity))
        tr._last = gs(self.SNAKE, food=[(15, 2)])
        tr._frame = tr._last_frame = 10
        tr._last_ts = 1.0
        return tr

    def observe_failure(self, tr, det, reason):
        def boom(*_a, **_k):
            raise FlowError(reason, det)
        old = iqos_flow.recognize
        iqos_flow.recognize = boom
        try:
            return tr.observe(np.zeros((4, 4, 3), np.uint8), timestamp=1.07)
        finally:
            iqos_flow.recognize = old

    def test_broken_chain_is_rebuilt(self):
        tr = self.tracker()
        # head moved one cell right; the rings are all there but the chain could not be assembled
        det = det_for((11, 6), [(10, 6), (9, 6), (8, 6), (7, 6), (7, 7)])
        obs = self.observe_failure(tr, det, "snake_snap")
        self.assertIsNotNone(obs.state, obs.reason)
        self.assertEqual(obs.reason, "ok:continuity")
        self.assertEqual(obs.state.snake, ((11, 6), (10, 6), (9, 6), (8, 6), (7, 6), (7, 7)))
        self.assertEqual(obs.state.direction, Direction.RIGHT)

    def test_cyan_excess_after_a_meal_keeps_the_board(self):
        tr = self.tracker()
        tr._last = gs(self.SNAKE, food=[(11, 6)])
        det = det_for((11, 6), [(10, 6), (9, 6), (8, 6), (7, 6), (7, 7), (7, 8)])
        det = FlowDetection(det.roi, det.pitch, det.head, det.rings, (), cyan_excess=0.45)
        obs = self.observe_failure(tr, det, "unexplained_sprite:0.45")
        self.assertEqual(obs.reason, "ok:continuity")
        self.assertEqual(len(obs.state.snake), len(self.SNAKE) + 1)      # grew by the meal
        self.assertEqual(obs.state.food, frozenset())

    def test_missing_rings_are_not_invented(self):
        tr = self.tracker()
        det = det_for((11, 6), [(10, 6)])                                 # most of the body unseen
        obs = self.observe_failure(tr, det, "snake_snap")
        self.assertIsNone(obs.state)

    def test_kill_switch(self):
        tr = self.tracker(continuity=False)
        det = det_for((11, 6), [(10, 6), (9, 6), (8, 6), (7, 6), (7, 7)])
        obs = self.observe_failure(tr, det, "snake_snap")
        self.assertIsNone(obs.state)
        self.assertEqual(obs.reason, "snake_snap")

    def test_two_cells_in_one_frame_follow_the_heading(self):
        tr = self.tracker()
        det = det_for((12, 6), [(11, 6), (10, 6), (9, 6), (8, 6), (7, 6)])
        obs = self.observe_failure(tr, det, "length_drop")
        self.assertEqual(obs.state.snake[:3], ((12, 6), (11, 6), (10, 6)))
        self.assertEqual(len(obs.state.snake), len(self.SNAKE))


# --------------------------------------------------------------------------- 2. helmet from the border

def border_frame(rgb, size=48):
    a = np.full((size, size, 3), 110, np.uint8)
    a[:8, :] = rgb
    a[-8:, :] = rgb
    a[:, :8] = rgb
    a[:, -8:] = rgb
    return a


NORMAL, START, STEADY, ENDING = (121, 149, 134), (100, 103, 104), (72, 78, 84), (72, 89, 98)


class ShieldBorderTests(unittest.TestCase):
    """The helmet's real start and end come from the board border (16/16 live helmets, ending >= 1 s early)."""

    def tearDown(self):
        flow_items.SHIELD_FROM_BORDER = True

    def run_border(self, seq):
        b = ShieldBorder()
        out = []
        for t, rgb in seq:
            b.update(border_frame(rgb), t)
            out.append(b.wrap_ok())
        return b, out

    def test_start_ending_end(self):
        seq = [(0.0, NORMAL), (0.1, START), (2.0, STEADY), (4.0, STEADY), (5.0, ENDING), (6.0, ENDING),
               (6.5, NORMAL), (7.3, NORMAL)]
        b, out = self.run_border(seq)
        self.assertEqual(out, [False, True, True, True, False, False, False, False])
        self.assertEqual(b.runs, [(0.1, 5.0, 6.5)])

    def test_blink_to_normal_ends_the_wrap(self):
        seq = [(0.1, START), (3.0, START), (3.3, NORMAL), (3.6, START), (4.5, NORMAL), (5.3, NORMAL)]
        b, out = self.run_border(seq)
        self.assertEqual(out, [True, True, False, False, False, False])
        self.assertEqual(len(b.runs), 1)

    def wrap_at(self, t, from_border):
        flow_items.SHIELD_FROM_BORDER = from_border
        tr = ItemTracker()
        tr.border = ShieldBorder()
        s = gs([(5, 5)])
        tr.update(s, {(6, 5): "shield"}, 0.0)
        tr.update(s, {}, 0.05)                         # taken (head next to it)
        for k in range(int(t / 0.1) + 1):
            tr.border.update(border_frame(START if k * 0.1 < 4.0 else ENDING), 0.05 + k * 0.1)
        return tr.shield_wrap(0.05 + t)

    def test_wrap_lasts_while_the_border_says_so(self):
        self.assertTrue(self.wrap_at(3.5, True))       # helmet still on at 3.5 s
        self.assertFalse(self.wrap_at(3.5, False))     # v4: fixed 3.0 s window
        self.assertFalse(self.wrap_at(4.5, True))      # ending phase

    def test_no_helmet_seen_no_wrap(self):
        tr = ItemTracker()
        tr.border = ShieldBorder()
        tr.border.update(border_frame(START), 1.0)
        self.assertFalse(tr.shield_wrap(1.0))


# --------------------------------------------------------------------------- 3. triple must-take

class TripleMustTakeTests(unittest.TestCase):
    """A triple reachable in its lifetime is the target; food first only when it is on the way."""

    def tearDown(self):
        flow_items.TRIPLE_MUST_TAKE = True
        flow_items.TRIPLE_BANK_FOOD = True

    def test_far_triple_beats_food_even_at_score_zero(self):
        s = gs([(10, 7)], food=[(9, 8)])                  # food 2 moves off the way, triple 12 moves ahead
        tgt = choose_target(s, {(20, 5): "triple"}, None, 0.0, 0.19, manhattan_dist(s), score=0)
        self.assertEqual(tgt[1], "triple")
        flow_items.TRIPLE_MUST_TAKE = False
        self.assertIsNone(choose_target(s, {(20, 5): "triple"}, None, 0.0, 0.19, manhattan_dist(s), score=0))

    def test_extra50_does_not_beat_a_triple(self):
        s = gs([(10, 7)])
        items = {(10, 5): "extra50", (16, 7): "triple"}
        tgt = choose_target(s, items, None, 0.0, 0.19, manhattan_dist(s), score=30)
        self.assertEqual(tgt[1], "triple")
        flow_items.TRIPLE_MUST_TAKE = False
        self.assertEqual(choose_target(s, items, None, 0.0, 0.19, manhattan_dist(s), score=30)[1], "extra50")

    def test_unreachable_in_time_is_skipped(self):
        tr = ItemTracker()
        s = gs([(0, 0)])
        tr.update(s, {(20, 13): "triple"}, 0.0)           # 33 moves: 6.3 s > 5.5 s lifetime
        self.assertIsNone(choose_target(s, {(20, 13): "triple"}, tr, 0.0, 0.19, manhattan_dist(s), score=50))

    def test_food_on_the_way_is_banked(self):
        s = gs([(10, 7)], food=[(13, 7)])
        items = {(16, 7): "triple"}
        self.assertIsNone(choose_target(s, items, None, 0.0, 0.19, manhattan_dist(s), score=30))   # food first
        flow_items.TRIPLE_BANK_FOOD = False
        self.assertEqual(choose_target(s, items, None, 0.0, 0.19, manhattan_dist(s), score=30)[1], "triple")

    def test_no_banking_when_time_is_short(self):
        tr = ItemTracker()
        s = gs([(2, 7)], food=[(9, 8)])
        tr.update(s, {(16, 7): "triple"}, 0.0)
        # 14 moves = 2.66 s and 3.5 s left at t=2.0: the 2-move detour to the food would arrive too late
        tgt = choose_target(s, {(16, 7): "triple"}, tr, 2.0, 0.19, manhattan_dist(s), score=30)
        self.assertEqual(tgt[1], "triple")


class ItemGapTests(unittest.TestCase):
    """Items survive short recognition gaps: they stay targets, and a pickup during a gap is still a pickup
    (live: 16 of 45 triple pickups happened while the board was not recognised and were logged as missed)."""

    def tearDown(self):
        flow_items.ITEM_GAP_KEEP = True
        flow_items.TAKEN_ON_PATH = True

    def test_flickering_item_stays_a_target(self):
        tr = ItemTracker()
        s = gs([(2, 2), (1, 2)])
        tr.update(s, {(15, 5): "triple"}, 1.0)
        tr.update(s, {}, 1.07)                            # not seen this frame
        self.assertEqual(planning_items(s, {}, tr, 1.07), {(15, 5): "triple"})
        self.assertEqual(planning_items(s, {}, tr, 2.2), {})            # gone for good after FLICKER_S
        flow_items.ITEM_GAP_KEEP = False
        self.assertEqual(planning_items(s, {}, tr, 1.07), {})

    def test_pickup_during_a_gap_counts(self):
        tr = ItemTracker()
        tr.update(gs([(10, 5), (9, 5)]), {(13, 5): "triple"}, 1.0)
        # board back 0.6 s later: the head is past the item, its cell is under the body
        picked = tr.update(gs([(14, 5), (13, 5), (12, 5), (11, 5)]), {}, 1.6)
        self.assertEqual(picked, ["triple"])
        flow_items.TAKEN_ON_PATH = False
        tr = ItemTracker()
        tr.update(gs([(10, 5), (9, 5)]), {(13, 5): "triple"}, 1.0)
        self.assertEqual(tr.update(gs([(15, 5), (14, 5), (13, 5), (12, 5)]), {}, 1.6), [])



# v14 changed the item policy (8 s lifetime, target tiers, triple must-take); these tests pin the earlier policy.
_V14_ITEM_SWITCHES = ("LIFETIME_V14", "ITEM_TIERS", "TRIPLE_V14", "ITEMS_V14", "TARGET_KEEP")
_v14_saved = {}


def setUpModule():
    from arena_bot import flow_items as _fi
    for _n in _V14_ITEM_SWITCHES:
        _v14_saved[_n] = getattr(_fi, _n)
        setattr(_fi, _n, False)


def tearDownModule():
    from arena_bot import flow_items as _fi
    for _n, _v in _v14_saved.items():
        setattr(_fi, _n, _v)


if __name__ == "__main__":
    unittest.main()
