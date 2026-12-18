"""Snake v3: item recognition, item effects in the model, target choice, wall-turn margin.

Recognition tests use real game sprites and real crops from a recorded round. They are game artwork and
live only in ``tests/fixtures_local/`` (excluded from the public release); those tests skip when the
folder is missing.
"""
import glob
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from arena_bot.model import Direction, GameState  # noqa: E402
from arena_bot.flow_items import (ItemTracker, choose_target, classify_patch, planning_state,  # noqa: E402
                                  ITEM_LIFETIME_S)
from arena_bot.flow_timing import FlowTiming  # noqa: E402
from arena_bot.iqos_flow import IQOSFlowConfig, assemble, FlowDetection, Sprite, FlowError  # noqa: E402

LOCAL = os.path.join(HERE, "fixtures_local")
BG = (114, 113, 112)
SPRITE_KIND = {"extra10Points": "extra10", "extra50Points": "extra50", "triplePoints": "triple",
               "shield": "shield", "shrink": "shrink", "speedBoost": "speed", "slowDown": "freeze",
               "obstacle": "barrier"}


def _blend(path, size):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    a = im[:, :, 3:4] / 255.0
    return (im[:, :, 2::-1].astype(float) * a + np.array(BG) * (1 - a)).astype(np.uint8)


@unittest.skipUnless(os.path.isdir(os.path.join(LOCAL, "sprites")), "local game sprites not present")
class SpriteRecognitionTests(unittest.TestCase):
    def test_every_item_sprite_at_live_cell_sizes(self):
        for name, kind in SPRITE_KIND.items():
            for size in (11, 22, 44):            # half-res shots, 1x and 2x captures
                got, _ = classify_patch(_blend(os.path.join(LOCAL, "sprites", name + ".png"), size), BG)
                self.assertEqual(got, kind, f"{name} at {size}px")


@unittest.skipUnless(os.path.isdir(os.path.join(LOCAL, "crops")), "local recorded crops not present")
class RecordedCropTests(unittest.TestCase):
    """Crops of a recorded round (half resolution JPEG shots)."""

    def test_points_items_and_hazards_are_never_confused(self):
        import cv2
        good = {"extra10", "extra50", "triple", "shield", "shrink"}
        n = 0
        for f in sorted(glob.glob(os.path.join(LOCAL, "crops", "*.png"))):
            truth = os.path.basename(f).split("_")[0]
            got, _ = classify_patch(cv2.imread(f)[:, :, ::-1], BG)
            n += 1
            self.assertEqual(got in good, truth in good, f)
            if truth in ("extra10", "extra50", "shield"):
                self.assertEqual(got, truth, f)
        self.assertGreater(n, 30)


class DegradeTests(unittest.TestCase):
    def _det(self, rings):
        head = Sprite("head", 0, 0, 5.0, 5.0, 100, None, 0.0)
        return FlowDetection(roi=(0, 0, 210, 140), pitch=(10.0, 10.0), head=head, rings=tuple(rings), unknown=())

    def test_stray_ring_becomes_obstacle_not_board_loss(self):
        cfg = IQOSFlowConfig(cols=21, rows=14)
        stray = Sprite("ring", 0, 0, 12.0, 3.2, 30, 47.0, 0.3)        # rotated, off-cell: not food
        det = assemble(self._det([stray]), cfg)
        self.assertEqual(det.snake, ((5, 5),))
        self.assertIn((12, 3), det.obstacles)
        old = IQOSFlowConfig(cols=21, rows=14, classify_items=False)
        with self.assertRaises(FlowError):
            assemble(self._det([stray]), old)

    def test_item_cells_are_obstacles(self):
        cfg = IQOSFlowConfig(cols=21, rows=14)
        det = self._det([])
        from dataclasses import replace
        det = assemble(replace(det, items=(((9, 9), "extra50"),)), cfg)
        self.assertIn((9, 9), det.obstacles)


def st(head, d=Direction.RIGHT, body=None, food=((0, 13),), obstacles=()):
    return GameState(21, 14, tuple(body or (head,)), frozenset(food), frozenset(obstacles), d, False)


class PolicyTests(unittest.TestCase):
    def test_plus50_beats_nearby_food_if_reachable_in_time(self):
        s = st((5, 5), food=((7, 5),), obstacles=((15, 5),))
        dist = lambda c: abs(c[0] - 5) + abs(c[1] - 5)
        tgt = choose_target(s, {(15, 5): "extra50"}, None, 0.0, 0.19, dist)
        self.assertEqual(tgt[:2], ((15, 5), "extra50"))
        it = ItemTracker()
        it.first_seen[(15, 5)] = ("extra50", 0.0)
        late = choose_target(s, {(15, 5): "extra50"}, it, ITEM_LIFETIME_S - 1.0, 0.19, dist)
        self.assertIsNone(late)                 # 10 moves * 0.19 s > 1 s left: keep the food

    def test_hazards_are_never_targets_and_stay_obstacles(self):
        # the v12 policy (lightning a hazard); v13 takes lightning: tests/test_flow_v13.py
        import arena_bot.flow_items as FI
        saved, FI.ITEMS_V13 = FI.ITEMS_V13, False
        try:
            s = st((5, 5), food=((20, 13),), obstacles=((6, 5), (7, 5)))
            dist = lambda c: abs(c[0] - 5) + abs(c[1] - 5)
            self.assertIsNone(choose_target(s, {(6, 5): "speed", (7, 5): "freeze"}, None, 0.0, 0.19, dist))
            ps = planning_state(s, {(6, 5): "speed", (7, 5): "extra10"}, None, 0.0)
            self.assertIn((6, 5), ps.obstacles)
            self.assertNotIn((7, 5), ps.obstacles)
        finally:
            FI.ITEMS_V13 = saved

    def test_helmet_wraps_only_inside_the_safe_window(self):
        s = st((20, 5))
        it = ItemTracker()
        it.update(s, {(20, 5): "shield"}, 0.0)
        it.update(st((20, 5)), {}, 0.2)            # head on the item cell, item gone: taken
        self.assertTrue(planning_state(s, {}, it, 1.0).wrap)
        self.assertFalse(planning_state(s, {}, it, 4.0).wrap)
        self.assertFalse(planning_state(s, {}, it, 1.0, wrap_ok=False).wrap)

    def test_scissors_worth_more_when_cramped(self):
        body = tuple((x, y) for y in range(0, 6) for x in (range(21) if y % 2 == 0 else range(20, -1, -1)))[:110]
        s = GameState(21, 14, body, frozenset([(0, 13)]), frozenset(), Direction.RIGHT, False)
        tgt = choose_target(s, {(10, 9): "shrink"}, None, 0.0, 0.19,
                            lambda c: {(10, 9): 6, (0, 13): 8}.get(c))
        self.assertEqual(tgt[1], "shrink")


class TimingEffectTests(unittest.TestCase):
    def test_speed_item_scales_tick_and_reverts(self):
        tm = FlowTiming(use_store=False)
        tm._tick = 190.0
        tm.expect_speed(1.5, 10.0, 5.0)
        self.assertAlmostEqual(tm.tick_ms, 126.7, delta=0.5)
        tm._effects_tick(15.1)
        self.assertAlmostEqual(tm.tick_ms, 190.0, delta=0.5)

    def test_freeze_drops_pending_and_phase(self):
        tm = FlowTiming(use_store=False)
        s = st((5, 5))
        tm.observe(s, 1.0, progress=0.0)
        tm.command_sent(Direction.UP, s, 1.0)
        tm.expect_freeze(1.1, 5.0)
        self.assertTrue(tm.frozen(3.0))
        self.assertFalse(tm.pending)
        self.assertFalse(tm.frozen(6.2))

    def test_wall_turn_is_sent_earlier(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=200, seed_latency_ms=100)
        tm.AIM_V4 = False                        # the v3 aim (v4 aim: test_flow_v4.py)
        tm.OPEN_AIM = False  # the centre aim (v7 aim: test_flow_v7.py)
        tm._tick, tm._arrival = 200.0, 10.0
        tm._obs_times.extend([9.88, 9.94, 10.0])
        tm.prepare(10.16)                        # slack 140 ms of 200
        self.assertTrue(tm.should_wait(10.16))   # open field: wait for the window centre
        self.assertFalse(tm.should_wait(10.16, wall_ahead=True))   # wall: send now (early side)


class SimTests(unittest.TestCase):
    def test_v3_scores_more_with_items_than_v2(self):
        from flow_game_model import FlowGameModel, run_round
        from arena_bot.controller import Controller

        # v18.1: this early model has no server grace hold and 140-180 ms of latency; the fixed 180 ms open lead is
        # judged (live-calibrated, with the hold), here the v18 aim is kept
        old_lf = Controller.FLOW_LEAD_FIXED_V18B
        Controller.FLOW_LEAD_FIXED_V18B = False
        self.addCleanup(setattr, Controller, "FLOW_LEAD_FIXED_V18B", old_lf)
        # v19.1: no server grace hold in this early model, so a back-to-back turn where straight on is fatal (live: the
        # hold takes the key sent on the acknowledgement frame) cannot be executed here: the v19 move rules are kept
        from arena_bot import flow_simple as _fs
        self.addCleanup(setattr, _fs, "FORCED_TURN_V191", _fs.FORCED_TURN_V191)
        _fs.FORCED_TURN_V191 = False

        def mk(v3):
            def f(tracker):
                Controller.FLOW_TIMING = "v2"
                c = Controller(None, kind="flow", tracker=tracker, input_delay_ms=0)
                c.timing.store = None
                c.FLOW_ITEMS = c.FLOW_WALL_MARGIN = v3
                return c
            return f
        # This early model (triple = x3 per food for a while, no helmet border) predates the live-calibrated
        # LiveFlowModel; the v14 policy is compared on that one. Pinned: the v13 item policy
        # (module setup) and the v14 path switches off, on 3 seeds the ratio is chaotic (54 vs 54.0 with them on).
        from arena_bot.flow_planner import FlowPlanner as _FP
        names = ("STRAIGHT_FIRST", "RUNWAY_FRAGILE", "COMPACT_GATE", "ENCLOSURE", "FRAGILE_REFUSE")
        saved = {n: getattr(_FP, n) for n in names}
        for n in names:
            setattr(_FP, n, False)
        # v19.6: this early model scores every extra10 and has no combo: the x50 combo skip is pinned off here
        from arena_bot.controller import Controller as _C
        combo196 = _C.COMBO50_V196
        _C.COMBO50_V196 = False
        # v19.10: nor is the T1 restart gate (it ends low-projection rounds on purpose)
        self.addCleanup(setattr, _C, "RESTART_GATE_V1910", _C.RESTART_GATE_V1910)
        _C.RESTART_GATE_V1910 = False
        try:
            v2 = [run_round(mk(False), FlowGameModel(seed=s, item_rate=0.6), seconds=30) for s in range(3)]
            v3 = [run_round(mk(True), FlowGameModel(seed=s, item_rate=0.6), seconds=30) for s in range(3)]
        finally:
            for n, v in saved.items():
                setattr(_FP, n, v)
            _C.COMBO50_V196 = combo196
        self.assertGreater(sum(r["score"] for r in v3), 1.5 * sum(r["score"] for r in v2))
        self.assertFalse(any(k == "freeze" for r in v3 for k in r["items_taken"]))     # v13 takes lightning



# v14 changed the item policy (8 s lifetime, target tiers, triple must-take); these tests pin the earlier policy.
_V14_ITEM_SWITCHES = ("LIFETIME_V14", "ITEM_TIERS", "TRIPLE_V14", "ITEMS_V14", "TARGET_KEEP")
_v14_saved = {}


def setUpModule():
    from arena_bot import flow_items as _fi
    for _n in _V14_ITEM_SWITCHES:
        _v14_saved[_n] = getattr(_fi, _n)
        setattr(_fi, _n, False)
    # v18.6: the early-model item comparison runs on the v18.5 route rules (flow_core SHORT_ROUTE_V18H /
    # SHORT_ORDER_V18H off); the v18.6 routes are checked in test_flow_v18h and the scored sim
    from arena_bot import flow_core as _fc
    for _n in ("SHORT_ROUTE_V18H", "SHORT_ORDER_V18H"):
        _v14_saved["fc." + _n] = getattr(_fc, _n)
        setattr(_fc, _n, False)


def tearDownModule():
    from arena_bot import flow_items as _fi
    from arena_bot import flow_core as _fc
    for _n, _v in _v14_saved.items():
        if _n.startswith("fc."):
            setattr(_fc, _n[3:], _v)
        else:
            setattr(_fi, _n, _v)


if __name__ == "__main__":
    unittest.main()


try:
    # synthetic board renderer of the recogniser tests; it needs the game's sprite templates, which the
    # public repository does not include, so these tests skip there
    from test_iqos_flow import render
except Exception:                        # pragma: no cover - renderer not available
    render = None


@unittest.skipIf(render is None, "synthetic board renderer not available")
class SyntheticDegradeTests(unittest.TestCase):
    """The old fail-closed cases now keep the board; ``classify_items=False`` restores the old errors."""

    def _both(self, board, reason):
        from arena_bot.iqos_flow import recognize
        old = IQOSFlowConfig(classify_items=False)
        with self.assertRaises(FlowError) as cm:
            recognize(board, old)
        self.assertTrue(cm.exception.reason.startswith(reason))
        return recognize(board)

    def test_orphan_ring_becomes_obstacle(self):
        D = Direction
        det = self._both(render([(6, 7), (7, 7)], D.LEFT, food=[(5, 3)], extra_rings=[((15, 10), D.LEFT)]),
                         "orphan_body_ring")
        self.assertEqual(det.snake, ((6, 7), (7, 7)))
        self.assertIn((15, 10), det.obstacles)
        self.assertEqual(det.food, ((5, 3),))

    def test_rotated_neighbour_ring_is_obstacle_not_body(self):
        D = Direction
        det = self._both(render([(6, 7), (7, 7)], D.LEFT, food=[(5, 3)], ring_dir=D.RIGHT), "orphan_body_ring")
        self.assertEqual(det.snake[0], (6, 7))
        self.assertIn((7, 7), det.obstacles)

    def test_extra_food_keeps_one(self):
        det = self._both(render([(6, 7)], Direction.LEFT, food=[(5, 3), (15, 3)]), "too_many_food")
        self.assertEqual(len(det.food), 1)
        self.assertEqual(set(det.food) | (set(det.obstacles) & {(5, 3), (15, 3)}), {(5, 3), (15, 3)})

    def test_off_grid_food_is_obstacle(self):
        det = self._both(render([(6, 7)], Direction.LEFT, food=[(5.45, 3)]), "food_off_grid")
        self.assertEqual(det.food, ())
        self.assertTrue({(5, 3), (6, 3)} & set(det.obstacles))
