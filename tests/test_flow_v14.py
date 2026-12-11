"""Snake v14: item lifetime 8 s, target tiers (score items, then power-ups, then food), the triple must-take, keeping
the current target, straight first on ties, the FRAGILE check on straight-run paths, direct tail-safe steps for a
snake that is not very big, the enclosure margin and the tail ghost sprite. Live states come from the v12 rounds
(rec-analysis/flow-v12-live.md). Each test fails with its change switched off."""
import unittest
from types import SimpleNamespace as NS

from arena_bot import flow_items as FI
from arena_bot.controller import Controller
from arena_bot.flow_planner import FlowPlanner
from arena_bot.model import Direction, GameState, Plan

D = Direction

SWITCHES = [(FI, "LIFETIME_V14"), (FI, "ITEM_TIERS"), (FI, "ITEMS_V14"), (FI, "TRIPLE_V14"), (FI, "TARGET_KEEP"),
            (FlowPlanner, "STRAIGHT_FIRST"), (FlowPlanner, "RUNWAY_FRAGILE"), (FlowPlanner, "COMPACT_GATE"),
            (FlowPlanner, "ENCLOSURE"), (FlowPlanner, "BIG_FRAC"), (Controller, "FLOW_TAIL_GHOST"),
            (FlowPlanner, "FRAGILE_REFUSE"), (FI, "SPEED_BUDGET_TIER"), (FI, "TIERS_V15")]


def gs(snake, food=(), obst=(), heading=None):
    return GameState(21, 14, tuple(map(tuple, snake)), frozenset(map(tuple, food)), frozenset(map(tuple, obst)),
                     heading, False)


def ctrl(tick=180.0):
    c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
    c.timing.store = None
    c.timing._tick = tick
    c.timing._arr_samples.extend([tick] * 3)
    c.timing.level_samples = 20
    c._now = 100.0
    return c


def live(snake, food, obst, heading, items=None, ages=None, tick=180.0, score=0, level=1):
    """The controller's decision on a recorded state (the item ages give the remaining lifetime)."""
    c = ctrl(tick)
    tr = FI.ItemTracker()
    items = dict(items or {})
    for cell, kind in items.items():
        tr.first_seen[cell] = (kind, 100.0 - (ages or {}).get(cell, 0.0))
    c.flow_item_tracker = tr
    c.flow_hud_hint = {"score": score, "level": level}
    st = c._flow_plan_state(gs(snake, food, obst, heading), items, 100.0)
    c.flow_items_seen = items
    return c._choose_flow(st)


def manhattan(head):
    return lambda c: abs(c[0] - head[0]) + abs(c[1] - head[1])


class Base(unittest.TestCase):
    def setUp(self):
        self._saved = [(o, n, getattr(o, n)) for o, n in SWITCHES]

    def tearDown(self):
        for o, n, v in self._saved:
            setattr(o, n, v)


# live v12 104212 at 147.59 s (L2, length 27, score 2851): the triple at (12,9), 4.39 s old, 6 moves ahead. The 5.5 s
# lifetime dropped it ("gone before we get there") and the snake turned to the food; it stayed visible until 8 s.
TRIPLE_104212 = dict(
    snake=[(11, 6), (10, 6), (9, 6), (8, 6), (7, 6), (6, 6), (5, 6), (4, 6), (4, 5), (5, 5), (6, 5), (6, 4), (6, 3),
           (7, 3), (7, 4), (7, 5), (8, 5), (9, 5), (10, 5), (11, 5), (11, 4), (11, 3), (11, 2), (11, 1), (11, 0),
           (12, 0), (12, 1)],
    food=[(0, 3)], obst=[(12, 9), (16, 2), (17, 2), (18, 2)], heading=D.RIGHT, items={(12, 9): "triple"},
    ages={(12, 9): 4.39}, tick=182.7, score=2851, level=2)


class LifetimeTests(Base):
    def test_items_live_eight_seconds(self):
        tr = FI.ItemTracker()
        tr.first_seen[(5, 5)] = ("shield", 0.0)
        self.assertAlmostEqual(tr.remaining((5, 5), 6.0), 2.0)
        FI.LIFETIME_V14 = False
        self.assertLess(tr.remaining((5, 5), 6.0), 0)

    def test_live_triple_104212_is_chased(self):
        p = live(**TRIPLE_104212)
        self.assertEqual(p.direction, D.RIGHT, p.reason)
        self.assertIn("triple", p.reason)
        FI.LIFETIME_V14 = False
        self.assertNotIn("triple", live(**TRIPLE_104212).reason)


class TierTests(Base):
    def test_power_up_beyond_the_v13_budget_beats_food(self):
        s = gs([(5, 5), (4, 5), (3, 5)], [(15, 5)], heading=D.RIGHT)
        FI.TIERS_V15 = False            # v15: the helmet is no longer a target
        tgt = FI.choose_target(s, {(5, 13): "shield"}, None, 0.0, 0.18, manhattan((5, 5)))
        self.assertEqual(tgt[:2], ((5, 13), "shield"))            # detour 8 + 18 - 10 = 16 moves
        FI.ITEM_TIERS = False
        self.assertIsNone(FI.choose_target(s, {(5, 13): "shield"}, None, 0.0, 0.18, manhattan((5, 5))))

    def test_lightning_keeps_its_detour_budget(self):
        s = gs([(5, 5), (4, 5), (3, 5)], [(15, 5)], heading=D.RIGHT)
        self.assertIsNone(FI.tier_target(s, {(5, 13): "speed"}, None, 0.0, 0.18, manhattan((5, 5))))   # detour 16
        self.assertEqual(FI.tier_target(s, {(8, 8): "speed"}, None, 0.0, 0.18, manhattan((5, 5)))[1], "speed")
        FI.SPEED_BUDGET_TIER = False
        self.assertEqual(FI.tier_target(s, {(5, 13): "speed"}, None, 0.0, 0.18, manhattan((5, 5)))[1], "speed")

    def test_snowflake_is_never_a_target(self):
        s = gs([(5, 5), (4, 5), (3, 5)], [(15, 5)], heading=D.RIGHT)
        self.assertIsNone(FI.choose_target(s, {(6, 6): "freeze"}, None, 0.0, 0.18, manhattan((5, 5))))

    def test_triple_first_unless_a_score_item_is_much_closer(self):
        s = gs([(5, 5), (4, 5), (3, 5)], [(20, 0)], heading=D.RIGHT)
        dist = manhattan((5, 5))
        self.assertEqual(FI.tier_target(s, {(10, 5): "extra50", (14, 5): "triple"}, None, 0.0, 0.18, dist)[1],
                         "triple")
        self.assertEqual(FI.tier_target(s, {(7, 5): "extra50", (14, 5): "triple"}, None, 0.0, 0.18, dist)[1],
                         "extra50")

    def test_food_on_the_way(self):
        s = gs([(5, 5), (4, 5), (3, 5)], [(8, 6)], heading=D.RIGHT)
        dist = manhattan((5, 5))
        # +10 at (12,5): food (8,6) costs 2 extra moves -> eaten first; the triple: no extra move allowed
        self.assertEqual(FI.tier_target(s, {(12, 5): "extra10"}, None, 0.0, 0.18, dist), "bank")
        self.assertEqual(FI.tier_target(s, {(12, 5): "triple"}, None, 0.0, 0.18, dist)[1], "triple")
        s2 = gs([(5, 5), (4, 5), (3, 5)], [(8, 5)], heading=D.RIGHT)
        self.assertEqual(FI.tier_target(s2, {(12, 5): "triple"}, None, 0.0, 0.18, dist), "bank")

    def test_score_items_skip_the_route_back_gate_and_plan_as_must(self):
        seen = {}

        class FP:
            last_mode = "food"
            _p0 = 0
            growth = 1

            def choose_item(self, st, cell, must=False):
                seen["must"] = must
                self.last_mode = "food"
                return Plan(D.RIGHT, ((6, 5), (7, 5)), "food")

            def choose(self, st):
                self.last_mode = "tail"             # no tail-safe food plan after the item: route-back fails
                return Plan(D.UP, ((5, 4),), "tail")

        c = ctrl()
        c.flow_item_tracker = None
        s = gs([(5, 5), (4, 5), (3, 5)], [(15, 9)], heading=D.RIGHT)
        old = FI.choose_target
        try:
            for kind, must in (("extra10", True), ("shield", False)):
                FI.choose_target = lambda *a, **k: ((7, 5), kind, 1.0, 2)     # noqa: E731
                FI.ITEM_TIERS = True
                plan = c._choose_flow_item(FP(), s, {(7, 5): kind})
                self.assertIsNotNone(plan, kind)
                self.assertEqual(seen["must"], must)
                FI.ITEM_TIERS = False
                self.assertIsNone(c._choose_flow_item(FP(), s, {(7, 5): kind}), kind)
        finally:
            FI.choose_target = old


class TargetKeepTests(Base):
    def test_current_target_is_kept_inside_the_margin(self):
        s = gs([(5, 5), (4, 5), (3, 5)], [(15, 9)], heading=D.RIGHT)
        tr = FI.ItemTracker()
        tr.first_seen[(15, 5)] = ("shield", -6.1)          # 1.9 s left; 10 moves at 180 ms = 1.8 s
        tr.target = (15, 5)
        FI.TIERS_V15 = False            # v15: the helmet is no longer a target
        self.assertEqual(FI.choose_target(s, {(15, 5): "shield"}, tr, 0.0, 0.18, manhattan((5, 5)))[1], "shield")
        FI.TARGET_KEEP = False
        self.assertIsNone(FI.tier_target(s, {(15, 5): "shield"}, tr, 0.0, 0.18, manhattan((5, 5))))


class StraightFirstTests(Base):
    # live v12 104212 at 212.87 s (L3, length 16): heading left, food (3,11) one row up and 9 columns left. v12/v13
    # turned up (direction order), then weaved: 17 turn keys and 24 extra moves for this meal.
    SLITHER = dict(snake=[(12, 12), (13, 12), (13, 11), (13, 10), (14, 10), (14, 11), (14, 12), (15, 12), (16, 12),
                          (16, 11), (16, 10), (16, 9), (16, 8), (16, 7), (16, 6), (16, 5)],
                   food=[(3, 11)], obst=[(12, 4), (12, 5), (12, 6), (12, 7), (12, 8), (13, 2), (15, 3), (16, 3),
                                         (17, 3), (18, 3)],
                   heading=D.LEFT, items={(13, 2): "freeze"}, ages={(13, 2): 7.81}, tick=170.7, score=8816, level=3)

    def test_live_slither_104212_goes_straight(self):
        self.assertEqual(live(**self.SLITHER).direction, D.LEFT)
        FlowPlanner.STRAIGHT_FIRST = False
        self.assertEqual(live(**self.SLITHER).direction, D.UP)

    def test_first_turn_that_survives_a_late_landing(self):
        # heading up at (10,5), a bar at (10,2), food (5,3): up-up-left turns at (10,3) (a late landing hits the
        # bar); left first, then up, is as short and survives a late landing
        st = gs([(10, 5), (10, 6), (10, 7)], [(5, 3)], [(10, 2)], heading=D.UP)
        self.assertEqual(FlowPlanner().choose(st).direction, D.LEFT)
        st2 = gs([(10, 5), (10, 6), (10, 7)], [(5, 3)], heading=D.UP)      # no bar: straight first
        self.assertEqual(FlowPlanner().choose(st2).direction, D.UP)
        FlowPlanner.STRAIGHT_FIRST = False
        self.assertEqual(FlowPlanner().choose(st).direction, D.UP)


class RunwayFragileTests(Base):
    # live v12 104212 at 250.08 s (L3, length 29, 26 623 points): the straight-run path went right at (3,8), then
    # down at (4,8) one tick later beside a 6-cell pocket closed by the body; the second key did not land in time.
    ENCL_104212 = dict(
        snake=[(3, 8), (3, 7), (3, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6), (10, 6), (10, 7), (10, 8),
               (10, 9), (9, 9), (9, 8), (9, 7), (8, 7), (7, 7), (7, 8), (7, 9), (6, 9), (5, 9), (5, 10), (6, 10),
               (7, 10), (8, 10), (9, 10), (10, 10), (11, 10)],
        food=[(7, 13)], obst=[(12, 4), (12, 5), (12, 6), (12, 7), (12, 8), (15, 3), (16, 3), (17, 3), (18, 3)],
        heading=D.DOWN, tick=175.3, score=26623, level=3)
    # live v12 104820 at 196.77 s (L3, length 15, just after a triple): a chained "up" at (18,6) into a 4-cell pocket
    # behind the bar; the left turn needed one tick later was not sent in time.
    ENCL_104820 = dict(
        snake=[(18, 6), (19, 6), (19, 5), (19, 4), (19, 3), (18, 3), (17, 3), (16, 3), (15, 3), (15, 2), (15, 1),
               (14, 1), (13, 1), (13, 2), (13, 3)],
        food=[(1, 2)], obst=[(13, 8), (14, 8), (15, 4), (15, 8), (16, 4), (16, 8), (17, 4), (17, 8)],
        heading=D.LEFT, tick=171.1, score=349, level=3)

    def test_live_enclosure_104212(self):
        self.assertEqual(live(**self.ENCL_104212).direction, D.DOWN)
        FlowPlanner.RUNWAY_FRAGILE = False
        self.assertEqual(live(**self.ENCL_104212).direction, D.RIGHT)

    def test_live_enclosure_104820(self):
        self.assertEqual(live(**self.ENCL_104820).direction, D.LEFT)
        FlowPlanner.RUNWAY_FRAGILE = False
        self.assertEqual(live(**self.ENCL_104820).direction, D.UP)


class FragileRefuseTests(Base):
    # live v13 105536 at 326.46 s (L4, length 22, the round's death): the left turn at (7,11) in flight, the plan
    # (straight run after the meal) chained "up" at (6,11) and needed "left" one tick later at (6,10); that key
    # waited for the first turn to show and the head went on into (6,9), a dead end walled by the body.
    TRAP_105536 = dict(
        snake=[(6, 11), (7, 11), (7, 10), (7, 9), (7, 8), (6, 8), (5, 8), (5, 9), (4, 9), (3, 9), (3, 8), (3, 7),
               (3, 6), (3, 5), (4, 5), (4, 6), (4, 7), (5, 7), (6, 7), (7, 7), (8, 7), (9, 7)],
        food=[(0, 11)], obst=[(2, 12), (4, 11), (4, 12), (4, 13), (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (11, 7),
                              (13, 11), (14, 11), (15, 11), (16, 11), (17, 11)],
        heading=D.LEFT, tick=160.9, level=4)

    def test_live_trap_105536(self):
        p = live(**self.TRAP_105536)
        self.assertEqual(p.direction, D.LEFT, p.reason)
        FlowPlanner.FRAGILE_REFUSE = False
        self.assertEqual(live(**self.TRAP_105536).direction, D.UP)


class CompactGateTests(Base):
    # the food (0,0) is a dead end (its only free neighbour is (0,1)): no path to it is tail-safe
    STATE = gs([(10, 7), (9, 7), (8, 7), (7, 7), (6, 7)], [(0, 0)], [(1, 0)], D.RIGHT)

    def test_tail_safe_step_toward_the_food(self):
        p = FlowPlanner().choose(self.STATE)
        self.assertEqual(p.direction, D.UP, p.reason)
        FlowPlanner.COMPACT_GATE = False
        self.assertEqual(FlowPlanner().choose(self.STATE).direction, D.RIGHT)

    def test_a_very_big_snake_still_coils(self):
        FlowPlanner.BIG_FRAC = 0.01
        self.assertEqual(FlowPlanner().choose(self.STATE).direction, D.RIGHT)


class EnclosureTests(Base):
    # the head (3,0) inside a 12-cell pocket walled by its own body; eating (0,0) leaves 8 free cells and an exit
    # only when the tail frees on time (it fails with the body 2 cells longer)
    BODY = [(3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (3, 3), (2, 3), (1, 3), (0, 3), (0, 4), (0, 5)]

    def state(self):
        return gs(self.BODY, [(0, 0)], heading=D.LEFT)

    def test_meal_into_a_tight_pocket_is_refused(self):
        fp = FlowPlanner()
        fp.choose(self.state())
        self.assertNotEqual(fp.last_mode, "food", fp.last_detail)
        FlowPlanner.ENCLOSURE = False
        fp.choose(self.state())
        self.assertEqual(fp.last_mode, "food")

    def test_a_triple_needs_only_the_tail_route(self):
        fp = FlowPlanner()
        st = gs(self.BODY, [(15, 13)], heading=D.LEFT)
        fp.choose_item(st, (0, 0), must=True)
        self.assertEqual(fp.last_mode, "food")
        fp.choose_item(st, (0, 0))
        self.assertNotEqual(fp.last_mode, "food")


class TailGhostTests(Base):
    def test_fresh_unknown_sprite_next_to_the_tail_is_not_an_obstacle(self):
        c = ctrl()
        tr = FI.ItemTracker()
        tr.first_seen[(2, 5)] = ("unknown", 99.9)
        tr.first_seen[(9, 9)] = ("unknown", 99.9)
        c.flow_item_tracker = tr
        s = gs([(5, 5), (4, 5), (3, 5)], [(15, 5)], [(2, 5), (9, 9)], D.RIGHT)
        items = {(2, 5): "unknown", (9, 9): "unknown"}
        self.assertEqual(c._flow_plan_state(s, items, 100.0).obstacles, frozenset({(9, 9)}))
        tr.first_seen[(2, 5)] = ("unknown", 99.0)            # seen for 1 s: a real sprite
        self.assertEqual(c._flow_plan_state(s, items, 100.0).obstacles, frozenset({(2, 5), (9, 9)}))
        tr.first_seen[(2, 5)] = ("unknown", 99.9)
        Controller.FLOW_TAIL_GHOST = False
        saved16, Controller.FLOW_TAIL_GHOST_V16 = Controller.FLOW_TAIL_GHOST_V16, False     # v16 covers this case too
        self.addCleanup(setattr, Controller, "FLOW_TAIL_GHOST_V16", saved16)
        self.assertEqual(c._flow_plan_state(s, items, 100.0).obstacles, frozenset({(2, 5), (9, 9)}))



# v17: these tests exercise the v12-v16 rules that remain as the fallback path; the core is off while they run
# (Controller.FLOW_CORE_V17). The v17 behaviour on the same live states is in test_flow_v17.py.
_CORE0 = None


def setUpModule():
    global _CORE0
    from arena_bot.controller import Controller as _C
    _CORE0 = _C.FLOW_CORE_V17
    _C.FLOW_CORE_V17 = False


def tearDownModule():
    from arena_bot.controller import Controller as _C
    _C.FLOW_CORE_V17 = _CORE0

if __name__ == "__main__":
    unittest.main()
