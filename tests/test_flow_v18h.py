"""Snake v18.6.

Shipped: controller FLOW_CORE_PAIR_LATE_V18H and flow_timing EARLY_CONFIRM_V18H (the v18.4 live deaths of
4.1 and 4.2).
Off (the scored sim lost completions): flow_core a. SHORT_ROUTE_V18H, each target's shortest route that leaves an
escape after the pickup, with (c. SHORT_SAFE_V18H) or without v18.5's safety tests; b. SHORT_ORDER_V18H, the order
that collects the targets in the fewest moves. With all three off the route choice is v18.5's.
Each switch is tested on and off; the rules v18.6 keeps (no lightning in L4/L5, the L1-L3 lightning gate, helmets
as targets, the L5 floors) are checked through the core."""
import os
import random
import sys
import unittest

os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from arena_bot import flow_core  # noqa: E402
from arena_bot.flow_core import CoreParams, FlowCore, World, grid_of  # noqa: E402

W, H = 21, 14


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def idx(c):
    return c[1] * W + c[0]


def bfs(snake, target, obstacles=()):
    """Time-aware shortest moves from the head (tail freed as it moves; no growth on the way)."""
    n = len(snake)
    ct = {c: n - k + 1 for k, c in enumerate(snake)}
    blocked = set(obstacles)
    seen = {snake[0]: 0}
    fr, t = [snake[0]], 0
    while fr:
        t += 1
        nxt = []
        for c in fr:
            for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                m = (c[0] + dx, c[1] + dy)
                if not (0 <= m[0] < W and 0 <= m[1] < H) or m in seen or m in blocked:
                    continue
                if t == 1 and n > 1 and m == snake[1]:
                    continue
                if t < ct.get(m, 0):
                    continue
                seen[m] = t
                nxt.append(m)
        fr = nxt
    return seen.get(target)


def decide(snake, heading, **kw):
    c = FlowCore()
    kw.setdefault("tick_s", 0.18)
    kw.setdefault("now", 1.0)
    d = c.decide(W, H, snake, heading, **kw)
    return c, d


def rand_state(rng):
    """A random self-avoiding snake of length 3-30 and a food cell off it."""
    while True:
        n = rng.randint(3, 30)
        head = (rng.randrange(W), rng.randrange(H))
        body = [head]
        ok = True
        while len(body) < n:
            x, y = body[-1]
            opts = [(x + dx, y + dy) for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0))
                    if 0 <= x + dx < W and 0 <= y + dy < H and (x + dx, y + dy) not in body]
            if not opts:
                ok = False
                break
            body.append(rng.choice(opts))
        if not ok:
            continue
        dx, dy = body[0][0] - body[1][0], body[0][1] - body[1][1]
        hd = {(0, -1): "u", (1, 0): "r", (0, 1): "d", (-1, 0): "l"}[(dx, dy)]
        free = [(x, y) for x in range(W) for y in range(H) if (x, y) not in body]
        return body, hd, rng.choice(free)


# ------------------------------------------------------------------------------------------- a. shortest route
class Defaults(unittest.TestCase):
    def test_shipped_switches(self):
        p = CoreParams()
        # v18.6d (direct routes): the escape-only shortest route and the shortest order are on; no item is left on
        # purpose (no combo skip, no meal-timing wait)
        self.assertTrue(p.short_route and flow_core.SHORT_ROUTE_V18H)
        self.assertTrue(p.short_order and flow_core.SHORT_ORDER_V18H)
        self.assertFalse(p.short_safe or flow_core.SHORT_SAFE_V18H)
        self.assertFalse(p.combo or p.meal_timing or p.combo_x50 or p.triple_bank)
        # v18.7: MEAL_GUARD_OFF_V18I turns the level-end meal guard off (MEAL_GUARD_V18D itself is unchanged)
        self.assertTrue(flow_core.SPEED_NEVER_L5_V18D and flow_core.MEAL_GUARD_V18D)
        self.assertEqual(p.meal_guard, not flow_core.MEAL_GUARD_OFF_V18I)
        self.assertEqual(p.short_order_gain, 2)
        self.assertEqual((p.combo_x50, p.triple_bank), (flow_core.COMBO_X50_V18G, flow_core.TRIPLE_BANK_V18G))
        from arena_bot import appinfo
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6, v19.5, v19.4, v19.3, v19.2, v19.1, v19, v18.7)


class ShortRoute(unittest.TestCase):
    """The escape-only shortest route (SHORT_ROUTE_V18H on, SHORT_SAFE_V18H off): off in v18.6, kept testable."""

    def setUp(self):
        switch(self, flow_core, "SHORT_ROUTE_V18H", True)
        switch(self, flow_core, "SHORT_SAFE_V18H", False)

    def test_straight_food_is_the_shortest(self):
        c, d = decide([(5, 5), (4, 5), (3, 5)], "r", food=[(12, 5)], level=2)
        self.assertEqual((d.mode, d.kind, c.route.moves), ("route", "food", 7))

    def test_random_states_take_the_shortest_route(self):
        """On random boards the route to the only food is nearly always the time-aware shortest path (longer only when
        the shortest fails the escape check, or for a robust-2 route at most 2 moves longer), and far more often
        shorter than the v18.5 rule set's route than longer."""
        rng = random.Random(1806)
        eq = n = longer_than_old = shorter_than_old = 0
        for _ in range(250):
            body, hd, food = rand_state(rng)
            c, d = decide(body, hd, food=[food], level=3)
            if d.mode != "route" or c.route is None:
                continue
            n += 1
            b = bfs(body, food)
            self.assertGreaterEqual(c.route.moves, b)
            eq += c.route.moves == b
            c0 = FlowCore(CoreParams(short_route=False, short_order=False))
            d0 = c0.decide(W, H, body, hd, food=[food], level=3, tick_s=0.18, now=1.0)
            if d0.mode == "route" and c0.route is not None:
                longer_than_old += c.route.moves > c0.route.moves
                shorter_than_old += c.route.moves < c0.route.moves
        self.assertGreater(n, 150)
        self.assertGreaterEqual(eq / n, 0.90)
        self.assertGreater(shorter_than_old, 3 * max(1, longer_than_old))

    def test_l5_corner_food_taken(self):
        """Survival (L5): a corner food has only wall exits (robust 1). v18.5 needs robust 2 there and circles; v18.6
        takes the shortest route, which leaves by the turn out of the corner."""
        snake = [(15, 3), (14, 3), (13, 3)]
        c, d = decide(snake, "r", food=[(20, 0)], level=5)
        self.assertEqual(d.mode, "route")
        self.assertEqual(c.route.moves, bfs(snake, (20, 0)))
        switch(self, flow_core, "SHORT_ROUTE_V18H", False)
        c0, d0 = decide(snake, "r", food=[(20, 0)], level=5)
        self.assertTrue(d0.mode != "route" or c0.route.moves > c.route.moves)

    def test_no_escape_rejected(self):
        """A food at the bottom of a one-cell pocket closed by the body (the tail far away): after the pickup no move
        reaches the tail or room for the body, so that arrival is rejected."""
        # the body walls a pocket at (10, 10): cells around it are body except the entry from (10, 9)
        snake = [(10, 8), (11, 8), (11, 9), (11, 10), (11, 11), (10, 11), (9, 11), (9, 10), (9, 9), (9, 8), (9, 7),
                 (9, 6), (9, 5), (9, 4), (9, 3), (9, 2)]
        c = FlowCore()
        g = grid_of(W, H)
        w = World(g, set(), {idx((10, 10))}, set())
        body = tuple(idx(x) for x in snake)
        states = c._replay(w, body, 0, [2, 2])          # down, down: (10, 9) then the food (10, 10)
        self.assertIsNotNone(states)
        self.assertEqual(c._end_short(w, states, [2, 2]), (False, 0))
        c2, d = decide(snake, "d", food=[(10, 10)], level=3)
        self.assertFalse(d.mode == "route" and d.kind == "food" and c2.route.moves == 2)

    def test_escape_is_tail_or_area(self):
        g = grid_of(W, H)
        c = FlowCore()
        body = tuple(idx((x, 5)) for x in range(10, 4, -1))
        self.assertTrue(c._escape(World(g, set(), set(), set()), body, 0))          # an open board
        # a 4-long snake filling a closed 2 x 2 room: the only free move is the cell the tail leaves
        obst = {idx(x) for x in [(0, 2), (1, 2), (2, 0), (2, 1)]}
        body2 = (idx((0, 0)), idx((1, 0)), idx((1, 1)), idx((0, 1)))
        self.assertFalse(c._escape(World(g, obst, set(), set()), body2, 0))
        # a 3 x 2 room with the tail inside: the tail is reachable (time-aware)
        obst3 = {idx(x) for x in [(2, 0), (2, 1), (2, 2), (0, 3), (1, 3)]}
        body3 = (idx((0, 1)), idx((0, 0)), idx((1, 0)), idx((1, 1)))
        self.assertTrue(c._escape(World(g, obst3, set(), set()), body3, 0))

    def test_longer_only_when_the_shortest_fails(self):
        """A route longer than the time-aware distance is rare, and then every shorter candidate of the moves-first
        search failed the escape check, the replay or the robustness floor."""
        rng = random.Random(42)
        n = longer = 0
        for _ in range(300):
            body, hd, food = rand_state(rng)
            c, d = decide(body, hd, food=[food], level=3)
            if d.mode != "route":
                continue
            n += 1
            if c.route.moves == bfs(body, food):
                continue
            longer += 1
            w, b, pend = c._wb
            h0 = flow_core.DIRS.index(hd)
            sr = c._search(w, b, pend, h0, set(), frozenset({idx(food)}), scale=c.p.short_scale)
            for cost, dirs, cells, t, _we in c._paths_to(w, sr, idx(food), None):
                if t >= c.route.moves:
                    continue
                states = c._replay(w, b, pend, dirs)
                if states is None:
                    continue
                ok, cap = c._end_short(w, states, dirs)
                lvl = min(c._robust(w, b, pend, h0, dirs, states)[0], cap)
                # failed, or robust 1 and swapped for a robust-2+ route at most short_robust_extra moves longer
                self.assertTrue(not ok or lvl < 1 or (lvl == 1 and c.route.level >= 2
                                                      and c.route.moves <= t + c.p.short_robust_extra))
        self.assertGreater(n, 150)
        self.assertLess(longer / n, 0.10)

    def test_switch_off_is_v18_5(self):
        switch(self, flow_core, "SHORT_ROUTE_V18H", False)
        switch(self, flow_core, "SHORT_ORDER_V18H", False)
        c, d = decide([(5, 5), (4, 5), (3, 5)], "r", food=[(12, 5)], level=2)
        self.assertEqual(d.kind, "food")
        self.assertNotIn("short_orders", c.stats)
        self.assertNotIn("(order", d.reason)


class SafeShortRoute(unittest.TestCase):
    """SHORT_ROUTE_V18H with SHORT_SAFE_V18H (off in v18.6): v18.5's tests decide which routes are safe, the shortest
    of those is taken."""

    def setUp(self):
        switch(self, flow_core, "SHORT_ROUTE_V18H", True)
        switch(self, flow_core, "SHORT_SAFE_V18H", True)

    def test_l5_corner_food_keeps_the_v18_5_floor(self):
        snake = [(15, 3), (14, 3), (13, 3)]
        c, d = decide(snake, "r", food=[(20, 0)], level=5)
        self.assertTrue(d.mode != "route" or c.route.level >= 2)

    def test_straight_food(self):
        c, d = decide([(5, 5), (4, 5), (3, 5)], "r", food=[(12, 5)], level=2)
        self.assertEqual((d.mode, d.kind, c.route.moves), ("route", "food", 7))


# ------------------------------------------------------------------------------------------- b. order
class ShortOrder(unittest.TestCase):
    """SHORT_ORDER_V18H on v18.5's per-target routes (off in v18.6)."""
    SNAKE = [(5, 5), (4, 5), (3, 5)]

    def setUp(self):
        switch(self, flow_core, "SHORT_ORDER_V18H", True)

    def test_food_on_the_way_first(self):
        c, d = decide(self.SNAKE, "r", food=[(7, 5)], items={(15, 5): ("extra10", 8.0)}, level=2, score=50,
                      hud_score=50)
        self.assertEqual(d.kind, "food")
        self.assertIn("(order food, extra10", d.reason)

    def test_v18_5_takes_the_item_first(self):
        switch(self, flow_core, "SHORT_ROUTE_V18H", False)
        switch(self, flow_core, "SHORT_ORDER_V18H", False)
        c, d = decide(self.SNAKE, "r", food=[(7, 5)], items={(15, 5): ("extra10", 8.0)}, level=2, score=50,
                      hud_score=50)
        self.assertEqual(d.kind, "extra10")

    def test_item_first_when_shorter(self):
        c, d = decide(self.SNAKE, "r", food=[(15, 12)], items={(8, 5): ("triple", 8.0)}, level=2)
        self.assertEqual(d.kind, "triple")
        self.assertIn("(order triple, food", d.reason)

    def test_expiring_item_first(self):
        """Food first would be shorter in total, but the item would expire on the way: the item goes first."""
        items = {(12, 5): ("extra50", 1.9)}
        c, d = decide(self.SNAKE, "r", food=[(3, 9)], items=items, level=2, score=50, hud_score=50)
        self.assertEqual(d.kind, "extra50")
        # with the same item long-lived the food is first (shorter both-collected total)
        c2, d2 = decide([(5, 5), (4, 5), (3, 5)], "d", food=[(5, 8)], items={(12, 3): ("extra50", 8.0)}, level=2,
                        score=50, hud_score=50)
        self.assertEqual(d2.kind, "food")

    def test_no_order_switch_keeps_the_tier_order(self):
        switch(self, flow_core, "SHORT_ORDER_V18H", False)
        c, d = decide(self.SNAKE, "r", food=[(7, 5)], items={(15, 5): ("extra10", 8.0)}, level=2, score=50,
                      hud_score=50)
        self.assertEqual(d.kind, "extra10")

    def test_left_out_item_rechecked(self):
        """An item too far for its life is left out of the plan; once it becomes reachable in time the kept food route
        gives way (the re-check of the left-out targets, once per head cell)."""
        c = FlowCore()
        snake = [(2, 2), (1, 2), (0, 2)]
        d = c.decide(W, H, snake, "r", food=[(0, 13)], items={(19, 12): ("triple", 3.0)}, level=2, tick_s=0.18, now=1.0)
        self.assertEqual(d.kind, "food")
        self.assertIn(idx((19, 12)), c._short_miss)
        # now in time only when taken first (the food first would make it late): the kept food route gives way
        snake2 = [(3, 2), (2, 2), (1, 2)]
        d2 = c.decide(W, H, snake2, "r", food=[(0, 13)], items={(19, 12): ("triple", 6.0)}, level=2, tick_s=0.18,
                      now=1.2)
        self.assertEqual(d2.kind, "triple")


# ------------------------------------------------------------------------------------------- kept rules
class KeptRules(unittest.TestCase):
    def test_no_lightning_l4_l5(self):
        for lv in (4, 5):
            c, d = decide([(5, 5), (4, 5), (3, 5)], "r", food=[(15, 10)], items={(7, 5): ("speed", 8.0)}, level=lv)
            self.assertEqual(d.kind, "food", lv)
            self.assertNotIn(7, [x for x, y in d.path if y == 5][:2])

    def test_lightning_gate_l1_l3(self):
        c = FlowCore()
        c._timing = dict(latency_ms=90.0, jitter_ms=5.0)
        d = c.decide(W, H, [(5, 5), (4, 5), (3, 5)], "r", food=[(15, 10)], items={(7, 5): ("speed", 8.0)}, level=1,
                     tick_s=0.19, now=1.0)
        self.assertEqual(d.kind, "speed")
        c = FlowCore()
        c._timing = dict(latency_ms=125.0, jitter_ms=15.0)        # no reaction margin at the boosted tick
        d = c.decide(W, H, [(5, 5), (4, 5), (3, 5)], "r", food=[(15, 10)], items={(7, 5): ("speed", 8.0)}, level=3,
                     tick_s=0.17, now=1.0)
        self.assertEqual(d.kind, "food")

    def test_helmet_taken(self):
        c, d = decide([(5, 5), (4, 5), (3, 5)], "r", food=[(15, 10)], items={(8, 5): ("shield", 8.0)}, level=4)
        self.assertEqual(d.kind, "shield")

    def test_snowflake_still_an_obstacle(self):
        c, d = decide([(5, 5), (4, 5), (3, 5)], "r", food=[(9, 5)], items={(7, 5): ("freeze", 8.0)}, level=2)
        self.assertEqual(d.kind, "food")
        self.assertNotIn((7, 5), d.path)

    def test_l5_floors(self):
        """Shipped: v18.5's survival floor (robust 2 in L5); the escape-only route switch lowers it to 1, and its
        safe variant (SHORT_SAFE_V18H) keeps it."""
        switch(self, flow_core, "SHORT_ROUTE_V18H", False)
        c = FlowCore()
        c._sv = 2
        self.assertEqual(c._min_level("food", 5, frozenset()), 2)
        switch(self, flow_core, "SHORT_ROUTE_V18H", True)
        switch(self, flow_core, "SHORT_SAFE_V18H", True)
        c = FlowCore()
        c._sv = 2
        self.assertEqual(c._min_level("food", 5, frozenset()), 2)
        switch(self, flow_core, "SHORT_SAFE_V18H", False)
        c = FlowCore()
        c._sv = 2
        self.assertEqual(c._min_level("food", 5, frozenset()), 1)
        self.assertEqual(c._min_level("food", 5, frozenset({5})), 0)
        self.assertEqual(c._min_level("triple", 5, frozenset()), 1)
        c._sv = 0
        self.assertEqual(c._min_level("triple", 5, frozenset()), 0)


# ------------------------------------------------------------------------------------------- controller / timing fixes
from arena_bot import controller as CT  # noqa: E402
from arena_bot import flow_timing as FT  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402


def gs(snake, heading=D.RIGHT, obst=(), turn_seen=False):
    return GameState(21, 14, tuple(snake), frozenset(), frozenset(obst), heading, turn_seen=turn_seen)


class CorePairLate(unittest.TestCase):
    """FLOW_CORE_PAIR_LATE_V18H (regress.md 4.1, live 182957 / 201941 / 202924): along row 12 to the right, the core
    pair turns d at (19, 12) and r at (19, 13). The first key one cell late turns at (20, 12) and the chained r then
    acts at (20, 13), into the border."""

    # the chain forecast: one cell after the planned turn cell (19, 12), heading d
    FC = gs([(19, 13), (19, 12), (18, 12), (17, 12), (16, 12)], heading=D.DOWN)

    def test_border_pair_held(self):
        self.assertFalse(Controller._flow_pair_late_ok(self.FC, D.DOWN, D.RIGHT, D.RIGHT))
        self.assertFalse(Controller._flow_pair_late_ok(self.FC, D.DOWN, D.RIGHT))      # heading from the body

    def test_open_pair_passes(self):
        fc = gs([(10, 6), (10, 5), (9, 5), (8, 5)], heading=D.DOWN)
        self.assertTrue(Controller._flow_pair_late_ok(fc, D.DOWN, D.RIGHT))
        self.assertTrue(Controller._flow_pair_late_ok(fc, D.DOWN, D.LEFT))              # a U-turn pair

    def test_late_impossible_at_the_wall(self):
        # the turn cell is in the last column: one more cell along the heading is the wall, the server holds it
        fc = gs([(20, 6), (20, 5), (19, 5), (18, 5)], heading=D.DOWN)
        self.assertTrue(Controller._flow_pair_late_ok(fc, D.DOWN, D.LEFT))

    def test_body_and_obstacle_count(self):
        fc = gs([(10, 6), (10, 5), (9, 5), (8, 5)], heading=D.DOWN, obst=[(12, 6)])
        self.assertFalse(Controller._flow_pair_late_ok(fc, D.DOWN, D.RIGHT))

    def test_chain_late_safe_no_longer_passes_the_wall(self):
        self.assertFalse(Controller._flow_chain_late_safe(self.FC, D.DOWN, D.RIGHT))
        switch(self, CT, "FLOW_CORE_PAIR_LATE_V18H", False)
        self.assertTrue(Controller._flow_chain_late_safe(self.FC, D.DOWN, D.RIGHT))

    def test_wired_into_the_core_chain_path(self):
        import inspect
        src = inspect.getsource(Controller._flow_v2_decide)
        i = src.index("ok=self._flow_core_chain_ok(plan,d1)")
        j = src.index("'Chained turn (core route) · '")
        part = src[i:j]
        self.assertIn("FLOW_CORE_PAIR_LATE_V18H", part)
        self.assertIn("_flow_pair_late_ok", part)
        self.assertIn("_flow_chain_allowed", part)
        self.assertTrue(CT.FLOW_CORE_PAIR_LATE_V18H)


class EarlyConfirm(unittest.TestCase):
    """EARLY_CONFIRM_V18H (regress.md 4.2, live 035514): the head at (7, 2) moving u, the key r planned for (7, 0).
    The client draws the head heading r while it is still in (7, 1): that is not graded early; the next cell decides."""

    def run_to(self, tm, cells, t, heading=D.UP, **kw):
        sn = None
        for c in cells:
            sn = [c] + [(c[0], c[1] + k) for k in range(1, 4)]
            tm.observe(gs(sn, heading=heading, **kw), t, progress=0.0)
            t += 0.16
        return sn, t

    def timing(self):
        tm = FT.FlowTiming(use_store=False, seed_tick_ms=160, seed_latency_ms=85)
        tm._tick = 160.0
        return tm

    def setup_key(self, tm):
        sn, t = self.run_to(tm, [(7, 5), (7, 4), (7, 3), (7, 2)], 10.0)
        t -= 0.14                               # 20 ms after the head reached (7, 2)
        tm.last_horizon = 2                     # the key acts two cells on, at (7, 0)
        tm.command_sent(D.RIGHT, gs(sn, heading=D.UP), t, planned=(7, 0))
        return t

    def test_heading_read_early_stays_in_flight(self):
        tm = self.timing()
        t = self.setup_key(tm)
        # the head moves into (7, 1) along u, drawn heading r (turn_seen read): provisional
        tm.observe(gs([(7, 1), (7, 2), (7, 3), (7, 4)], heading=D.RIGHT, turn_seen=True), t + 0.15, progress=0.0)
        self.assertIsNotNone(tm._pending_dir)
        self.assertEqual(tm.early, 0)
        tm.observe(gs([(7, 1), (7, 2), (7, 3), (7, 4)], heading=D.RIGHT, turn_seen=True), t + 0.18, progress=0.2)
        self.assertIsNotNone(tm._pending_dir)
        self.assertEqual(tm.early, 0)
        # the real turn at the planned cell: a hit
        tm.observe(gs([(7, 0), (7, 1), (7, 2), (7, 3)], heading=D.RIGHT, turn_seen=True), t + 0.31, progress=0.0)
        self.assertIsNone(tm._pending_dir)
        self.assertEqual((tm.early, tm.hits), (0, 1))
        self.assertEqual(tm.early_unconfirmed, 1)

    def test_real_early_still_graded(self):
        tm = self.timing()
        t = self.setup_key(tm)
        tm.observe(gs([(7, 1), (7, 2), (7, 3), (7, 4)], heading=D.RIGHT, turn_seen=True), t + 0.15, progress=0.0)
        self.assertIsNotNone(tm._pending_dir)
        # the head leaves (7, 1) along r: the turn was there, one cell early
        tm.observe(gs([(8, 1), (7, 1), (7, 2), (7, 3)], heading=D.RIGHT), t + 0.31, progress=0.0)
        self.assertIsNone(tm._pending_dir)
        self.assertEqual(tm.early, 1)

    def test_switch_off_grades_early_at_once(self):
        switch(self, FT, "EARLY_CONFIRM_V18H", False)
        tm = self.timing()
        t = self.setup_key(tm)
        tm.observe(gs([(7, 1), (7, 2), (7, 3), (7, 4)], heading=D.RIGHT, turn_seen=True), t + 0.15, progress=0.0)
        self.assertIsNone(tm._pending_dir)
        self.assertEqual(tm.early, 1)

    def test_on_time_landing_unchanged(self):
        tm = self.timing()
        t = self.setup_key(tm)
        tm.observe(gs([(7, 1), (7, 2), (7, 3), (7, 4)], heading=D.UP), t + 0.15, progress=0.0)
        self.assertIsNotNone(tm._pending_dir)
        tm.observe(gs([(7, 0), (7, 1), (7, 2), (7, 3)], heading=D.RIGHT, turn_seen=True), t + 0.31, progress=0.0)
        self.assertIsNone(tm._pending_dir)
        self.assertEqual((tm.early, tm.hits, getattr(tm, "early_unconfirmed", 0)), (0, 1, 0))


if __name__ == "__main__":
    unittest.main()
