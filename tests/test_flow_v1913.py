"""v19.13 Part A: Script-mode restart efficiency.

* A1 restart threshold: 500 supported, the default held at 300 (flow_combo.RESTART_THR_V1910), compared with the
  projection (2 s0 with the x2 still open).
* A2 the verdict when the round's first triple SPAWNS (FlowDirectState.RESTART_AT_SPAWN_V1913), and an abandon that
  does not cross the triple (DirectFlowController.CRASH_AVOID_TRIPLE_V1913, Controller._v1910_crash_dir ``avoid``).
* A3 the snowflake before the first triple (DirectFlowController.FREEZE_TAKE_V1913, flow_simple plan(take_freeze=)),
  no key while frozen (FREEZE_HOLD_V1913).
* A4 the server's spawn counts: T10 = 10 triples spawned and none on the board (FlowDirectState.T10_SPAWNS_V1913),
  snowflakes left (cap 3).

Messages follow the client schema (as tests/test_flow_v1911.py). No Qt, no input, no network.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

from arena_bot import appinfo  # noqa: E402
from arena_bot import flow_combo as fc  # noqa: E402
from arena_bot import flow_simple as fs  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.direct.flow_bot import DirectFlowController  # noqa: E402
from arena_bot.direct.flow_state import COLS, ROWS, FlowDirectState  # noqa: E402

SNAKE = [(5, 7), (4, 7), (3, 7)]
X50, X10, X3 = "extra50Points", "extra10Points", "triplePoints"


def xy(cells):
    return [{"x": x, "y": y} for x, y in cells]


def out_prepare(level=1):
    return {"type": "prepareLevel", "level": level}


def prepared(snake=SNAKE, food=(15, 2), obstacles=(), duration_ms=60000, level=1):
    return {"event": "levelPrepared", "snake": xy(snake), "food": {"x": food[0], "y": food[1]},
            "obstacles": xy(obstacles), "levelDuration": duration_ms, "level": level}


def tick(snake=SNAKE, direction="right", effects=None, tick_ms=150, remaining=None):
    m = {"event": "gameTick", "snake": xy(snake), "direction": direction, "tickMs": tick_ms,
         "activeEffects": effects or {}, "serverTs": 1_000_000}
    if remaining is not None:
        m["timeRemaining"] = remaining
    return m


def food(score, snake=SNAKE, nxt=(15, 2), item=None, counts=None):
    m = {"event": "foodEaten", "snake": xy(snake), "food": {"x": nxt[0], "y": nxt[1]}, "totalScore": score}
    if item:
        m["superFood"] = {"x": item[0][0], "y": item[0][1], "type": item[1]}
    if counts is not None:
        m["superFoodCounts"] = counts
    return m


def super_eaten(kind, score, slots, snake=SNAKE):
    return {"event": "superFoodEaten", "superFood": {"type": kind}, "snake": xy(snake), "totalScore": score,
            "comboSlots": list(slots)}


def fresh_state():
    st = FlowDirectState()
    st.feed(out_prepare(), 1.0, outgoing=True)
    st.feed(prepared(), 1.0)
    st.feed({"event": "levelStarted"}, 1.01)
    st.feed(tick(), 1.2)
    return st


class _Settings:
    """A private settings.json (the gate threshold), never the real one."""

    def setUp(self):
        self._dir = tempfile.mkdtemp()
        self._env = os.environ.get(appinfo.SETTINGS_ENV)
        os.environ[appinfo.SETTINGS_ENV] = os.path.join(self._dir, "settings.json")
        self._sw = (Controller.RESTART_GATE_V1910, Controller.RESTART_LOG_V1910)

    def tearDown(self):
        Controller.RESTART_GATE_V1910, Controller.RESTART_LOG_V1910 = self._sw
        if self._env is None:
            os.environ.pop(appinfo.SETTINGS_ENV, None)
        else:
            os.environ[appinfo.SETTINGS_ENV] = self._env

    def threshold(self, v):
        appinfo.save_settings({"snake_restart_threshold": v})


class Switch:
    """Set class attributes for one test and restore them."""

    def __init__(self, obj, **kw):
        self.obj, self.kw, self.old = obj, kw, {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.old[k] = getattr(self.obj, k)
            setattr(self.obj, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            setattr(self.obj, k, v)
        return False


# ------------------------------------------------------------------------------------------------ A1 threshold
class TestThreshold(_Settings, unittest.TestCase):
    def test_threshold_500_in_effective_points(self):
        self.assertEqual(fc.RESTART_THR_V1910, 300)                      # 500 is supported
        self.assertEqual(fc.restart_projection(250, "open"), 500)        # the x2 still to come: 2 s0
        self.assertEqual(fc.restart_projection(250, "done"), 250)
        st = fresh_state()
        st.feed(food(249), 1.5)
        st.feed(super_eaten(X3, 3 * 249, [None, None, None]), 2.0)       # s0 249, combo open -> 498 < 500
        self.assertEqual(st.restart_verdict(500)[:2], ("abandon", 498))
        st2 = fresh_state()
        st2.feed(food(250), 1.5)
        st2.feed(super_eaten(X3, 3 * 250, [None, None, None]), 2.0)
        self.assertEqual(st2.restart_verdict(500)[:2], ("keep", 500))

    def test_controller_reads_default_and_settings_override(self):
        c = DirectFlowController()
        self.assertEqual(c.restart_threshold(), 300)
        self.threshold(500)
        c2 = DirectFlowController()
        self.assertEqual(c2.restart_threshold(), 500)


# ------------------------------------------------------------------------------------------------ A2 spawn verdict
class TestSpawnVerdict(unittest.TestCase):
    def test_spawn_records_s0_after_the_meal(self):
        st = fresh_state()
        st.feed(food(40, item=((9, 3), X3)), 2.0)
        self.assertEqual(st.t1_spawn, (2.0, 40, "open"))
        self.assertIsNone(st.t1)
        st.feed(food(41, item=((9, 3), X3)), 2.5)                        # the same item repeated: unchanged
        self.assertEqual(st.t1_spawn, (2.0, 40, "open"))

    def test_abandon_keep_and_borderline_at_spawn(self):
        st = fresh_state()
        st.feed(food(40, item=((9, 3), X3)), 2.0)
        v, proj, why = st.restart_verdict(500)
        self.assertEqual((v, proj), ("abandon", 80))
        self.assertIn("spawned", why)
        st = fresh_state()
        st.feed(food(250, item=((9, 3), X3)), 2.0)
        self.assertEqual(st.restart_verdict(500)[:2], ("keep", 500))
        st = fresh_state()
        st.feed(food(249, item=((9, 3), X3)), 2.0)                       # 498 now, 502 with two more foods
        self.assertEqual(st.restart_verdict(500), (None, None, ""))
        st.feed(super_eaten(X3, 3 * 249, [None, None, None]), 3.0)       # the pickup decides as before
        self.assertEqual(st.restart_verdict(500)[:2], ("abandon", 498))

    def test_done_combo_uses_s0(self):
        st = fresh_state()
        st.feed(super_eaten(X50, 300, [X50, X50, X50]), 1.5)
        st.feed(food(301, item=((9, 3), X3)), 2.0)
        self.assertEqual(st.t1_spawn[1:], (301, "done"))
        self.assertEqual(st.restart_verdict(500)[:2], ("abandon", 301))

    def test_switch_off_waits_for_the_pickup(self):
        with Switch(FlowDirectState, RESTART_AT_SPAWN_V1913=False):
            st = fresh_state()
            st.feed(food(40, item=((9, 3), X3)), 2.0)
            self.assertEqual(st.restart_verdict(500), (None, None, ""))

    def test_later_triples_do_not_set_a_spawn(self):
        st = fresh_state()
        st.feed(super_eaten(X3, 3, [None, None, None]), 1.5)
        st.feed(food(4, item=((9, 3), X3)), 2.0)
        self.assertIsNone(st.t1_spawn)


class TestSpawnAbandon(_Settings, unittest.TestCase):
    def test_abandon_at_spawn_turns_away_from_the_triple(self):
        # heading right at (5, 7): the nearest fatal cell is the bottom wall (7 rows down: (5, 13) is the last row);
        # with the triple at (5, 10) on that way, the crash goes up (the top wall, 7 cells) instead
        want = Controller._v1910_crash_dir(COLS, ROWS, tuple(SNAKE), "r", frozenset(), False)
        self.assertEqual(want[0], "d")
        alt = Controller._v1910_crash_dir(COLS, ROWS, tuple(SNAKE), "r", frozenset(), False, frozenset({(5, 10)}))
        self.assertEqual(alt[0], "u")
        self.assertNotIn((5, 10), alt[2])
        c = DirectFlowController(observes_outgoing=False)
        c.on_message(out_prepare(), 1.0, outgoing=True)
        c.on_message(prepared(), 1.0)
        c.on_message({"event": "levelStarted"}, 1.01)
        c.on_message(tick(), 1.2)
        d = c.on_message(food(12, item=((5, 10), X3)), 1.3)
        self.assertIsNotNone(d)
        self.assertTrue(d.reason.startswith("restart gate: T1 spawned at s0 12"), d.reason)
        self.assertEqual(d.key, "u")
        self.assertEqual(c.verdict[1], "abandon")

    def test_avoid_switch_off_takes_the_nearest(self):
        with Switch(DirectFlowController, CRASH_AVOID_TRIPLE_V1913=False):
            c = DirectFlowController(observes_outgoing=False)
            c.on_message(out_prepare(), 1.0, outgoing=True)
            c.on_message(prepared(), 1.0)
            c.on_message({"event": "levelStarted"}, 1.01)
            c.on_message(tick(), 1.2)
            d = c.on_message(food(12, item=((5, 10), X3)), 1.3)
            self.assertEqual(d.key, "d")

    def test_no_way_around_falls_back_to_the_nearest(self):
        # every candidate way crosses an avoided cell: the plain nearest crash
        d = Controller._v1910_crash_dir(COLS, ROWS, tuple(SNAKE), "r", frozenset(), False,
                                        frozenset({(5, 10), (5, 4), (8, 7)}))
        self.assertIsNone(d[0])
        c = DirectFlowController(observes_outgoing=False)
        st = c.state
        st.feed(out_prepare(), 1.0, outgoing=True)
        st.feed(prepared(), 1.0)
        st.feed({"event": "levelStarted"}, 1.01)
        st.feed(tick(), 1.2)
        st.feed(food(12, item=((5, 10), X3)), 1.3)
        g = c._restart_gate(1.3)
        self.assertEqual(g.key, "u")


# ------------------------------------------------------------------------------------------------ A3 snowflake
class TestFreezeTarget(unittest.TestCase):
    def test_planner_blocks_unless_take_freeze(self):
        body = [(5, 7), (4, 7), (3, 7)]
        p = fs.plan(COLS, ROWS, body, "r", food=[(15, 2)], items={(8, 7): "freeze"}, level=1, tick_s=0.19)
        self.assertNotIn("freeze", p.kinds)
        self.assertNotIn((8, 7), p.path[:5])
        p2 = fs.plan(COLS, ROWS, body, "r", food=[(15, 2)], items={(8, 7): "freeze"}, level=1, tick_s=0.19,
                     take_freeze=True)
        self.assertEqual(p2.kinds, ("freeze",))               # the freeze is the last target (alone)
        self.assertEqual(p2.direction, "r")
        self.assertEqual(fs._TAKE_FREEZE, False)               # restored after the call

    def test_freeze_needs_a_straight_move_after(self):
        # the snowflake at (20, 7) with the snake heading right along row 7: after the freeze the straight move is the
        # wall; the only route to it ends heading right -> not a target
        body = [(16, 7), (15, 7), (14, 7)]
        p = fs.plan(COLS, ROWS, body, "r", food=[(2, 2)], items={(20, 7): "freeze"}, level=1, tick_s=0.19,
                    take_freeze=True)
        self.assertNotEqual(p.kinds[-1:], ("freeze",))

    def test_freeze_is_never_before_another_target(self):
        body = [(5, 7), (4, 7), (3, 7)]
        p = fs.plan(COLS, ROWS, body, "r", food=[(9, 7)], items={(7, 7): "freeze"}, level=1, tick_s=0.19,
                    take_freeze=True)
        for i, k in enumerate(p.kinds):
            if k == "freeze":
                self.assertEqual(i, len(p.kinds) - 1)

    def _ctrl(self, life_ms=8000):
        c = DirectFlowController(observes_outgoing=False)
        c.on_message(out_prepare(), 1.0, outgoing=True)
        c.on_message(prepared(), 1.0)
        c.on_message({"event": "levelStarted"}, 1.01)
        c.on_message(tick(remaining=50000), 1.2)
        m = food(1, item=((8, 7), "slowDown"))
        m["superFood"]["expiresInMs"] = life_ms
        c.on_message(m, 1.3)
        return c

    def test_controller_takes_a_near_snowflake_before_t1(self):
        c = self._ctrl()
        st = c.state
        self.assertTrue(c._take_freeze(st.snake, st.direction, 0, st.items(1.3), st.life(1.3), 0.15, False, 1.3))
        d = c.on_message(tick([(6, 7), (5, 7), (4, 7)], remaining=49800), 1.45)
        self.assertEqual(d.plan.kinds, ("freeze",))
        self.assertGreaterEqual(c.stats.freeze_targets, 1)

    def test_controller_leaves_it_when_the_block_is_shorter(self):
        c = self._ctrl(life_ms=5200)                            # 3 moves x 0.15 + 5 + 0.5 > 5.2 s left
        st = c.state
        self.assertFalse(c._take_freeze(st.snake, st.direction, 0, st.items(1.3), st.life(1.3), 0.15, False, 1.3))

    def test_not_after_the_first_triple_or_switched_off(self):
        c = self._ctrl()
        st = c.state
        args = (st.snake, st.direction, 0, st.items(1.3), st.life(1.3), 0.15, False, 1.3)
        with Switch(DirectFlowController, FREEZE_TAKE_V1913=False):
            self.assertFalse(c._take_freeze(*args))
        st.eaten["triplePoints"] = 1
        self.assertFalse(c._take_freeze(*args))

    def test_no_key_while_frozen(self):
        c = self._ctrl()
        d = c.on_message(tick([(6, 7), (5, 7), (4, 7)], effects={"slowDown": 3000}), 2.0)
        self.assertIsNone(d.key)
        self.assertIn("frozen", d.reason)
        with Switch(DirectFlowController, FREEZE_HOLD_V1913=False):
            c2 = self._ctrl()
            d2 = c2.on_message(tick([(6, 7), (5, 7), (4, 7)], effects={"slowDown": 3000}), 2.0)
            self.assertNotIn("frozen", d2.reason)


# ------------------------------------------------------------------------------------------------ A4 spawn counts
class TestSpawnCounts(unittest.TestCase):
    def test_t10_by_spawns(self):
        st = fresh_state()
        st.eaten["triplePoints"] = 9
        st.feed(food(10, item=((9, 3), X3), counts={X3: 10}), 2.0)
        self.assertEqual(st.triples_spawned, 10)
        self.assertFalse(st.t10)                                 # the 10th is still on the board
        st.feed({"event": "superFoodExpired", "snake": xy(SNAKE)}, 10.0)
        self.assertTrue(st.t10)                                  # burned: no 11th can come
        with Switch(FlowDirectState, T10_SPAWNS_V1913=False):
            self.assertFalse(st.t10)

    def test_counts_never_go_down_and_snowflakes_left(self):
        st = fresh_state()
        self.assertEqual(st.slowdowns_left, 3)
        st.feed(food(1, counts={"slowDown": 2, X3: 1}), 2.0)
        st.feed(food(2, counts={"slowDown": 1}), 3.0)            # an older count never lowers it
        self.assertEqual(st.spawn_counts["slowDown"], 2)
        self.assertEqual(st.slowdowns_left, 1)
        st.feed(food(3, counts={"slowDown": 3}), 4.0)
        self.assertEqual(st.slowdowns_left, 0)

    def test_survive_and_clock_follow_spawn_t10(self):
        with Switch(DirectFlowController, T10_PLAY_ON=False, MIRROR_CONTROLLER_POLICY=False, T10_SURVIVE=True):
            c = DirectFlowController()
            st = c.state
            st.feed(out_prepare(), 1.0, outgoing=True)
            st.feed(prepared(duration_ms=120000, level=3), 1.0)
            st.feed({"event": "levelStarted"}, 1.01)
            st.feed(super_eaten(X50, 150, [X50, X50, X50]), 1.1)
            st.feed(tick(remaining=5000), 1.2)
            st.eaten["triplePoints"] = 9
            self.assertFalse(c.modes()[1])
            st.feed(food(20, counts={X3: 10}), 1.3)
            self.assertTrue(c.t10_state())
            self.assertTrue(c.modes()[1])
            clk, _b, _c = c._vision_inputs(1.3, False)
            self.assertIsNone(clk)                               # no level-end guard in the end game


# ------------------------------------------------------------------------------------------------ B play-on plans
class TestPlayOnPlanner(unittest.TestCase):
    BODY = [(5, 5), (4, 5), (3, 5)]

    def test_late_fatal_turn_is_avoided(self):
        # the shortest route turns down at (8, 5); one cell late it turns at (9, 5) into the bar (9, 6)
        p = fs.plan(COLS, ROWS, self.BODY, "r", obstacles=[(9, 6)], food=[(8, 9)], level=3, tick_s=0.17)
        self.assertEqual(p.path[2:4], [(8, 5), (8, 6)])
        p2 = fs.plan(COLS, ROWS, self.BODY, "r", obstacles=[(9, 6)], food=[(8, 9)], level=3, tick_s=0.17,
                     playon=True)
        self.assertEqual(p2.mode, "route")
        self.assertEqual(len(p2.path), len(p.path))             # as short, only the late-safe turns
        self.assertNotIn((8, 6), p2.path)
        self.assertEqual((fs._PLAYON, fs._STRICT_KIND, fs._STRICT_LEGS), (False, "both", False))   # restored

    def test_late_kind_still_allows_early_fatal_turns(self):
        # Script keys never land early: "late" accepts a turn whose early copy is fatal, "both" does not
        old = fs._STRICT_KIND
        try:
            fs._STRICT_KIND = "late"
            board = fs.Board(COLS, ROWS, {(7, 6)})
            r_late = fs.leg(board, tuple(self.BODY), 0, "r", 2, (8, 9), prev_cell=(4, 5), strict=True)
            fs._STRICT_KIND = "both"
            r_both = fs.leg(board, tuple(self.BODY), 0, "r", 2, (8, 9), prev_cell=(4, 5), strict=True)
        finally:
            fs._STRICT_KIND = old
        self.assertIn((8, 6), r_late[1])                         # the turn at (8, 5): early copy (7, 6) is a bar
        self.assertNotIn((8, 6), r_both[1])

    def test_no_strict_route_falls_back_to_normal_legs(self):
        # a corridor: the only way to the food has a late-fatal turn -> the plan still routes (STRICT_RETRY_V1910)
        bars = [(x, 4) for x in range(3, 12)] + [(x, 6) for x in range(3, 9)] + [(9, 6), (10, 6)]
        p = fs.plan(COLS, ROWS, self.BODY, "r", obstacles=bars, food=[(8, 8)], level=5, tick_s=0.15, playon=True)
        self.assertIsNotNone(p.direction)

    def test_end_slack(self):
        calls = []
        real = fs.is_safe

        def rec(board, body, grow, heading=None, gap=fs.MIN_TURN_GAP):
            calls.append(grow)
            return real(board, body, grow, heading, gap)
        fs.is_safe = rec
        try:
            fs.plan(COLS, ROWS, self.BODY, "r", food=[(12, 5)], level=3, tick_s=0.17)
            normal = list(calls)
            del calls[:]
            fs.plan(COLS, ROWS, self.BODY, "r", food=[(12, 5)], level=3, tick_s=0.17, playon=True)
            po = list(calls)
        finally:
            fs.is_safe = real
        self.assertEqual(normal[0], fs.SAFE_MARGIN)              # the meal's growth is spent on the pickup move
        self.assertEqual(po[0], fs.PO_SLACK_V1913)

    def test_approach_fallback_heads_for_the_target(self):
        # a long snake: the target exists but no route ends tail-safe; play-on falls back toward it
        old = fs._PLAYON
        board = fs.Board(COLS, ROWS, set())
        body = tuple([(10, 7)] + [(x, 7) for x in range(9, 1, -1)])
        try:
            fs._PLAYON = True
            p = fs._fallback_v196(board, body, 0, "r", 2, {(18, 2): "food"}, "no safe route")
        finally:
            fs._PLAYON = old
        self.assertIn("toward the target", p.reason)
        self.assertIn(p.direction, ("r", "u"))
        p0 = fs._fallback_v196(board, body, 0, "r", 2, {(18, 2): "food"}, "no safe route")
        self.assertNotIn("toward the target", p0.reason)

    def test_switches_off_is_v1912(self):
        with Switch(fs, PO_STRICT_V1913="", PO_SLACK_V1913=0, PO_FB_LATE_V1913=False, PO_APPROACH_V1913=False):
            for food_, bars in (([(8, 9)], [(9, 6)]), ([(12, 5)], [])):
                a = fs.plan(COLS, ROWS, self.BODY, "r", obstacles=bars, food=food_, level=3, tick_s=0.17)
                b = fs.plan(COLS, ROWS, self.BODY, "r", obstacles=bars, food=food_, level=3, tick_s=0.17,
                            playon=True)
                self.assertEqual((a.direction, a.path, a.reason), (b.direction, b.path, b.reason))


class TestPlayOnWiring(unittest.TestCase):
    def _ctrl_t10(self):
        c = DirectFlowController()
        st = c.state
        st.feed(out_prepare(), 1.0, outgoing=True)
        st.feed(prepared(duration_ms=180000, level=5), 1.0)
        st.feed({"event": "levelStarted"}, 1.01)
        st.feed(super_eaten(X50, 150, [X50, X50, X50]), 1.1)
        st.eaten["triplePoints"] = 10
        return c

    def _kwargs(self, c, at=1.3):
        got = {}
        real = fs.plan

        def spy(*a, **kw):
            got.update(kw)
            return real(*a, **kw)
        fs.plan = spy
        try:
            c.on_message(tick(remaining=90000), at)
        finally:
            fs.plan = real
        return got

    def test_script_play_on_uses_playon_plans(self):
        with Switch(DirectFlowController, T10_PLAY_ON=True):
            kw = self._kwargs(self._ctrl_t10())
            self.assertTrue(kw["playon"])
            self.assertFalse(kw["survive"])
            with Switch(DirectFlowController, PLAYON_SAFE_V1913=False):
                self.assertFalse(self._kwargs(self._ctrl_t10())["playon"])

    def test_survive_is_not_playon(self):
        with Switch(DirectFlowController, T10_PLAY_ON=False):
            kw = self._kwargs(self._ctrl_t10())
            self.assertFalse(kw["playon"])

    def test_vision_defaults_inert_without_play_on(self):
        self.assertTrue(Controller.PLAYON_SAFE_V1913)
        self.assertEqual(Controller.PLAYON_STRICT_V1913, "both")
        self.assertFalse(Controller.PLAY_ON_V199)


# ------------------------------------------------------------------------------------------------ food first (levers)
class TestFoodFirst(unittest.TestCase):
    BODY = [(5, 5), (4, 5), (3, 5)]

    def _plans(self, food_, item):
        a = fs.plan(COLS, ROWS, self.BODY, "r", food=[food_], items={item: "extra50"}, level=1, tick_s=0.2)
        b = fs.plan(COLS, ROWS, self.BODY, "r", food=[food_], items={item: "extra50"}, level=1, tick_s=0.2,
                    food_first=True)
        return a, b

    def test_food_on_the_way_is_eaten_first(self):
        # (5, 8) lies on a shortest walk to (12, 9): the item-first legs step around it, food first does not
        a, b = self._plans((5, 8), (12, 9))
        self.assertEqual(a.targets, ((12, 9), (5, 8)))
        self.assertNotIn((5, 8), a.path[:a.path.index((12, 9))])
        self.assertEqual(b.targets, ((5, 8), (12, 9)))
        self.assertEqual(b.path.index((12, 9)), a.path.index((12, 9)))     # the item as soon as before
        self.assertEqual(fs._FOOD_FIRST, False)                            # restored

    def test_food_off_the_way_stays_last(self):
        for food_ in ((9, 6), (3, 9), (8, 8)):
            a, b = self._plans(food_, (12, 5))
            self.assertEqual((a.targets, a.path), (b.targets, b.path))

    def test_extra_steps_allowance(self):
        # (9, 6) costs 2 more moves to the item: only with FOOD_FIRST_EXTRA >= 2
        with Switch(fs, FOOD_FIRST_EXTRA=2):
            b = self._plans((9, 6), (12, 5))[1]
        self.assertEqual(b.targets[0], (9, 6))

    def test_switch_off_and_survive(self):
        with Switch(fs, FOOD_FIRST_V1913=False):
            a, b = self._plans((5, 8), (12, 9))
            self.assertEqual(a.targets, b.targets)
        long_body = [(5, 5)] + [(x, 4) for x in range(5, -1, -1)] + [(0, 3), (1, 3), (2, 3)]   # >= T10_MIN_LEN_V196
        self.assertGreaterEqual(len(long_body), fs.T10_MIN_LEN_V196)
        b = fs.plan(COLS, ROWS, long_body, "r", food=[(5, 8)], items={(12, 9): "triple"}, level=1, tick_s=0.2,
                    food_first=True, survive=True)
        self.assertNotIn((5, 8), b.targets)                 # survive: food is an obstacle, food first or not

    def test_item_life_is_respected(self):
        # the item has 2.0 s left: 11 moves at 0.2 s do not make it, through the food or not
        b = fs.plan(COLS, ROWS, self.BODY, "r", food=[(5, 8)], items={(12, 9): "extra50"}, level=1, tick_s=0.2,
                    life={(12, 9): 2.0}, food_first=True)
        self.assertNotIn((12, 9), b.targets)

    def _kw(self, c):
        got = {}
        real = fs.plan

        def spy(*a, **kw):
            got.update(kw)
            return real(*a, **kw)
        fs.plan = spy
        try:
            c.on_message(tick(remaining=50000), 1.3)
        finally:
            fs.plan = real
        return got

    def test_script_wiring_before_t1_only(self):
        c = DirectFlowController()
        c.state.feed(out_prepare(), 1.0, outgoing=True)
        c.state.feed(prepared(), 1.0)
        c.state.feed({"event": "levelStarted"}, 1.01)
        self.assertTrue(self._kw(c)["food_first"])
        with Switch(DirectFlowController, FOOD_FIRST_V1913=False):
            self.assertFalse(self._kw(c)["food_first"])
        c.state.eaten["triplePoints"] = 1
        self.assertFalse(self._kw(c)["food_first"])

    def test_vision_default(self):
        self.assertTrue(Controller.FOOD_FIRST_V1913)


# ------------------------------------------------------------------------------------------- script-mode auto restart
import json as _json  # noqa: E402
import shutil as _shutil  # noqa: E402
import subprocess as _subprocess  # noqa: E402

import numpy as _np  # noqa: E402

from arena_bot.direct import autorestart as ar  # noqa: E402
from arena_bot.native import Rect  # noqa: E402

EXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "arena_bot", "direct", "extension")


class CountingIO:
    """Two displays; the front Chrome window at ``win``. Counts every capture; the screen never shows a card (the
    detector finds nothing), so only the page report can lead to a click."""

    def __init__(self, win=(100, 40, 1280, 900)):
        self.win = win
        self.captures = []
        self.clicks = []
        self.front = True
        self.click_ok = True

    def displays(self):
        return [Rect(0, 0, 1600, 1000), Rect(1600, 0, 1920, 1080)]

    def target_window_bounds(self):
        return self.win

    def capture(self, bounds, native=False):
        x, y, w, h = map(int, bounds)
        self.captures.append((x, y, w, h))
        return _np.zeros((h, w, 3), _np.uint8)

    def frontmost(self):
        return self.front

    def emergency_pressed(self):
        return False

    def release_all(self):
        pass

    def click(self, x, y):
        self.clicks.append((x, y))
        return self.click_ok


def _restarter(io, roi=None, meta=None):
    scan = ar.ScriptButtonScan(enabled=True, game="flow", reader=object(), detector=lambda frame, **kw: None,
                               window_rect=ar.front_window_rect)
    return ar.ScriptRestart(io, roi, automation=scan, clock=lambda: 0.0, meta=meta)


def _run(rs, t0, seconds, step=0.25, meta_fn=None):
    said = []
    t = t0
    for _ in range(int(round(seconds / step))):
        t += step
        if meta_fn is not None:
            meta_fn(t)
        m = rs.tick(now=t)
        if m:
            said.append(m)
    return said, t


class TestScanBudget(unittest.TestCase):
    def test_stops_after_max_scans(self):
        io = CountingIO()
        rs = _restarter(io)
        rs.round_over(0.0)
        said, t = _run(rs, 0.0, 60.0)
        self.assertFalse(rs.armed)
        self.assertEqual(rs.scans, ar.ScriptRestart.MAX_SCANS)
        self.assertTrue(any("stopped looking" in m for m in said), said)
        n = len(io.captures)
        self.assertGreater(n, 0)
        _run(rs, t, 30.0)
        self.assertEqual(len(io.captures), n)               # nothing after giving up
        rs.round_over(t + 31.0)                               # the next round end arms it again
        self.assertTrue(rs.armed)
        self.assertEqual(rs.scans, 0)

    def test_switch_off_keeps_scanning(self):
        io = CountingIO()
        rs = _restarter(io)
        with Switch(ar.ScriptRestart, SCAN_BUDGET_V1913=False):
            rs.round_over(0.0)
            _run(rs, 0.0, 60.0)
            self.assertTrue(rs.armed)
            self.assertGreater(rs.scans, ar.ScriptRestart.MAX_SCANS)

    def test_no_scan_counted_without_chrome_in_front(self):
        io = CountingIO()
        io.front = False
        rs = _restarter(io)
        rs.round_over(0.0)
        _run(rs, 0.0, 60.0)
        self.assertEqual(io.captures, [])
        self.assertEqual(rs.scans, 0)
        self.assertTrue(rs.armed)


class TestWindowOnly(unittest.TestCase):
    def inside(self, b, win):
        return b[0] >= win[0] and b[1] >= win[1] and b[0] + b[2] <= win[0] + win[2] and b[1] + b[3] <= win[1] + win[3]

    def test_every_grab_inside_the_chrome_window(self):
        for roi in (None, (300, 300, 420, 280), (50, 10, 400, 300)):
            io = CountingIO()
            rs = _restarter(io, roi=roi)
            rs.round_over(0.0)
            _run(rs, 0.0, 10.0)
            self.assertTrue(io.captures, roi)
            for b in io.captures:
                self.assertTrue(self.inside(b, io.win), (roi, b))
            self.assertNotIn((0, 0, 1600, 1000), io.captures)
            self.assertNotIn((1600, 0, 1920, 1080), io.captures)

    def test_window_clipped_to_its_display(self):
        io = CountingIO(win=(1400, 100, 800, 700))          # mostly on the second display
        rs = _restarter(io)
        rs.round_over(0.0)
        _run(rs, 0.0, 3.0)
        self.assertEqual(set(io.captures), {(1600, 100, 600, 700)})

    def test_no_window_no_capture(self):
        io = CountingIO(win=None)
        rs = _restarter(io)
        rs.round_over(0.0)
        _run(rs, 0.0, 10.0)
        self.assertEqual(io.captures, [])

    def test_switch_off_grabs_whole_displays(self):
        io = CountingIO()
        rs = _restarter(io)
        with Switch(ar.ScriptButtonScan, WINDOW_ONLY_V1913=False):
            rs.round_over(0.0)
            _run(rs, 0.0, 3.0)
        self.assertIn((0, 0, 1600, 1000), io.captures)


class TestPageButton(unittest.TestCase):
    # window (100, 40, 1280, 900); viewport 1280 x 800 CSS px at zoom 1 (Retina dpr 2): toolbar 100 pt
    BTN = {"t": "\u00CEncepe din nou", "x": 540, "y": 500, "w": 200, "h": 60, "iw": 1280, "ih": 800, "dpr": 2}

    def page(self, btn=None, card=0, from_t=0.0):
        meta = {"vis": "visible"}
        state = {"btn": btn, "card": card}

        def update(t):
            if t >= from_t:
                b = state["btn"]
                meta["btn"] = dict(b, at=int(t * 1000) // 1000 * 1000) if b else 0
                meta["card"] = state["card"]
        return meta, update, state

    def test_mapping(self):
        self.assertEqual(ar.page_point(self.BTN, (100, 40, 1280, 900)), (740.0, 670.0))
        zoomed = dict(self.BTN, x=432, y=400, w=160, h=48, iw=1024, ih=640, dpr=2.5)     # page zoom 125 %
        self.assertEqual(ar.page_point(zoomed, (100, 40, 1280, 900)), (740.0, 670.0))
        self.assertIsNone(ar.page_point(dict(self.BTN, iw=1000), (100, 40, 1280, 900)))   # a side panel
        self.assertIsNone(ar.page_point(dict(self.BTN, ih=1000), (100, 40, 1280, 900)))   # taller than the window
        self.assertIsNone(ar.page_point(dict(self.BTN, y=900), (100, 40, 1280, 900)))      # scrolled off
        self.assertIsNone(ar.page_point(self.BTN, None))

    def test_click_from_the_page_without_capture(self):
        io = CountingIO()
        meta, update, state = self.page(self.BTN, from_t=2.0)
        rs = _restarter(io, meta=lambda: meta)
        meta["btn"] = 0                                     # extension 1.2.0, no card yet

        def page(t):
            if io.clicks:
                state["btn"] = None                         # the click remounts the game: the card is gone
            update(t)
        rs.round_over(0.0)
        said, t = _run(rs, 0.0, 8.0, meta_fn=page)
        self.assertEqual(io.clicks, [(740.0, 670.0)])
        self.assertEqual(io.captures, [])                   # no screen capture at all
        self.assertEqual(rs.page_clicks, 1)
        self.assertTrue(any("Restart clicked" in m for m in said), said)

    def test_needs_two_reports(self):
        io = CountingIO()
        meta, update, _ = self.page(self.BTN)
        rs = _restarter(io, meta=lambda: meta)
        rs.round_over(0.0)
        _run(rs, 0.0, 1.75, meta_fn=update)                 # reports at 1 s only (one 'at' value)
        self.assertEqual(io.clicks, [])
        _run(rs, 1.75, 0.5, meta_fn=update)                 # the 2 s report: the same rectangle twice
        self.assertEqual(len(io.clicks), 1)

    def test_old_extension_uses_the_window_scan(self):
        io = CountingIO()
        rs = _restarter(io, meta=lambda: {"vis": "visible"})      # 1.1.0: no btn key
        rs.round_over(0.0)
        _run(rs, 0.0, 3.0)
        self.assertTrue(io.captures)

    def test_click_without_effect_falls_back_to_the_scan(self):
        io = CountingIO()
        meta, update, _ = self.page(self.BTN)
        rs = _restarter(io, meta=lambda: meta)
        rs.round_over(0.0)
        _run(rs, 0.0, 3.0, meta_fn=update)
        self.assertEqual(len(io.clicks), 1)
        self.assertEqual(io.captures, [])
        _run(rs, 3.0, 4.0, meta_fn=update)                  # still on the page 3 s later: the click missed
        self.assertEqual(len(io.clicks), 1)                  # no blind second page click
        self.assertTrue(io.captures)
        self.assertIn("page click had no effect", [w for _, w in rs.log])

    def test_refused_click_and_bad_mapping_fall_back(self):
        io = CountingIO()
        io.click_ok = False
        meta, update, _ = self.page(self.BTN)
        rs = _restarter(io, meta=lambda: meta)
        rs.round_over(0.0)
        _run(rs, 0.0, 3.0, meta_fn=update)
        self.assertIn("page click refused", [w for _, w in rs.log])
        self.assertTrue(io.captures)
        io2 = CountingIO()
        meta2, update2, _ = self.page(dict(self.BTN, iw=1000))
        rs2 = _restarter(io2, meta=lambda: meta2)
        rs2.round_over(0.0)
        _run(rs2, 0.0, 3.0, meta_fn=update2)
        self.assertEqual(io2.clicks, [])
        self.assertIn("page button: no usable mapping", [w for _, w in rs2.log])

    def test_no_attempts_left_stops(self):
        io = CountingIO()
        meta, update, _ = self.page(None, card="noattempts")
        rs = _restarter(io, meta=lambda: meta)
        rs.round_over(0.0)
        said, _ = _run(rs, 0.0, 5.0, meta_fn=update)
        self.assertFalse(rs.armed)
        self.assertEqual((io.clicks, io.captures), ([], []))
        self.assertTrue(any("No attempts left" in m for m in said), said)

    def test_no_click_without_chrome_in_front(self):
        io = CountingIO()
        io.front = False
        meta, update, _ = self.page(self.BTN)
        rs = _restarter(io, meta=lambda: meta)
        rs.round_over(0.0)
        said, _ = _run(rs, 0.0, 4.0, meta_fn=update)
        self.assertEqual(io.clicks, [])
        self.assertTrue(any("waits for Chrome in front" in m for m in said), said)

    def test_switch_off_ignores_the_page(self):
        io = CountingIO()
        meta, update, _ = self.page(self.BTN)
        rs = _restarter(io, meta=lambda: meta)
        with Switch(ar.ScriptRestart, PAGE_BUTTON_V1913=False):
            rs.round_over(0.0)
            _run(rs, 0.0, 3.0, meta_fn=update)
        self.assertEqual(io.clicks, [])
        self.assertTrue(io.captures)

    def test_glue_passes_the_page_status(self):
        from arena_bot.direct import app_glue
        snd = type("Snd", (), {"io": CountingIO()})()
        rs = app_glue.build_restarter(snd, meta=lambda: {"btn": 0})
        self.assertEqual(rs.meta(), {"btn": 0})


class TestExtension120(unittest.TestCase):
    def read(self, name):
        with open(os.path.join(EXT, name), encoding="utf-8") as f:
            return f.read()

    def test_version_and_relay(self):
        self.assertEqual(_json.loads(self.read("manifest.json"))["version"], "1.2.0")
        relay = self.read("relay.js")
        self.assertIn("hooked, btn, card }", relay)
        hook = self.read("page_hook.js")
        self.assertNotIn(".click(", hook)                    # read-only: the page never clicks
        self.assertNotIn("dispatchEvent", hook)
        self.assertNotIn(".send(", hook)

    @unittest.skipUnless(_shutil.which("node"), "node not installed")
    def test_hook_reports_the_button(self):
        stub = r"""
const posted = [];
let tick = null;
globalThis.window = globalThis;
window.WebSocket = class { addEventListener() {} send() {} };
window.postMessage = (m, o) => posted.push(m);
window.location = { href: "https://www.iqos.ro/club/arena", origin: "https://www.iqos.ro", pathname: "/club/arena" };
window.top = window;
window.innerWidth = 1280; window.innerHeight = 800; window.devicePixelRatio = 2;
const btn = { textContent: " \u00CEncepe  din nou ", contains: () => false,
              getBoundingClientRect: () => ({ left: 540, top: 500, width: 200, height: 60, right: 740, bottom: 560 }) };
let shown = true, noatt = false;
globalThis.document = { visibilityState: "visible", hasFocus: () => true,
  querySelectorAll: () => shown ? [ { textContent: "Alt", getBoundingClientRect: () => ({}) }, btn ] : [],
  elementFromPoint: () => btn,
  get body() { return { textContent: noatt ? "Ai r\u0103mas f\u0103r\u0103 \u00eencerc\u0103ri..." : "x" }; } };
window.getComputedStyle = () => ({ visibility: "visible", display: "block", opacity: "1" });
globalThis.requestAnimationFrame = () => 0;
globalThis.setInterval = (f) => { tick = f; return 0; };
console.info = () => {};
require(process.argv[2]);
tick(); shown = false; noatt = true; tick();
console.log(JSON.stringify(posted));
"""
        import tempfile as _tf
        d = _tf.mkdtemp()
        try:
            p = os.path.join(d, "stub.js")
            with open(p, "w", encoding="utf-8") as f:
                f.write(stub)
            r = _subprocess.run(["node", p, os.path.join(EXT, "page_hook.js")], capture_output=True, text=True,
                                timeout=20)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = _json.loads(r.stdout.strip().splitlines()[-1])
            self.assertEqual(len(out), 2)
            b = out[0]["btn"]
            self.assertEqual((b["t"], b["x"], b["y"], b["w"], b["h"], b["iw"], b["ih"], b["dpr"]),
                             ("\u00CEncepe din nou", 540, 500, 200, 60, 1280, 800, 2))
            self.assertEqual(out[0]["card"], 0)
            self.assertEqual((out[1]["btn"], out[1]["card"]), (0, "noattempts"))
            self.assertEqual(ar.page_point(b, (100, 40, 1280, 900)), (740.0, 670.0))
        finally:
            _shutil.rmtree(d)


# ------------------------------------------------------------------------------------ turn pairs in Script mode (s1)


class _PairSwitches:
    def setUp(self):
        self._sw = (DirectFlowController.PAIR_LANDED_V1913, DirectFlowController.LOOP_BREAK_V1913)

    def tearDown(self):
        DirectFlowController.PAIR_LANDED_V1913, DirectFlowController.LOOP_BREAK_V1913 = self._sw

    def set(self, pair, brk):
        DirectFlowController.PAIR_LANDED_V1913, DirectFlowController.LOOP_BREAK_V1913 = pair, brk


class TestTurnPairs(_PairSwitches, unittest.TestCase):


    def test_two_decisions_on_one_head_are_not_a_lap(self):
        # foodEaten and gameTick both decide on the same head: the breaker must not fire (harness seed 125: it fired
        # on every such pair, 21k times in 100 rounds, and once queued a reversing key behind a turn)
        self.set(True, True)
        c = DirectFlowController()
        c.state.feed(out_prepare(), 1.0, outgoing=True)
        c.state.feed(prepared(), 1.0)
        c.state.feed({"event": "levelStarted"}, 1.01)
        snake = [(10, 6), (9, 6), (8, 6)]
        for k in range(3):
            c.on_message(tick(snake=snake, direction="right"), 1.2 + 0.001 * k)
        self.assertEqual(c.stats.loop_breaks, 0)
        self.assertNotIn("loop_break", [k for _, k, _ in c.notes])

    def test_pair_start_only_for_the_bots_own_on_time_key(self):
        self.set(True, False)
        c = DirectFlowController()
        c.state.feed(out_prepare(), 1.0, outgoing=True)
        c.state.feed(prepared(), 1.0)
        c.state.feed({"event": "levelStarted"}, 1.01)
        got = {}
        real = fs.plan

        def spy(*a, **kw):
            got.update(kw)
            return real(*a, **kw)
        fs.plan = spy
        try:
            snake = [(10, 6), (9, 6), (8, 6)]
            c.on_message(tick(snake=snake, direction="right"), 1.2)
            c.note_pressed("d", 1.21)
            c.on_message(tick(snake=[(10, 7), (10, 6), (9, 6)], direction="down"), 1.35)   # acted on time
            self.assertTrue(got["pair_start"])
            got.clear()
            c._decided_tick = -1                       # decided again on the same step (a foodEaten): still a pair
            c.decide(1.36)
            self.assertTrue(got["pair_start"])
            c.on_message(tick(snake=[(10, 8), (10, 7), (10, 6)], direction="down"), 1.5)    # a plain step
            self.assertFalse(got["pair_start"])
        finally:
            fs.plan = real


class TestNotes(unittest.TestCase):
    def test_runner_writes_the_notes(self):
        from arena_bot.direct.runner import DirectRunner
        from arena_bot.direct.sources import Event

        class Rec:
            def __init__(self):
                self.notes = []

            def note(self, at, what, **f):
                self.notes.append((what, f))

            def key(self, *a):
                pass

            def frame(self, *a, **k):
                pass

            def __getattr__(self, name):
                return lambda *a, **k: None
        rec = Rec()
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, "flow", rec, clock=lambda: 1.0)
        r.flow._note(1.0, "landing_veto", turn="d", head=[1, 2], heading="r", key=None, why="straight on")
        r.handle(Event(1.0, False, {"event": "levelPrepared", "snake": [[5, 6]], "food": [9, 3], "obstacles": [],
                                    "levelDuration": 60000, "level": 1}))
        self.assertIn(("landing_veto", {"turn": "d", "head": [1, 2], "heading": "r", "key": None,
                                        "why": "straight on"}), rec.notes)

    def test_switch_off(self):
        c = DirectFlowController()
        with Switch(DirectFlowController, NOTES_V1913=False):
            c._note(1.0, "loop_break")
        self.assertEqual((c.notes, c.note_count), ([], 0))


class TestTightWindowSwitch(unittest.TestCase):
    """END_MEAL_TIGHT_WINDOW_V1913: off -> the 8 s guard before T10; the T10 clock drop stays."""

    def test_window(self):
        b = fs.Board(21, 14)
        self.assertAlmostEqual(fs.end_meal_window(b, (10, 5), 0.17), 18 * 0.17 + 1.5)
        with Switch(fs, END_MEAL_TIGHT_WINDOW_V1913=False):
            self.assertEqual(fs.end_meal_window(b, (10, 5), 0.17), fs.end_meal_w())

    def test_t10_clock_drop_stays(self):
        c = DirectFlowController()
        c.t10_state = lambda: True
        c.state.clock_left = lambda now: 3.0
        with Switch(fs, END_MEAL_TIGHT_WINDOW_V1913=False):
            self.assertIsNone(c._vision_inputs(1.0, False)[0])
        with Switch(fs, END_MEAL_TIGHT_V1912=False):
            self.assertEqual(c._vision_inputs(1.0, False)[0], 3.0)     # the v19.11 guard: kept after T10


class TestShortAheadStep(unittest.TestCase):
    """STEP_AHEAD_SHORT_V1913: a one-cell event snake one step from the head is that step (harness seed 143)."""

    def run_it(self):
        st = FlowDirectState()
        st.feed(out_prepare(), 1.0, outgoing=True)
        st.feed(prepared(snake=[(6, 12)]), 1.0)
        st.feed({"event": "levelStarted"}, 1.01)
        st.feed(tick(snake=[(6, 12)], direction="down"), 1.2)
        n = st.tick_index
        st.feed({"event": "superFoodEaten", "snake": xy([(6, 13)]), "superFood": {"type": "shrink"}}, 1.35)
        mid = st.tick_index
        st.feed(tick(snake=[(6, 13)], direction="down"), 1.353)
        return n, mid, st.tick_index

    def test_one_cell_step(self):
        n, mid, end = self.run_it()
        self.assertEqual((mid, end), (n + 1, n + 1))

    def test_switch_off(self):
        with Switch(FlowDirectState, STEP_AHEAD_SHORT_V1913=False):
            n, mid, end = self.run_it()
        self.assertEqual((mid, end), (n, n + 1))

    def test_no_double_key(self):
        # the shrink at the bottom row: one key for the step, none chained behind it on the gameTick
        c = DirectFlowController()
        c.on_message(out_prepare(), 1.0, outgoing=True)
        c.on_message(prepared(snake=[(6, 12)], food=(8, 9)), 1.0)
        c.on_message({"event": "levelStarted"}, 1.01)
        c.on_message(tick(snake=[(6, 12)], direction="down"), 1.2)
        d = c.on_message({"event": "superFoodEaten", "snake": xy([(6, 13)]), "superFood": {"type": "shrink"}}, 1.35)
        self.assertIsNotNone(d.key)
        c.note_pressed(d.key, 1.36)
        d2 = c.on_message(tick(snake=[(6, 13)], direction="down"), 1.353)
        self.assertTrue(d2 is None or d2.key is None, d2)


class TestStallLate(unittest.TestCase):
    """STALL_LATE_V1913 + flow_simple plan(late_safe): the first decision after a stall (harness seed 162)."""

    BODY = [(18, 9), (18, 8), (18, 7), (18, 6)]
    BARS = [(15, 10), (16, 10), (17, 10)]

    def test_planner(self):
        p = fs.plan(COLS, ROWS, self.BODY, "d", obstacles=self.BARS, food=[(15, 9)], level=4, tick_s=0.16)
        self.assertEqual(p.path[0], (17, 9))                    # turns left now; one cell late is the bar (17, 10)
        p2 = fs.plan(COLS, ROWS, self.BODY, "d", obstacles=self.BARS, food=[(15, 9)], level=4, tick_s=0.16,
                     late_safe=True)
        self.assertIsNotNone(p2.direction)
        self.assertNotEqual(p2.path[0], (17, 9))
        self.assertEqual((fs._BOOST, fs._STRICT_KIND, fs._STRICT_LEGS), (False, "both", False))   # restored
        with Switch(fs, LATE_SAFE_V1913=False):
            p3 = fs.plan(COLS, ROWS, self.BODY, "d", obstacles=self.BARS, food=[(15, 9)], level=4, tick_s=0.16,
                         late_safe=True)
        self.assertEqual(p3.path[0], (17, 9))

    def spy_run(self, gap_s):
        c = DirectFlowController()
        c.on_message(out_prepare(), 1.0, outgoing=True)
        c.on_message(prepared(snake=self.BODY, food=(15, 9), obstacles=self.BARS, level=4), 1.0)
        c.on_message({"event": "levelStarted"}, 1.01)
        got = []
        real = fs.plan

        def spy(*a, **kw):
            got.append(kw.get("late_safe"))
            return real(*a, **kw)
        fs.plan = spy
        try:
            body = [(18, 7), (18, 6), (18, 5), (18, 4)]
            c.on_message(tick(snake=body, direction="down", tick_ms=160), 1.2)
            body = [(18, 8)] + body[:-1]
            c.on_message(tick(snake=body, direction="down", tick_ms=160), 1.36)
            c.on_message(tick(snake=self.BODY, direction="down", tick_ms=160), 1.36 + gap_s)
        finally:
            fs.plan = real
        return got[-1], c

    def test_controller(self):
        late, c = self.spy_run(0.67)
        self.assertTrue(late)
        self.assertEqual(c.stats.stall_late, 1)
        self.assertFalse(self.spy_run(0.16)[0])
        with Switch(DirectFlowController, STALL_LATE_V1913=False):
            self.assertFalse(self.spy_run(0.67)[0])


if __name__ == "__main__":
    unittest.main()
