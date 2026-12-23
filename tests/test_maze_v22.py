"""maze v22: exact Script-mode steering (direct/maze_exact.ScriptPilot) and the
"far useless power-up" rule. Fake keys, fake clock, synthetic boards and messages: no input, no network, no captures."""
import unittest
from types import SimpleNamespace as NS

import arena_bot.v14_planner as VP
from arena_bot.direct.maze_bot import MazeScriptSession
from arena_bot.direct.maze_exact import ScriptPilot
from arena_bot.direct.sources import Event
from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import V14Config, V14MazePlanner

from tests.test_maze_script import FakeIO, make_session, small_level, tick

U, D, L, R = Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT


# ------------------------------------------------------------------------------------------------ boards
def board(rows, player, direction=R, dots=None, **kw):
    h, w = len(rows), len(rows[0])
    walls = frozenset((x, y) for y in range(h) for x in range(w) if rows[y][x] == "#")
    free = frozenset((x, y) for y in range(h) for x in range(w)) - walls
    return MazeState(w, h, player, pellets=frozenset(free - {player} if dots is None else dots), walls=walls,
                     direction=direction, wrap=False, timestamp=10.0, **kw)


#  loops at the left end, a long bare corridor pair to the right
WIDE = ["###############################",
        "#.............................#",
        "#.###.###.###################.#",
        "#.###.###.###################.#",
        "#.............................#",
        "###############################"]
LEFT_DOTS = frozenset({(x, y) for x in range(1, 6) for y in (1, 4)} | {(1, 2), (1, 3), (5, 2), (5, 3)}) - {(3, 1)}


def decide(kind, cell, script=True, **kw):
    V14MazePlanner._BOARD_CLOCK.clear()
    pl = V14MazePlanner(v14=V14Config())
    pl.script_exact = script
    icon = dict(powerups=frozenset({cell}), powerup_kinds=frozenset({(cell, kind)}))
    st = board(WIDE, (3, 1), dots=LEFT_DOTS, **icon, **kw)
    plan = pl.choose(st)
    return pl, plan, (getattr(pl, "_v22_icon", None) or {}).get((cell, kind))


class FarUselessPowerUp(unittest.TestCase):
    FAR, NEAR = (24, 1), (7, 1)

    def setUp(self):                    # the rule is off since v22b; its behaviour is still checked
        self.assertIs(VP.MAZE_PU_DETOUR_V22, False)
        VP.MAZE_PU_DETOUR_V22 = True
        self.addCleanup(setattr, VP, "MAZE_PU_DETOUR_V22", False)

    def test_defaults(self):
        self.assertIs(VP.MAZE_PU_DEBOUNCE_V22, False)
        self.assertEqual((MazeScriptSession.EXACT_V22, MazeScriptSession.COAST_V22, MazeScriptSession.WAKE_V22,
                          MazeScriptSession.PRIORITY_V22), (True, True, False, False))
        self.assertEqual((V14Config().pu_detour_v22, V14Config().pu_near_v22), (12.0, 6.0))

    def test_far_useless_is_skipped(self):
        for kind in ("utility", "freeze", "flameHunter", "speed", "magnet"):
            pl, plan, got = decide(kind, self.FAR)
            self.assertEqual(got, "skip", kind)
            self.assertNotIn(self.FAR, plan.path, kind)

    def test_vision_play_keeps_v21(self):
        self.assertIs(VP.MAZE_PU_DETOUR_VISION_V22, False)
        self.assertIsNone(decide("utility", self.FAR, script=False)[2])

    def test_pilot_turns_the_rule_on(self):
        pl = V14MazePlanner(v14=V14Config())
        pilot().tune(pl)
        self.assertIs(pl.script_exact, True)

    def test_near_one_is_taken(self):
        for kind in ("utility", "freeze", "flameHunter"):
            pl, plan, got = decide(kind, self.NEAR)
            self.assertEqual(got, "go", kind)
            self.assertIn(self.NEAR, plan.path, kind)

    def test_far_diamond_is_taken(self):
        pl, plan, got = decide("goldRush", self.FAR)
        self.assertIsNone(got)                      # the rule never looks at diamonds
        self.assertEqual(plan.direction, R)
        with_rule = plan.path
        VP.MAZE_PU_DETOUR_V22 = False
        try:
            self.assertEqual(decide("goldRush", self.FAR)[1].path, with_rule)
        finally:
            VP.MAZE_PU_DETOUR_V22 = True

    def test_useful_escape_or_catch_still_counts(self):
        # a live flame 5 cells from the far power-up: flameHunter is a real catch, freeze and shield protect
        for kind in ("flameHunter", "freeze", "utility"):
            pl, plan, got = decide(kind, self.FAR, enemies=frozenset({(29, 2)}))
            self.assertEqual(got, "useful", kind)
        # speed / magnet do nothing about a flame: the distance limit applies with flames alive too
        for kind in ("speed", "magnet"):
            self.assertEqual(decide(kind, self.FAR, enemies=frozenset({(29, 2)}))[2], "skip", kind)

    def test_skipped_one_is_not_flipped_back(self):
        pl = V14MazePlanner(v14=V14Config())
        T = NS(cells={0: "c"})
        for x, want in ((13.0, "skip"), (10.0, "skip"), (7.0, "skip"), (6.0, "go"), (15.0, "go"), (19.0, "skip")):
            pl._v22_useful = None
            object.__setattr__(pl, "v14stats", {})
            cls = type(pl)
            old = cls._v22_useful, cls._v22_extra
            cls._v22_useful = lambda *a: False
            cls._v22_extra = lambda *a, _x=x: _x
            try:
                cls._v22_far_icons(pl, None, T, 1, {}, {0: (54.0, "utility", 9)}, [], [], 0.0)
            finally:
                cls._v22_useful, cls._v22_extra = old
            self.assertEqual(pl._v22_icon[("c", "utility")], want, x)


# ------------------------------------------------------------------------------------------------ pilot
BEND = ["#######",
        "#.....#",
        "#####.#",
        "#####.#",
        "#######"]
TEE = ["#######",
       "#.....#",
       "#.#.#.#",
       "#.#.#.#",
       "#######"]


def pilot(heading="right", speed=None, tick_ms=160.0):
    st = NS(effects={} if speed is None else {"speed": (speed, 0.0)}, tick_ms=tick_ms, server_dir=heading,
            heading=None, player=None, paused=0, maze_state=lambda: None)
    return ScriptPilot(st)


class PilotKeys(unittest.TestCase):
    def test_server_step(self):
        s = board(BEND, (3, 1))
        self.assertEqual(ScriptPilot.step(s, (4, 1), R, D, 1), (((5, 1),), R, D))            # kept until it is open
        self.assertEqual(ScriptPilot.step(s, (5, 1), R, D, 1), (((5, 2),), D, None))
        self.assertEqual(ScriptPilot.step(s, (4, 1), R, D, 2), (((5, 1), (5, 2)), D, None))  # speed: turns mid-step
        self.assertEqual(ScriptPilot.step(s, (4, 1), R, None, 2), (((5, 1),), R, None))      # ... or stops at a wall

    def test_speed_cells(self):
        self.assertEqual([pilot(speed=v).cells_next() for v in (None, 4000, 161, 160, 40)], [1, 2, 2, 1, 1])

    def test_turn_sent_ahead_only_while_closed(self):
        s = board(BEND, (4, 1))
        self.assertEqual(pilot().key_for(s, ((5, 1), (5, 2)))[:2], (D, "ahead"))
        s = board(BEND, (5, 1))
        self.assertEqual(pilot().key_for(s, ((5, 2),))[:2], (D, "now"))
        # (3,1) is open downwards: a DOWN for (5,1) sent at (3,1) would turn there
        s = board(TEE, (3, 1))
        self.assertIsNone(pilot(speed=3000).key_for(s, ((4, 1), (5, 1), (5, 2)))[0])
        s = board(TEE, (4, 1))
        self.assertEqual(pilot(speed=3000).key_for(s, ((5, 1), (5, 2)))[:2], (D, "ahead"))

    def test_lead_limit(self):
        s = board(["#######", "#.....#", "#####.#", "#######"], (2, 1))
        path = ((3, 1), (4, 1), (5, 1), (5, 2))
        self.assertIsNone(pilot().key_for(s, path)[0])                       # 3 steps ahead at 1 cell per step
        self.assertEqual(pilot(speed=3000).key_for(s, path)[0], D)           # 2 steps at speed

    def test_held_key_not_repeated_and_cancelled(self):
        s = board(BEND, (4, 1))
        p = pilot()
        p.q = D
        self.assertEqual(p.key_for(s, ((5, 1), (5, 2)))[:2], (None, "held"))
        s = board(TEE, (2, 1))
        self.assertEqual(p.key_for(s, ((3, 1), (4, 1)))[:2], (R, "cancel"))


class PilotSession(unittest.TestCase):
    def play(self, late=0.0, **kw):
        sess, src, io, clock = make_session()
        self.assertIsInstance(io, FakeIO)
        t0 = clock.t
        sess.handle(Event(t0, False, small_level(ghosts=[], levelConfig={"cols": 7, "rows": 5, "tick_ms": 160},
                                                 pellets=[{"x": x, "y": 1, "t": "normal"} for x in (2, 3, 4, 5)] +
                                                         [{"x": 5, "y": 2, "t": "normal"}] +
                                                         [{"x": x, "y": 3, "t": "normal"} for x in (1, 2, 3, 4, 5)])))
        sess.handle(Event(t0, False, {"event": "maze:levelStarted"}))
        for i, x in ((1, 2), (2, 3), (3, 4)):
            at = t0 + i * 0.16 + (late if i == 3 else 0.0)
            clock.t = max(clock.t, at)
            sess.handle(Event(at, False, {"event": "maze:pelletEaten", "x": x, "y": 1, "type": "normal"}))
            sess.handle(Event(at, False, tick(x, 1, tickIndex=i, ghosts=[], **kw)))
            sess.decide()
        return sess, io, clock

    def test_overdue_tick_is_coasted_once(self):
        # tick 3 (cell (4,1)) is late: 46 ms after its due time the DOWN for the corner goes out from the plan
        sess, src, io, clock = make_session()
        t0 = clock.t
        sess.handle(Event(t0, False, small_level(ghosts=[], pellets=[{"x": x, "y": 1, "t": "normal"} for x in (2, 3, 4, 5)] +
                                                 [{"x": 5, "y": 2, "t": "normal"}] +
                                                 [{"x": x, "y": 3, "t": "normal"} for x in (1, 2, 3, 4, 5)])))
        sess.handle(Event(t0, False, {"event": "maze:levelStarted"}))
        for i, x in ((1, 2), (2, 3)):
            clock.t = t0 + i * 0.16
            sess.handle(Event(clock.t, False, {"event": "maze:pelletEaten", "x": x, "y": 1, "type": "normal"}))
            sess.handle(Event(clock.t, False, tick(x, 1, tickIndex=i, ghosts=[])))
            sess.decide()
        sess.pilot.q, io.taps[:] = None, []             # as if no key was sent ahead
        clock.t = t0 + 3 * 0.16 + 0.030
        self.assertFalse(sess.coast_tick())             # not overdue yet
        clock.t = t0 + 3 * 0.16 + 0.046
        self.assertTrue(sess.coast_tick())
        self.assertEqual(io.taps, [D])
        self.assertEqual((sess.pilot.q, sess.pilot.q_from), (D, 4))
        clock.t += 0.02
        self.assertFalse(sess.coast_tick())             # at most once per missing tick
        # off the plan (a wall, a turn the plan does not have): no key
        sess.pilot.plan = (2, sess.pilot.plan[1], ((3, 2), (3, 3)))
        self.assertIsNone(sess.pilot.coast(2))

    def test_no_pilot_when_off(self):
        old = MazeScriptSession.EXACT_V22
        MazeScriptSession.EXACT_V22 = False
        try:
            sess, src, io, clock = make_session()
            self.assertIsNone(sess.pilot)
            self.assertIsNone(sess.ctrl.active.script_pilot)
        finally:
            MazeScriptSession.EXACT_V22 = old

    def test_bend_key_goes_out_before_the_bend(self):
        sess, io, clock = self.play()
        self.assertEqual(sess.state.player, (4, 1))
        self.assertEqual(io.taps[-1], D)                    # still one cell before the corner (5,1)
        self.assertEqual(io.taps.count(D), 1)               # held by the server: never repeated

    def test_too_late_tick_is_not_planned(self):
        sess, io, clock = self.play(late=0.120)
        self.assertEqual(sess.late_deferred, 1)
        self.assertEqual(sess.pilot.stats["late"], 1)

    def test_reset_when_caught(self):
        sess, io, clock = self.play()
        sess.pilot.q = D
        sess.handle(Event(clock.t, False, {"event": "maze:playerCaught", "lives": 2}))
        self.assertIsNone(sess.pilot.q)

    def test_wake_is_off(self):
        sess, io, clock = self.play()
        n = len(io.taps)
        clock.t = sess.phase.next_earliest() - 0.05
        self.assertIs(MazeScriptSession.WAKE_V22, False)
        self.assertFalse(sess.wake_tick())
        self.assertEqual(len(io.taps), n)


if __name__ == "__main__":
    unittest.main()
