"""maze v24: the start of a level / life, the real shield state, turning back near flames, the last
dots. Fake keys, fake clock, synthetic boards and messages: no input, no network, no captures."""
import unittest
from types import SimpleNamespace as NS

import arena_bot.v14_planner as VP
from arena_bot.direct.maze_exact import ScriptPilot
from arena_bot.direct.sources import Event
from arena_bot.model import Direction

from tests.test_maze_script import make_session, small_level, tick
from tests.test_maze_v22 import board, pilot
from tests.test_maze_v23 import OPEN, Switches, l2, planner

U, D, L, R = Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT
STEP = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

#  as on the real boards: the start cell is open left and right only, and the way up is one step to the left
HOME = (4, 3)
ROWS = ["111111111",
        "100000001",
        "110111011",
        "100000001",
        "111111111"]
#      the plan from HOME: left to (3,3), (2,3), then up -> a key for UP is closed at HOME
TICK = 0.16


class Game:
    """The server as measured in the recordings: the player rests at the start cell until the key it holds is open there;
    a new key replaces the held one, also one for a closed way; a key acts on a step at least 62 ms later."""

    def __init__(self, cell=HOME, heading="left"):
        self.cell, self.dir, self.held, self.rest = cell, heading, None, True

    def open(self, d):
        x, y = self.cell[0] + STEP[d][0], self.cell[1] + STEP[d][1]
        return ROWS[y][x] != "1"

    def step(self):
        if self.rest and not (self.held and self.open(self.held)):
            return
        self.rest = False
        if self.held and self.open(self.held):
            self.dir, self.held = self.held, None
        if self.open(self.dir):
            self.cell = (self.cell[0] + STEP[self.dir][0], self.cell[1] + STEP[self.dir][1])


class Start(unittest.TestCase):
    """Live: 6 of the 7 times a key for a closed way was sent at the start cell the player then stood still, 1.6 to 27 s."""

    def run_life(self, rest, caught=False, first=None, steps=12):
        """Steps until the player leaves the start cell. ``first``: a key the game already holds (sent by mistake)."""
        old = ScriptPilot.REST_V24
        ScriptPilot.REST_V24 = rest
        try:
            sess, src, io, clock = make_session()
            t0, game = clock.t, Game()
            #  the first dots are up at the left end, so the turn up is planned at once
            dots = [{"x": x, "y": 1, "t": "normal"} for x in (1, 2, 3, 4, 5)]
            sess.handle(Event(t0, False, small_level(walls=ROWS, ghosts=[], tunnelRows=[], pellets=dots, totalPellets=len(dots),
                                                     levelConfig={"cols": 9, "rows": 5, "tick_ms": 160},
                                                     player={"x": HOME[0], "y": HOME[1], "dir": "left"})))
            sess.handle(Event(t0, False, {"event": "maze:levelStarted"}))
            pause = 0
            if caught:
                sess.pilot.rest = False
                sess.handle(Event(t0 + 0.01, False, {"event": "maze:playerCaught", "lives": 2}))
                pause = 5
            game.held = first
            n = 0
            for i in range(1, steps + pause + 1):
                clock.t = max(clock.t, t0 + i * TICK)
                if i > pause:
                    game.step()
                    if game.cell != HOME:
                        return n, io
                    n += 1
                sess.handle(Event(clock.t, False, tick(*game.cell, dir=game.dir, tickIndex=i, ghosts=[],
                                                       paused=(pause - i) * 160 if i < pause else 0)))
                k = len(io.taps)
                sess.decide()
                if io.taps[k:]:
                    game.held = io.taps[-1].value
            return n, io
        finally:
            ScriptPilot.REST_V24 = old

    def test_v23b_never_starts(self):
        self.assertEqual(self.run_life(False)[0], 12)
        self.assertEqual(self.run_life(False, caught=True)[0], 12)

    def test_starts_at_once(self):
        n, io = self.run_life(True)
        self.assertLessEqual(n, 1)
        self.assertEqual(io.taps, [L])                      # although the server already reports "left"
        self.assertEqual(self.run_life(True, caught=True)[0], 0)

    def test_recovers_from_a_closed_key(self):
        self.assertLessEqual(self.run_life(True, first="up")[0], 1)

    def rest_pilot(self, cell=(3, 1)):
        rows = ["#######", "#.....#", "#.###.#", "#######"]
        p, s = pilot("right"), board(rows, cell)
        p.st.player, p.st.maze_state = cell, lambda: s
        p.life(cell)
        return p, s

    def test_no_turn_ahead_and_sent_again(self):
        p, s = self.rest_pilot()
        path = ((4, 1), (5, 1), (5, 2))
        self.assertEqual(p.key_for(s, path)[:2], (R, "start"))
        p.sent(R, 1)
        self.assertEqual(p.key_for(s, path)[:2], (None, "held"))
        p.on_tick(2)
        self.assertEqual(p.key_for(s, path)[:2], (None, "held"))
        p.on_tick(3)
        self.assertEqual(p.key_for(s, path)[:2], (R, "start"))      # two steps and still there: once more
        self.assertEqual(p.key_for(s, ((2, 1),))[:2], (L, "start"))  # another way first: sent at once
        p.st.player = (4, 1)
        p.on_tick(4)
        self.assertEqual(p.key_for(board(["#######", "#.....#", "#.###.#", "#######"], (4, 1)), path[1:])[:2], (D, "ahead"))

    def test_not_while_paused(self):
        p, s = self.rest_pilot()
        p.sent(R, 1)
        p.st.paused = 900
        for i in range(2, 9):
            p.on_tick(i)
        self.assertEqual(p.key_for(s, ((4, 1),))[:2], (None, "held"))

    def test_standing_with_the_way_open_is_noticed(self):
        p, s = self.rest_pilot()
        p.reset()
        p.on_tick(5)
        self.assertFalse(p.rest)
        p.on_tick(6)
        self.assertTrue(p.rest)
        self.assertEqual(p.key_for(s, ((4, 1),))[:2], (R, "start"))
        self.assertIsNone(p.coast(6))

    def test_a_wall_stop_is_not_a_rest(self):
        p, s = self.rest_pilot((5, 1))
        p.reset()
        p.on_tick(5)
        p.on_tick(6)
        self.assertFalse(p.rest)


class Shield(unittest.TestCase):
    ROWS = ["###########", "#.........#", "###########"]

    def alive(self, held, on=True, script=True):
        with Switches(MAZE_SHIELD_TRUE_V24=on):
            pl = planner(script=script)
            pl.shield_held = held
            pl.belief.active_effects = lambda now: [NS(kind="utility", onset=now - 2.0, ended=None)]
            pl.choose(board(self.ROWS, (5, 1), direction=R, dots={(1, 1), (9, 1)}, enemies=frozenset({(8, 1)})))
            return max(c[3] for c in pl.last_candidates), max(c[2] for c in pl.last_candidates)

    def test_a_used_up_shield_protects_no_more(self):
        self.assertLess(self.alive(False), self.alive(True))
        self.assertEqual(self.alive(False, on=False), self.alive(True, on=False))       # v23b: 10.3 s from the pickup

    def test_vision_play_keeps_its_estimate(self):
        self.assertEqual(self.alive(False, script=False), self.alive(True, script=False))


class LastSeconds(unittest.TestCase):
    ROWS = ["#############", "#...........#", "#############"]

    def first(self, tl, kind="freeze", on=True, dots=((3, 1), (1, 1)), cell=(11, 1)):
        with Switches(MAZE_FINISH_V24=on):
            pl = planner(tl)
            st = board(self.ROWS, (6, 1), direction=R, dots=set(dots))
            icon = dict(powerups=frozenset({cell}), powerup_kinds=frozenset({(cell, kind)}))
            from dataclasses import replace
            for i in range(45):                         # the clock must have run steadily before it is trusted
                pl.time_left_hint = tl - i * TICK
                plan = pl.choose(replace(st, timestamp=st.timestamp + i * TICK, **(icon if i > 40 else {})))
            return plan.direction, pl

    def test_dots_before_a_power_up(self):
        self.assertIs(self.first(14.0)[0], L)
        self.assertIs(self.first(14.0, on=False)[0], R)
        self.assertIs(self.first(40.0)[0], R)

    def test_a_diamond_still_comes_first(self):
        self.assertIs(self.first(14.0, "goldRush")[0], R)

    def test_a_magnet_on_the_way_is_not_forgotten(self):
        # it would pull both dots at once and clear the level (sim: 3 early clears): away from it
        self.assertIs(self.first(14.0, "magnet", dots=((3, 1), (2, 1)), cell=(5, 1))[0], R)
        self.assertIs(self.first(14.0, "freeze", dots=((3, 1), (2, 1)), cell=(5, 1))[0], L)

    def test_with_one_dot_left_power_ups_as_before(self):
        self.assertIs(self.first(14.0, dots=((1, 1),))[0], R)


class NearFlames(unittest.TestCase):
    """The turn-backs that lost ground in the live deaths, on the synthetic L2 board."""

    def choose(self, player, heading, enemies, dots, icon=None, turned_away=None, **on):
        with Switches(**on):
            pl = planner(40.0)
            if turned_away is not None:
                pl._v24_gold = (False, turned_away)
            plan = pl.choose(l2(player, heading, dots, 10.0, enemies=frozenset(enemies), icon=icon))
            return plan.direction, {c[0]: c[2] for c in pl.last_candidates}

    def test_cornered_the_way_ahead_is_not_cut(self):
        dots = [(5, 1), (5, 3), (5, 7), (5, 12), (6, 7), (7, 1), (7, 5), (7, 11), (8, 3), (9, 5), (9, 6), (9, 13), (11, 7),
                (11, 9), (13, 4), (13, 5), (13, 6), (13, 8), (14, 1), (14, 13), (15, 3), (15, 8), (15, 11), (16, 1),
                (16, 11), (17, 2), (17, 5), (17, 10), (18, 13), (19, 11)]
        at = ((11, 3), R, [(10, 1), (10, 7)], dots)
        self.assertEqual(self.choose(*at, MAZE_CORNERED_V24=False), (L, {"left": 6}))       # the only move left: turn back
        d, moves = self.choose(*at, MAZE_CORNERED_V24=True)
        self.assertIs(d, R)
        self.assertEqual(moves, {"left": 6, "right": 4})

    def test_turn_back_at_a_corner_needs_a_reason(self):
        dots = [(1, 5), (1, 11), (2, 3), (2, 7), (3, 6), (4, 1), (4, 13), (5, 9), (6, 3), (7, 3), (7, 12), (8, 3), (9, 9),
                (10, 3), (10, 11), (13, 6), (13, 10), (14, 13), (15, 4), (16, 1), (17, 5), (17, 6), (17, 13), (18, 1),
                (18, 11), (18, 13), (19, 1), (19, 10), (19, 13)]
        at = ((7, 7), D, [(7, 12), (14, 7)], dots)
        self.assertIs(self.choose(*at, MAZE_THREAT_REV_V24=False)[0], U)
        self.assertIs(self.choose(*at, MAZE_THREAT_REV_V24=True)[0], L)

    def test_no_second_turn_onto_a_failing_diamond_route(self):
        dots = [(1, 1), (1, 8), (1, 12), (2, 3), (2, 11), (3, 3), (3, 8), (3, 11), (3, 13), (4, 9), (6, 1), (6, 3), (6, 5),
                (7, 5), (8, 3), (9, 1), (9, 9), (10, 5), (10, 7), (10, 9), (11, 5), (11, 9), (13, 4), (15, 1), (15, 10),
                (15, 13), (17, 1), (17, 5), (19, 2), (19, 4)]
        at = ((10, 11), L, [(11, 7), (5, 11)], dots, ((18, 3), "goldRush"))
        self.assertIs(self.choose(*at, 9.8, MAZE_GOLD_TURN_V24=False)[0], R)
        self.assertIs(self.choose(*at, 9.8, MAZE_GOLD_TURN_V24=True)[0], L)
        self.assertIs(self.choose(*at, None, MAZE_GOLD_TURN_V24=True)[0], R)       # not turned away before: the diamond
        self.assertIs(self.choose(*at, 8.0, MAZE_GOLD_TURN_V24=True)[0], R)        # long ago: the diamond


class Defaults(unittest.TestCase):
    def test_switches(self):
        self.assertTrue(VP.MAZE_SHIELD_TRUE_V24 and VP.MAZE_CORNERED_V24 and VP.MAZE_THREAT_REV_V24
                        and VP.MAZE_GOLD_TURN_V24 and VP.MAZE_FINISH_V24 and ScriptPilot.REST_V24)
        self.assertIs(VP.MAZE_THREAT_REV_ALL_V24, False)        # fewer turn-backs, but it cost power-ups

    def test_tags(self):
        from arena_bot import appinfo
        self.assertEqual((appinfo.MAZE_PLANNER_TAG, appinfo.MAZE_IO_TAG), ("v24", "v24"))


if __name__ == "__main__":
    unittest.main()
