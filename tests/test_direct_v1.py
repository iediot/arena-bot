"""direct-v1: script mode, the game state from the page's WebSocket messages.

Synthetic message fixtures follow the schema derived from the public client (club_static_js_3001 module 70159 for
Flow, mazegame chunk for Maze). No Qt widgets, no screen, no keyboard, no network beyond 127.0.0.1 sockets.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

from arena_bot import appinfo  # noqa: E402
from arena_bot import flow_simple as fs  # noqa: E402
from arena_bot.direct import wsproto  # noqa: E402
from arena_bot.direct.flow_bot import DirectFlowController  # noqa: E402
from arena_bot.direct.flow_state import COLS, ROWS, FlowDirectState, moved_direction  # noqa: E402
from arena_bot.direct.maze_state import MazeDirectState  # noqa: E402
from arena_bot.direct.runner import DirectRunner  # noqa: E402
from arena_bot.direct.sources import (BridgeSource, CDPSource, Event, Recorder, ReplaySource,  # noqa: E402
                                      cdp_key_events, pick_target)
from arena_bot.model import Direction, GameState  # noqa: E402

EXT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "arena_bot", "direct", "extension")
NAMES = {"u": "up", "d": "down", "l": "left", "r": "right"}
STEP = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
OPP = {"up": "down", "down": "up", "left": "right", "right": "left"}


def xy(cells):
    return [{"x": x, "y": y} for x, y in cells]


def prepared(snake, food, obstacles=(), level=1, duration_ms=30000):
    return {"event": "levelPrepared", "snake": xy(snake), "food": {"x": food[0], "y": food[1]},
            "obstacles": xy(obstacles), "levelDuration": duration_ms}


def tick(snake, direction, tick_ms=150, effects=None, server_ts=1_000_000):
    return {"event": "gameTick", "snake": xy(snake), "direction": direction, "tickMs": tick_ms,
            "activeEffects": effects or {}, "serverTs": server_ts}


class FakeFlowServer:
    """The server rules as far as the client shows them: one move per tick in the last accepted direction (a
    reversal of the current direction is ignored), growth on food, a new food and sometimes a powerup with it,
    death on a wall/bar/body cell, levelEnded at the clock."""

    def __init__(self, seed=1, obstacles=(), tick_ms=150, duration_s=60.0, item_every=3):
        self.rng = random.Random(seed)
        self.obstacles = set(obstacles)
        self.snake = [(5, 7), (4, 7), (3, 7)]
        self.dir = "right"
        self.pending = None
        self.tick_ms = tick_ms
        self.duration_s = duration_s
        self.t = 0.0
        self.eaten = 0
        self.item_every = item_every
        self.item = None
        self.score = 0
        self.dead = False
        self.food = self._free()

    def _free(self):
        while True:
            c = (self.rng.randrange(COLS), self.rng.randrange(ROWS))
            if c not in self.snake and c not in self.obstacles and c != getattr(self, "food", None):
                return c

    def key(self, name):
        self.pending = name

    def start(self):
        return [prepared(self.snake, self.food, self.obstacles, duration_ms=int(self.duration_s * 1000)),
                {"event": "levelStarted"}]

    def step(self):
        out = []
        if self.pending and self.pending != OPP[self.dir]:
            self.dir = self.pending
        self.pending = None
        dx, dy = STEP[self.dir]
        h = (self.snake[0][0] + dx, self.snake[0][1] + dy)
        grow = h == self.food
        body = self.snake if grow else self.snake[:-1]
        if not (0 <= h[0] < COLS and 0 <= h[1] < ROWS) or h in self.obstacles or h in body:
            self.dead = True
            return [{"event": "levelEnded", "totalScore": self.score, "direction": self.dir, "winner": 0}]
        self.snake = [h] + body
        self.t += self.tick_ms / 1000.0
        out.append(tick(self.snake, self.dir, self.tick_ms))
        if grow:
            self.eaten += 1
            self.score += 1
            self.food = self._free()
            m = {"event": "foodEaten", "snake": xy(self.snake), "food": {"x": self.food[0], "y": self.food[1]},
                 "totalScore": self.score}
            if self.item is None and self.eaten % self.item_every == 0:
                c = self._free()
                self.item = c
                m["superFood"] = {"x": c[0], "y": c[1], "type": "extra50Points"}
            out.append(m)
        elif self.item is not None and h == self.item:
            self.item = None
            self.score += 50
            self.snake = [h] + self.snake          # the server's grown body
            out.append({"event": "superFoodEaten", "superFood": {"type": "extra50Points"}, "snake": xy(self.snake),
                        "totalScore": self.score, "comboSlots": ["extra50Points", None, None]})
        if self.t >= self.duration_s:
            out.append({"event": "levelEnded", "totalScore": self.score, "direction": self.dir, "nextLevel": 2})
        return out


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def play(seed, ticks, lat_frac=0.4, obstacles=(), item_every=3, late_p=0.0):
    """Runs DirectRunner against FakeFlowServer on a virtual clock. A key reaches the server ``lat_frac`` of a tick
    after the tick that triggered it (>= 1.0: a tick late)."""
    srv = FakeFlowServer(seed, obstacles, item_every=item_every)
    clock = Clock()
    presses = []

    class Sender:
        def tap(self, letter):
            presses.append(letter)

    class Src:
        observes_outgoing = True

    runner = DirectRunner(Src(), Sender(), clock=clock)
    for m in srv.start():
        runner.handle(Event(clock(), False, m))
    late = []                       # (deliver at tick index, name)
    for k in range(ticks):
        for at_k, name in [x for x in late if x[0] <= k]:
            srv.key(name)
            late.remove((at_k, name))
        msgs = srv.step()
        clock.t += srv.tick_ms / 1000.0
        for m in msgs:
            n0 = len(presses)
            runner.handle(Event(clock(), False, m))
            for letter in presses[n0:]:
                runner.handle(Event(clock(), True, {"type": "changeDirection", "direction": NAMES[letter]}))
                if lat_frac < 1.0 and not (late_p and srv.rng.random() < late_p):
                    srv.key(NAMES[letter])
                else:
                    late.append((k + 1 + max(1, int(lat_frac)), NAMES[letter]))
        if srv.dead or runner.flow.state.phase != "running":
            break
    return srv, runner, presses


# ---------------------------------------------------------------------------------------------------- wsproto
class TestWsProto(unittest.TestCase):
    def test_frames_roundtrip(self):
        for n in (0, 5, 125, 126, 65535, 70000):
            for mask in (False, True):
                payload = os.urandom(n)
                r = wsproto.FrameReader()
                data = wsproto.encode_frame(payload, wsproto.OP_BIN, mask=mask)
                r.feed(data[:1])
                self.assertIsNone(r.next())
                r.feed(data[1:])
                self.assertEqual(r.next(), (wsproto.OP_BIN, payload))

    def test_fragmented_text(self):
        r = wsproto.FrameReader()
        a = bytearray(wsproto.encode_frame(b"hel", wsproto.OP_TEXT))
        a[0] &= 0x7F                                        # FIN off
        b = bytearray(wsproto.encode_frame(b"lo", wsproto.OP_CONT))
        r.feed(bytes(a) + bytes(b))
        self.assertEqual(r.next(), (wsproto.OP_TEXT, b"hello"))

    def test_accept_key_rfc_example(self):
        self.assertEqual(wsproto.accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")


# ---------------------------------------------------------------------------------------------------- Flow state
class TestFlowState(unittest.TestCase):
    def test_moved_direction_matches_client(self):
        self.assertEqual(moved_direction((5, 5), (4, 5)), "right")
        self.assertEqual(moved_direction((0, 5), (20, 5)), "right")        # wrap counts the other way
        self.assertEqual(moved_direction((5, 4), (5, 5)), "up")

    def test_level_tick_food_item_combo_end(self):
        s = FlowDirectState()
        s.feed(prepared([(5, 7), (4, 7), (3, 7)], (9, 7), [(10, 3), (10, 4)], duration_ms=40000), 10.0)
        self.assertEqual(s.phase, "prepared")
        self.assertEqual(s.direction, "r")                                 # from the body when no field
        self.assertEqual(s.obstacles, frozenset({(10, 3), (10, 4)}))
        self.assertEqual(s.clock_left(12.0), 40.0)                         # not started
        s.feed({"event": "levelStarted"}, 11.0)
        s.feed(tick([(6, 7), (5, 7), (4, 7)], "right", 140, {"shield": 4000}), 11.15)
        self.assertEqual((s.direction, s.moved, s.tick_ms, s.tick_index), ("r", "r", 140, 1))
        self.assertAlmostEqual(s.clock_left(21.0), 30.0)
        self.assertAlmostEqual(s.effect_left_s("shield", 12.15), 3.0)
        s.feed({"event": "foodEaten", "snake": xy([(7, 7), (6, 7), (5, 7), (4, 7)]), "food": {"x": 1, "y": 1},
                "totalScore": 1, "superFood": {"x": 3, "y": 3, "type": "triplePoints"}}, 12.0)
        self.assertEqual(len(s.snake), 4)
        self.assertEqual(s.items(12.5), {(3, 3): "triple"})
        self.assertAlmostEqual(s.life(12.5)[(3, 3)], 7.5)                  # fix1: vision's / the server's 8 s
        s.feed({"event": "superFoodExpired", "snake": xy(s.snake)}, 20.0)  # learned: 8 s
        self.assertEqual(s.items(20.0), {})
        self.assertAlmostEqual(s.item_life_s(), 8.0)
        s.feed({"event": "foodEaten", "snake": xy(s.snake), "food": {"x": 2, "y": 2}, "totalScore": 2,
                "superFood": {"x": 4, "y": 4, "type": "extra50Points"}}, 21.0)
        self.assertAlmostEqual(s.item.expires_at, 29.0)
        s.feed({"event": "superFoodEaten", "superFood": {"type": "extra50Points"}, "snake": xy(s.snake),
                "totalScore": 52, "comboSlots": ["extra50Points", None, None]}, 22.0)
        self.assertEqual((s.combo_state(), s.total_score, s.item), ("open", 52, None))
        s.feed({"event": "levelEnded", "totalScore": 52, "direction": "up", "nextLevel": 2}, 51.0)
        self.assertEqual((s.phase, s.level, s.levels_cleared), ("ended", 2, 1))
        s.feed(prepared([(5, 7), (4, 7), (3, 7)], (9, 7), level=2), 54.0)
        self.assertEqual((s.phase, s.total_score, s.combo_slots[0]), ("prepared", 52, "extra50Points"))
        s.feed({"event": "levelEnded", "totalScore": 60, "direction": "up", "winner": 0}, 60.0)
        self.assertTrue(s.died)
        s.feed(prepared([(5, 7), (4, 7), (3, 7)], (9, 7)), 70.0)           # a new round resets the round state
        self.assertEqual((s.level, s.total_score, s.combo_slots), (1, None, (None, None, None)))

    def test_exact_expiry_field_wins(self):
        s = FlowDirectState()
        s.feed(prepared([(5, 7), (4, 7)], (9, 7)), 0.0)
        s.feed({"event": "foodEaten", "snake": xy([(9, 7), (8, 7), (7, 7)]), "food": {"x": 1, "y": 1},
                "totalScore": 1, "superFood": {"x": 3, "y": 3, "type": "shield", "expiresIn": 7000}}, 5.0)
        self.assertTrue(s.item.exact_expiry)
        self.assertAlmostEqual(s.item.expires_at, 12.0)

    def test_combo_states_and_triples(self):
        s = FlowDirectState()
        for slots, want in (([None, None, None], "empty"), (["extra50Points", "extra50Points", None], "open"),
                            (["extra50Points"] * 3, "done"), (["extra10Points", "extra50Points", None], "dead")):
            s.combo_slots = tuple(slots)
            self.assertEqual(s.combo_state(), want)
        for _ in range(3):
            s.feed({"event": "superFoodEaten", "superFood": {"type": "triplePoints"}, "snake": xy([(1, 1)]),
                    "totalScore": 9, "comboSlots": [None, None, None]}, 1.0)
        self.assertEqual(s.triples_eaten, 3)

    def test_game_state_is_vision_type_without_vision_flags(self):
        s = FlowDirectState()
        s.feed(prepared([(5, 7), (4, 7), (3, 7)], (9, 7), [(1, 1)]), 0.0)
        s.feed(tick([(5, 6), (5, 7), (4, 7)], "up"), 0.2)
        g = s.game_state(0.3)
        self.assertIsInstance(g, GameState)
        self.assertEqual((g.width, g.height, g.snake[0], g.direction), (21, 14, (5, 6), Direction.UP))
        self.assertEqual((g.display_frozen, g.jumped, g.turn_seen, g.confidence), (False, False, False, 1.0))
        self.assertEqual(g.food, frozenset({(9, 7)}))

    def test_bad_messages_ignored(self):
        s = FlowDirectState()
        for m in (None, [], {"event": "gameTick"}, {"event": "nope"}, {"event": "foodEaten", "snake": "x"}):
            s.feed(m, 1.0)
        self.assertEqual(s.phase, "idle")


# ---------------------------------------------------------------------------------------------------- decisions
class TestDirectFlowController(unittest.TestCase):
    def setUp(self):
        self.c = DirectFlowController(observes_outgoing=True)
        self.c.feed = lambda m, at, out=False: self.c.on_message(m, at, outgoing=out)

    def test_turns_toward_food_on_the_tick(self):
        c = self.c
        c.feed(prepared([(5, 7), (4, 7), (3, 7)], (5, 3)), 0.0)
        c.feed({"event": "levelStarted"}, 0.0)
        d = c.feed(tick([(5, 7), (4, 7), (3, 7)], "right"), 0.15)
        self.assertEqual(d.key, "u")
        self.assertEqual(d.plan.targets[-1], (5, 3))

    def test_straight_needs_no_key_and_one_decision_per_tick(self):
        c = self.c
        c.feed(prepared([(5, 7), (4, 7), (3, 7)], (12, 7)), 0.0)
        c.feed({"event": "levelStarted"}, 0.0)
        d = c.feed(tick([(5, 7), (4, 7), (3, 7)], "right"), 0.15)
        self.assertIsNone(d.key)
        self.assertIn("straight", d.reason)
        self.assertEqual(c.decide(0.16).reason, "already decided this tick")

    def test_in_flight_turn_is_walked_and_confirmed(self):
        c = self.c
        c.feed(prepared([(5, 7), (4, 7), (3, 7)], (5, 3)), 0.0)
        c.feed({"event": "levelStarted"}, 0.0)
        d = c.feed(tick([(5, 7), (4, 7), (3, 7)], "right"), 0.15)
        c.note_pressed(d.key, 0.16)
        c.feed({"type": "changeDirection", "direction": "up"}, 0.17, True)
        # the next tick arrives before the key acted (late): the plan starts after the forced "u"
        d2 = c.feed(tick([(6, 7), (5, 7), (4, 7)], "right"), 0.30)
        self.assertEqual(d2.forced, ("u",))
        self.assertIsNone(d2.key)
        d3 = c.feed(tick([(6, 6), (6, 7), (5, 7)], "up"), 0.45)
        self.assertEqual(d3.forced, ())
        self.assertEqual(c.stats.confirmed_late, 1)

    def test_lost_key_when_client_never_sent_it(self):
        c = self.c
        c.feed(prepared([(5, 7), (4, 7), (3, 7)], (5, 3)), 0.0)
        c.feed({"event": "levelStarted"}, 0.0)
        d = c.feed(tick([(5, 7), (4, 7), (3, 7)], "right"), 0.15)
        c.note_pressed(d.key, 0.16)
        d2 = c.feed(tick([(6, 7), (5, 7), (4, 7)], "right"), 0.45)     # no changeDirection observed in 0.29 s
        self.assertEqual(c.stats.lost, 1)
        self.assertEqual(d2.forced, ())
        self.assertEqual(d2.key, "u")                                   # pressed again

    def test_never_a_reversal_or_a_third_queued_key(self):
        c = self.c
        c.feed(prepared([(5, 7), (4, 7), (3, 7)], (1, 7)), 0.0)        # food straight behind
        c.feed({"event": "levelStarted"}, 0.0)
        d = c.feed(tick([(5, 7), (4, 7), (3, 7)], "right"), 0.15)
        self.assertNotEqual(d.key, "l")
        from arena_bot.direct.flow_bot import _Press
        c.queue = [_Press("u", 0.15, True, 1), _Press("l", 0.15, True, 1)]
        c._decided_tick = -1
        self.assertIsNone(c.decide(0.2).key)

    def test_round_policy_from_exact_state(self):
        c = self.c
        self.assertEqual(c.modes(), (frozenset({"extra10"}), False))   # combo empty: extra10 skipped (COMBO50)
        c.state.combo_slots = ("extra10Points", None, None)
        self.assertEqual(c.modes()[0], frozenset())
        c.state.eaten["triplePoints"] = 10
        from arena_bot.controller import Controller
        self.assertEqual(c.modes()[1], bool(Controller.T10_SURVIVE_V196 and not Controller.PLAY_ON_V199))
        c.T10_PLAY_ON = True                                            # v19.12 switch (off by default): plays on
        self.assertFalse(c.modes()[1])

    def test_plan_kwargs_exact_tick_and_helmet(self):
        c = self.c
        c.feed(prepared([(5, 7), (4, 7), (3, 7)], (5, 3)), 0.0)
        c.feed({"event": "levelStarted"}, 0.0)
        calls = []
        orig = fs.plan

        def spy(*a, **k):
            calls.append(k)
            return orig(*a, **k)
        fs.plan = spy
        try:
            c.feed(tick([(5, 7), (4, 7), (3, 7)], "right", 105, {"shield": 3000, "speedBoost": 5000}), 0.15)
        finally:
            fs.plan = orig
        k = calls[-1]
        self.assertAlmostEqual(k["tick_s"], 0.105)
        self.assertTrue(k["soft_walls"])
        self.assertFalse(k["wrap"])                                     # DIRECT_HELMET_WRAP off by default


class TestEndToEnd(unittest.TestCase):
    """The whole loop against the fake server (rules from the client); light: a few hundred ticks."""

    def test_open_board_eats_and_survives(self):
        for seed in (1, 2):
            srv, runner, presses = play(seed, 400)
            self.assertFalse(srv.dead, f"seed {seed}: died at len {len(srv.snake)}")
            self.assertGreater(srv.eaten, 12)
            self.assertEqual(runner.flow.stats.lost, 0)
            st = runner.flow.stats
            self.assertEqual(st.confirmed_late, 0)
            self.assertGreater(st.confirmed_on_time, 10)

    def test_with_bars(self):
        bars = [(10, y) for y in range(3, 11)] + [(x, 3) for x in range(14, 19)]
        srv, runner, _ = play(3, 400, obstacles=bars)
        self.assertFalse(srv.dead)
        self.assertGreater(srv.eaten, 8)

    def test_keys_one_tick_late_are_tracked_not_lost(self):
        srv, runner, presses = play(4, 150, lat_frac=1.0)
        st = runner.flow.stats
        self.assertGreater(st.confirmed_late, 0)
        self.assertEqual(st.lost, 0)

    def test_stale_tick_gets_no_key(self):
        clock = Clock()
        sent = []

        class Sender:
            def tap(self, k):
                sent.append(k)
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), Sender(), clock=clock)
        r.handle(Event(clock(), False, prepared([(5, 7), (4, 7), (3, 7)], (5, 3))))
        r.handle(Event(clock(), False, {"event": "levelStarted"}))
        clock.t += 1.0
        r.handle(Event(clock.t - 0.5, False, tick([(5, 7), (4, 7), (3, 7)], "right")))   # 0.5 s old (replayed)
        self.assertEqual(sent, [])
        self.assertEqual(r.stale_skipped, 1)
        r.handle(Event(clock(), False, tick([(6, 7), (5, 7), (4, 7)], "right")))
        self.assertEqual(sent, ["u"])

    def test_round_end_reported(self):
        said = []
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, say=said.append)
        r.handle(Event(1.0, False, prepared([(5, 7), (4, 7), (3, 7)], (5, 3))))
        r.handle(Event(2.0, False, {"event": "levelEnded", "totalScore": 7, "winner": 0}))
        self.assertEqual(r.rounds, [(0, 7, False)])
        self.assertIn("died in level 1", said[-1])


# ---------------------------------------------------------------------------------------------------- Maze
class TestMazeState(unittest.TestCase):
    def test_prepare_and_ticks(self):
        s = MazeDirectState()
        s.feed({"event": "maze:levelPrepared", "level": 1, "totalLevels": 5, "levelDuration": 60000, "lives": 3,
                "levelConfig": {"cols": 5, "rows": 3, "tick_ms": 150}, "tunnelRows": [1],
                "walls": ["11111", "00000", "11111"],
                "pellets": [{"x": 1, "y": 1, "t": "normal"}, {"x": 2, "y": 1, "t": "power", "p": "freeze"},
                            {"x": 3, "y": 1, "t": "mystery"}],
                "player": {"x": 0, "y": 1, "dir": "right"},
                "ghosts": [{"id": 1, "x": 4, "y": 1, "released": True}, {"id": 2, "x": 4, "y": 1, "released": False}]},
               0.0)
        st = s.maze_state(0.1)
        self.assertEqual((st.width, st.height, st.player, st.wrap, st.direction), (5, 3, (0, 1), True,
                                                                                    Direction.RIGHT))
        self.assertEqual(len(st.walls), 10)
        self.assertEqual(st.pellets, frozenset({(1, 1), (3, 1)}))     # maze-script: vision parity (dots | orbs)
        self.assertEqual(st.bonuses, frozenset({(3, 1)}))
        self.assertIn(((2, 1), "freeze"), st.powerup_kinds)
        self.assertEqual(st.enemies, frozenset({(4, 1)}))
        s.feed({"event": "maze:tick", "player": {"x": 1, "y": 1, "dir": "right"},
                "ghosts": [{"id": 1, "x": 3, "y": 1, "released": True, "frightened": True, "eaten": False}],
                "effects": {"flameHunter": 5000}, "score": 10, "totalScore": 10, "lives": 3, "timeRemaining": 59000,
                "powerItem": {"power": "speed", "x": 2, "y": 2, "expiresIn": 6000}}, 0.2)
        s.feed({"event": "maze:pelletEaten", "x": 1, "y": 1, "type": "normal", "value": 10}, 0.2)
        st = s.maze_state(0.3)
        self.assertEqual(st.edible_enemies, frozenset({(3, 1)}))
        self.assertEqual(st.enemies, frozenset())
        self.assertEqual(st.pellets, frozenset({(3, 1)}))
        self.assertIn(((2, 2), "speed"), st.powerup_kinds)      # maze-script: vision kind names
        s.feed({"event": "maze:tick", "player": {"x": 1, "y": 1, "dir": "right"},
                "ghosts": [{"id": 1, "x": 3, "y": 1, "released": True, "frightened": False, "eaten": False}],
                "effects": {"freeze": 3000}}, 0.4)
        st = s.maze_state(0.5)
        # maze-script: vision parity, every turquoise (freeze) flame is edible; frozen_enemies stays empty
        self.assertEqual((st.frozen_enemies, st.enemies, st.edible_enemies), (frozenset(), frozenset(),
                                                                              frozenset({(3, 1)})))
        s.feed({"event": "maze:levelEnded"}, 1.0)
        self.assertEqual(s.phase, "over")


# ---------------------------------------------------------------------------------------------------- transports
class TestTransports(unittest.TestCase):
    def test_bridge_accepts_extension_origin_only(self):
        src = BridgeSource(port=0)
        try:
            with self.assertRaises(wsproto.WSClosed):
                wsproto.client_connect("127.0.0.1", src.port, "/x", origin="https://evil.example")
            conn = wsproto.client_connect("127.0.0.1", src.port, "/arena-direct",
                                          origin="chrome-extension://abcdefghijklmnop")
            frame = {"k": "in", "u": "wss://prod-iqos-club-arena.gft-dev.ro", "t": time.time() * 1000,
                     "d": json.dumps(tick([(5, 7), (4, 7)], "right"))}
            conn.send_text(json.dumps(frame))
            conn.send_text(json.dumps(dict(frame, u="wss://other.example")))           # not the game socket
            conn.send_text(json.dumps({"k": "out", "u": frame["u"], "t": frame["t"],
                                       "d": json.dumps({"type": "changeDirection", "direction": "up"})}))
            conn.send_text(json.dumps({"k": "meta", "vis": "visible", "fps": 60}))
            got, t0 = [], time.monotonic()
            while len(got) < 2 and time.monotonic() - t0 < 3.0:
                got += src.poll(0.1)
            time.sleep(0.1)
            got += src.poll(0.05)
            self.assertEqual([e.outgoing for e in got], [False, True])
            self.assertEqual(got[0].msg["event"], "gameTick")
            self.assertEqual(src.meta.get("fps"), 60)
            conn.close()
        finally:
            src.close()

    def test_bridge_refuses_non_local_bind(self):
        with self.assertRaises(ValueError):
            BridgeSource(port=0, host="0.0.0.0")

    def test_cdp_filters_game_socket(self):
        src = CDPSource(connect=False)
        src.handle("Network.webSocketCreated", {"requestId": "A", "url": "wss://prod-iqos-club-arena.gft-dev.ro/"})
        src.handle("Network.webSocketCreated", {"requestId": "B", "url": "wss://ws-iqos-club-activity-feed"})
        tick_json = json.dumps(tick([(5, 7)], "up"))
        src.handle("Network.webSocketFrameReceived", {"requestId": "A", "timestamp": 5.0,
                                                      "response": {"opcode": 1, "payloadData": tick_json}})
        src.handle("Network.webSocketFrameReceived", {"requestId": "B", "timestamp": 5.0,
                                                      "response": {"opcode": 1, "payloadData": tick_json}})
        src.handle("Network.webSocketFrameSent", {"requestId": "A", "timestamp": 5.1,
                                                  "response": {"opcode": 1, "payloadData":
                                                               '{"type":"changeDirection","direction":"up"}'}})
        src.handle("Network.webSocketFrameReceived", {"requestId": "A", "response": {"opcode": 2,
                                                                                     "payloadData": "AAA="}})
        ev = src.poll(0.01)
        self.assertEqual([(e.outgoing, e.msg.get("event") or e.msg.get("type")) for e in ev],
                         [(False, "gameTick"), (True, "changeDirection")])

    def test_pick_target_and_key_events(self):
        t = pick_target([{"type": "page", "url": "https://example.com", "webSocketDebuggerUrl": "ws://x"},
                         {"type": "page", "url": "https://iqos.ro/club/arena", "webSocketDebuggerUrl": "ws://y"}])
        self.assertEqual(t["webSocketDebuggerUrl"], "ws://y")
        down, up = cdp_key_events("l")
        self.assertEqual((down["type"], down["key"], down["windowsVirtualKeyCode"]), ("rawKeyDown", "ArrowLeft", 37))
        self.assertEqual(up["type"], "keyUp")

    def test_recorder_replay_roundtrip(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "r.jsonl")
            rec = Recorder(p)
            rec.event(Event(1.0, False, tick([(1, 1)], "up")))
            rec.key("u", 1.01, "why")
            rec.event(Event(1.2, True, {"type": "changeDirection", "direction": "up"}))
            rec.close()
            with open(p) as f:
                lines = [ln for ln in f if '"msg"' in ln]
            ev = ReplaySource(lines).poll()
            self.assertEqual([(e.at, e.outgoing) for e in ev], [(1.0, False), (1.2, True)])
        finally:
            shutil.rmtree(d)


# ---------------------------------------------------------------------------------------------------- app model
class TestAppModel(unittest.TestCase):
    def setUp(self):
        # Script mode is gated to SCRIPT_PLATFORMS (macOS); these tests check the settings logic on any OS
        saved = appinfo.SCRIPT_PLATFORMS
        appinfo.SCRIPT_PLATFORMS = (sys.platform,)
        self.addCleanup(setattr, appinfo, "SCRIPT_PLATFORMS", saved)

    def test_script_mode_platform_gate(self):
        appinfo.SCRIPT_PLATFORMS = ("darwin",)
        self.assertTrue(appinfo.script_supported("darwin"))
        self.assertFalse(appinfo.script_supported("win32"))
        self.assertFalse(appinfo.script_supported("linux"))
        appinfo.SCRIPT_PLATFORMS = ("no-such-os",)
        self.assertEqual(appinfo.effective_source("script", "flow"), "vision")
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "s.json")
            appinfo.remember_source("script", p)
            self.assertEqual(appinfo.remembered_source(p), "vision")
        finally:
            shutil.rmtree(d)

    def test_source_setting(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "s.json")
            self.assertEqual(appinfo.remembered_source(p), "vision")
            self.assertTrue(appinfo.remember_source("script", p))
            self.assertFalse(appinfo.remember_source("telepathy", p))
            self.assertEqual(appinfo.remembered_source(p), "script")
            self.assertEqual(appinfo.remembered_transport(p), "extension")
            appinfo.remember_transport("cdp", p)
            self.assertEqual(appinfo.remembered_transport(p), "cdp")
            self.assertEqual(appinfo.remembered_game(p), appinfo.DEFAULT_GAME)    # other settings untouched
        finally:
            shutil.rmtree(d)

    def test_effective_source(self):
        self.assertEqual(appinfo.effective_source("script", "flow"), "script")
        self.assertEqual(appinfo.effective_source("script", "maze"), "script")     # maze-script
        self.assertEqual(appinfo.effective_source("vision", "flow"), "vision")

    def test_controller_hook_default_vision_and_direct_decision(self):
        from arena_bot.controller import Controller
        self.assertEqual(Controller.STATE_SOURCE, "vision")
        c = Controller(None, kind="flow", tracker=None, input_delay_ms=0)
        self.assertIsNone(c.process_direct(prepared([(5, 7), (4, 7), (3, 7)], (5, 3)), 0.0))
        c.process_direct({"event": "levelStarted"}, 0.0)
        dec = c.process_direct(tick([(5, 7), (4, 7), (3, 7)], "right"), 0.15)
        self.assertEqual(dec.plan.direction, Direction.UP)
        self.assertTrue(dec.reason.startswith("script: "))
        self.assertEqual(c.state.snake[0], (5, 7))

    def test_run_script_glue(self):
        from arena_bot.direct.app_glue import run_script
        cancel = threading.Event()
        taps = []

        class Src:
            observes_outgoing = True
            status = "fake"
            meta = {}

            def __init__(self):
                self.batches = [[Event(time.monotonic(), False, prepared([(5, 7), (4, 7), (3, 7)], (5, 3))),
                                 Event(time.monotonic(), False, {"event": "levelStarted"})],
                                [Event(time.monotonic(), False, tick([(5, 7), (4, 7), (3, 7)], "right"))]]

            def poll(self, t):
                if not self.batches:
                    cancel.set()
                    return []
                b = self.batches.pop(0)
                for e in b:
                    e.at = time.monotonic()
                return b

            def close(self):
                pass

        class Snd:
            def tap(self, k):
                taps.append(k)

            def close(self):
                pass
        said = []
        self.assertEqual(run_script("flow", True, "extension", cancel, said.append, record=False,
                                    built=(Src(), Snd())), "Stopped")
        self.assertEqual(taps, ["u"])
        self.assertIn("Script mode", said[0])
        # maze-script: run_script("maze", ...) now PLAYS Maze from the socket (real bridge, real keys) until
        # cancelled: never call it un-cancelled here. A pre-set cancel returns at once, no source or key built.
        done = threading.Event()
        done.set()
        self.assertEqual(run_script("maze", False, "extension", done, said.append, record=False,
                                    built=(Src(), Snd())), "Stopped")
        self.assertIn("Script mode plays Snake and Maze only", run_script("other", True, "extension", done,
                                                                         said.append))


# ---------------------------------------------------------------------------------------------------- extension
class TestExtension(unittest.TestCase):
    def test_manifest(self):
        with open(os.path.join(EXT, "manifest.json")) as f:
            m = json.load(f)
        self.assertEqual(m["manifest_version"], 3)
        worlds = [cs.get("world", "ISOLATED") for cs in m["content_scripts"]]
        self.assertEqual(worlds, ["MAIN", "ISOLATED"])
        self.assertNotIn("debugger", m.get("permissions", []))       # no DevTools from the extension
        for cs in m["content_scripts"]:
            self.assertEqual(cs["run_at"], "document_start")

    def test_hook_is_read_only(self):
        with open(os.path.join(EXT, "page_hook.js")) as f:
            js = f.read()
        # the only send on the game socket is the pass-through of the page's own call
        self.assertNotIn(".send(", js)                                    # no frame is ever sent by the hook
        self.assertEqual(js.count("send.apply("), 1)
        self.assertIn("return send.apply(this, arguments);", js)
        self.assertIn("prod-iqos-club-arena.gft-dev.ro", js)
        with open(os.path.join(EXT, "background.js")) as f:
            bg = f.read()
        self.assertIn('"ws://127.0.0.1:47811', bg)
        self.assertNotIn("chrome.tabs", bg)
        self.assertNotIn("chrome.scripting", bg)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_js_syntax(self):
        for name in ("page_hook.js", "relay.js", "background.js"):
            r = subprocess.run(["node", "--check", os.path.join(EXT, name)], capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
