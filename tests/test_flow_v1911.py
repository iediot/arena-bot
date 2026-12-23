"""v19.11: Script mode with the v19.10 restart gate and an automatic restart.

* Restart gate on exact server numbers: s0 = ``totalScore`` just before the round's first ``triplePoints`` pickup, the
  combo from the server's ``comboSlots``; the same projection, threshold and dead-combo rule as the vision gate
  (flow_combo.restart_projection / RESTART_THR_V1910 / RESTART_DEAD_MIN_THR); abandon = Controller._v1910_crash_dir.
* Auto restart: the server's round end arms the vision path's RestartAutomation (button scan + one native click);
  the next round's ``levelPrepared`` disarms it.

Fixture messages follow the client schema. No Qt, no screen, no OCR
engine (a fake reader feeds the real button geometry pipeline), no keyboard or mouse, no network.
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import threading
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

from arena_bot import appinfo  # noqa: E402
from arena_bot import flow_combo as fc  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.direct.autorestart import ScriptButtonScan, ScriptRestart  # noqa: E402
from arena_bot.direct.flow_bot import DirectFlowController  # noqa: E402
from arena_bot.direct.flow_state import COLS, ROWS, FlowDirectState  # noqa: E402
from arena_bot.direct.runner import DirectRunner  # noqa: E402
from arena_bot.direct.sources import Event, Recorder, ReplaySource  # noqa: E402
from arena_bot.native import Rect  # noqa: E402
from arena_bot.restart_vision import TextBox, find_game_button  # noqa: E402

SNAKE = [(5, 7), (4, 7), (3, 7)]
NAMES = {"u": "up", "d": "down", "l": "left", "r": "right"}
STEP = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
OPP = {"up": "down", "down": "up", "left": "right", "right": "left"}
X50, X10, X3 = "extra50Points", "extra10Points", "triplePoints"


def xy(cells):
    return [{"x": x, "y": y} for x, y in cells]


def out_prepare(level=1):
    return {"type": "prepareLevel", "userId": 1, "dcsId": "x", "level": level, "gameId": 1, "gameSignature": "s"}


def prepared(snake=SNAKE, food=(15, 2), obstacles=(), duration_ms=60000, **extra):
    m = {"event": "levelPrepared", "snake": xy(snake), "food": {"x": food[0], "y": food[1]},
         "obstacles": xy(obstacles), "levelDuration": duration_ms}
    m.update(extra)
    return m


def tick(snake=SNAKE, direction="right", effects=None, tick_ms=150):
    return {"event": "gameTick", "snake": xy(snake), "direction": direction, "tickMs": tick_ms,
            "activeEffects": effects or {}, "serverTs": 1_000_000}


def food(score, snake=SNAKE, nxt=(15, 2), item=None):
    m = {"event": "foodEaten", "snake": xy(snake), "food": {"x": nxt[0], "y": nxt[1]}, "totalScore": score}
    if item:
        m["superFood"] = {"x": item[0][0], "y": item[0][1], "type": item[1]}
    return m


def super_eaten(kind, score, slots, snake=SNAKE):
    return {"event": "superFoodEaten", "superFood": {"type": kind}, "snake": xy(snake), "totalScore": score,
            "comboSlots": list(slots)}


class _Settings:
    """A private settings.json (the gate threshold), never the user's."""

    def setUp(self):
        self._dir = tempfile.mkdtemp()
        self._env = os.environ.get(appinfo.SETTINGS_ENV)
        os.environ[appinfo.SETTINGS_ENV] = os.path.join(self._dir, "settings.json")
        self._sw = (Controller.RESTART_GATE_V1910, Controller.RESTART_LOG_V1910)
        # v19.13: the build default is 500 and the verdict may come at the triple's spawn (test_flow_v1913); these
        # tests pin v19.11's rules: threshold 300 (settings), decided at the pickup
        appinfo.save_settings({"snake_restart_threshold": 300})
        self._spawn = FlowDirectState.RESTART_AT_SPAWN_V1913
        FlowDirectState.RESTART_AT_SPAWN_V1913 = False

    def tearDown(self):
        FlowDirectState.RESTART_AT_SPAWN_V1913 = self._spawn
        Controller.RESTART_GATE_V1910, Controller.RESTART_LOG_V1910 = self._sw
        if self._env is None:
            os.environ.pop(appinfo.SETTINGS_ENV, None)
        else:
            os.environ[appinfo.SETTINGS_ENV] = self._env

    def threshold(self, v):
        appinfo.save_settings({"snake_restart_threshold": v})


def started(c, at=1.0, outgoing_level=1, **prep):
    if outgoing_level is not None:
        c.on_message(out_prepare(outgoing_level), at, outgoing=True)
    c.on_message(prepared(**prep), at)
    c.on_message({"event": "levelStarted"}, at + 0.01)
    return c.on_message(tick(), at + 0.2)


# ---------------------------------------------------------------------------------------------- the reducer
class TestRoundStart(unittest.TestCase):
    def test_outgoing_prepare_level_1_is_a_start(self):
        st = FlowDirectState()
        st.feed(out_prepare(1), 1.0, outgoing=True)
        st.feed(prepared(), 1.0)
        self.assertIs(st.from_start, True)
        self.assertFalse(st.late)

    def test_level_2_or_a_score_is_late(self):
        st = FlowDirectState()
        st.feed(out_prepare(3), 1.0, outgoing=True)
        st.feed(prepared(), 1.0)
        self.assertIs(st.from_start, False)
        st2 = FlowDirectState()
        st2.feed(prepared(totalScore=420), 1.0)
        self.assertIs(st2.from_start, False)
        self.assertEqual(st2.restart_verdict(300), ("keep", None, "joined late"))

    def test_replayed_join_is_late_unless_the_page_then_starts_level_1(self):
        st = FlowDirectState()
        st.feed(prepared(), 1.0)                         # the extension's replay: no outgoing prepareLevel
        self.assertIsNone(st.from_start)
        self.assertEqual(st.restart_verdict(300), (None, None, ""))
        st.feed({"event": "levelStarted"}, 2.0)
        self.assertIs(st.from_start, False)
        st2 = FlowDirectState()
        st2.feed(prepared(), 1.0)
        st2.feed({"type": "startLevel", "level": 1}, 1.5, outgoing=True)   # the user pressed Start: level 1 begins
        self.assertIs(st2.from_start, True)

    def test_a_round_after_a_seen_round_end_starts_at_level_1(self):
        st = FlowDirectState()
        st.feed(prepared(), 1.0)
        st.feed({"event": "levelStarted"}, 1.1)
        st.feed({"event": "levelEnded", "totalScore": 7, "winner": 0}, 5.0)
        rn = st.round_no
        st.feed(prepared(), 15.0)                         # after "Începe din nou": no outgoing frame needed
        self.assertEqual(st.round_no, rn + 1)
        self.assertIs(st.from_start, True)
        self.assertIsNone(st.t1)

    def test_t1_s0_and_combo_from_server_numbers(self):
        st = FlowDirectState()
        st.feed(out_prepare(), 1.0, outgoing=True)
        st.feed(prepared(), 1.0)
        st.feed(food(10), 2.0)
        st.feed(super_eaten(X50, 60, [X50, None, None]), 3.0)
        st.feed(super_eaten(X3, 180, [X50, None, None]), 4.0)
        self.assertEqual(st.t1, (4.0, 60, "open"))
        st.feed(super_eaten(X3, 540, [X50, None, None]), 5.0)     # the second triple changes nothing
        self.assertEqual(st.t1, (4.0, 60, "open"))
        self.assertEqual(st.restart_verdict(300), ("abandon", 120, "T1 s0 60, combo open: projection 120 vs 300"))
        self.assertEqual(st.restart_verdict(100)[0], "keep")

    def test_empty_slots_count_as_open_and_tiny_s0(self):
        st = FlowDirectState()
        st.feed(out_prepare(), 1.0, outgoing=True)
        st.feed(prepared(), 1.0)
        st.feed(food(1), 1.5)
        st.feed(super_eaten(X3, 3, [None, None, None]), 2.0)     # s0 = 1: no readable HUD x3 step, exact here
        self.assertEqual(st.t1, (2.0, 1, "open"))
        self.assertEqual(st.restart_verdict(300)[:2], ("abandon", 2))

    def test_done_combo_keeps_s0(self):
        st = FlowDirectState()
        st.feed(out_prepare(), 1.0, outgoing=True)
        st.feed(prepared(), 1.0)
        st.feed(super_eaten(X50, 381, [X50, X50, X50]), 2.0)
        st.feed(super_eaten(X3, 1143, [X50, X50, X50]), 3.0)
        self.assertEqual(st.restart_verdict(300)[:2], ("keep", 381))
        self.assertEqual(st.restart_verdict(500)[:2], ("abandon", 381))

    def test_dead_combo_before_any_triple(self):
        st = FlowDirectState()
        st.feed(out_prepare(), 1.0, outgoing=True)
        st.feed(prepared(), 1.0)
        st.feed(super_eaten(X50, 51, [X50, None, None]), 2.0)
        self.assertEqual(st.restart_verdict(300), (None, None, ""))
        st.feed(super_eaten(X10, 61, [X50, X10, None]), 3.0)
        self.assertEqual(st.dead_t, 3.0)
        self.assertEqual(st.restart_verdict(fc.RESTART_DEAD_MIN_THR)[0], "abandon")
        self.assertEqual(st.restart_verdict(150), (None, None, ""))     # below RESTART_DEAD_MIN_THR: wait for T1
        st.feed(super_eaten(X3, 600, [X50, X10, None]), 4.0)
        self.assertEqual(st.t1[1:], (61, "dead"))
        self.assertEqual(st.restart_verdict(150)[:2], ("abandon", 61))
        self.assertEqual(st.restart_verdict(50)[:2], ("keep", 61))

    def test_three_extra10_is_done_like_vision(self):
        st = FlowDirectState()
        st.feed(out_prepare(), 1.0, outgoing=True)
        st.feed(prepared(), 1.0)
        st.feed(super_eaten(X10, 10, [X10, None, None]), 2.0)
        self.assertIsNotNone(st.dead_t)                    # dead while only one of three is in
        st2 = FlowDirectState()
        st2.feed(out_prepare(), 1.0, outgoing=True)
        st2.feed(prepared(), 1.0)
        st2.feed({"event": "superFoodEaten", "superFood": {"type": X10}, "snake": xy(SNAKE), "totalScore": 60,
                  "comboSlots": [X10, X10, X10]}, 2.0)
        self.assertEqual(st2.t1_combo(), "done")


# ---------------------------------------------------------------------------------------------- the controller
class TestScriptGate(_Settings, unittest.TestCase):
    def ctrl(self):
        return DirectFlowController(observes_outgoing=False)

    def test_abandon_at_t1_turns_toward_the_nearest_wall(self):
        c = self.ctrl()
        started(c)
        c.on_message(food(10), 2.0)
        c.on_message(super_eaten(X50, 60, [X50, None, None]), 2.1)
        d = c.on_message(super_eaten(X3, 180, [X50, None, None]), 2.2)
        self.assertIsNotNone(d)
        self.assertTrue(d.reason.startswith("restart gate: T1 s0 60, combo open: projection 120 vs 300"), d.reason)
        want = Controller._v1910_crash_dir(COLS, ROWS, tuple(SNAKE), "r", frozenset(), False)
        self.assertEqual(want[0], "d")                      # (5,7) heading right: the bottom wall is nearest
        self.assertEqual(d.key, "d")
        self.assertEqual((c.stats.restart_abandon, c.stats.restart_keep, c.stats.crash_keys), (1, 0, 1))
        # straight on once the turn is done: no key, still abandoning
        down = [(5, 8), (5, 7), (4, 7)]
        d2 = c.on_message(tick(down, "down"), 2.4)
        self.assertIsNone(d2.key)
        self.assertIn("straight on into a fatal cell", d2.reason)

    def test_keep_plans_normally_and_settings_threshold(self):
        c = self.ctrl()
        started(c)
        c.on_message(super_eaten(X50, 381, [X50, X50, X50]), 2.0)
        d = c.on_message(super_eaten(X3, 1143, [X50, X50, X50]), 2.1)
        self.assertNotIn("restart gate", d.reason)
        self.assertEqual(c.verdict[1:3], ("keep", 381))
        self.threshold(500)
        c2 = self.ctrl()
        started(c2)
        c2.on_message(super_eaten(X50, 381, [X50, X50, X50]), 2.0)
        d2 = c2.on_message(super_eaten(X3, 1143, [X50, X50, X50]), 2.1)
        self.assertIn("projection 381 vs 500", d2.reason)

    def test_threshold_zero_keeps_every_round(self):
        self.threshold(0)
        c = self.ctrl()
        started(c)
        c.on_message(food(1), 2.0)
        d = c.on_message(super_eaten(X3, 3, [None, None, None]), 2.1)
        self.assertNotIn("restart gate", d.reason)
        self.assertEqual(c.verdict[1], "keep")

    def test_dead_combo_abandons_at_once(self):
        c = self.ctrl()
        started(c)
        c.on_message(super_eaten(X50, 51, [X50, None, None]), 2.0)
        d = c.on_message(super_eaten(X10, 61, [X50, X10, None]), 2.1)
        self.assertIn("combo dead before the first triple (threshold 300)", d.reason)

    def test_late_join_is_kept(self):
        c = self.ctrl()
        started(c, outgoing_level=None)
        c.on_message(food(1), 2.0)
        d = c.on_message(super_eaten(X3, 3, [None, None, None]), 2.1)
        self.assertNotIn("restart gate", d.reason)
        self.assertEqual(c.verdict[1:4], ("keep", None, "joined late"))

    def test_gate_off_logs_but_plays(self):
        Controller.RESTART_GATE_V1910 = False
        c = self.ctrl()
        started(c)
        d = c.on_message(super_eaten(X3, 0, [None, None, None]), 2.0)
        self.assertNotIn("restart gate", d.reason)
        self.assertEqual(c.stats.restart_abandon, 1)
        self.assertFalse(c.verdicts[-1][4])
        Controller.RESTART_LOG_V1910 = False
        c2 = self.ctrl()
        started(c2)
        c2.on_message(super_eaten(X3, 0, [None, None, None]), 2.0)
        self.assertIsNone(c2.verdict)

    def test_helmet_walls_do_not_count(self):
        c = self.ctrl()
        c.on_message(out_prepare(), 1.0, outgoing=True)
        c.on_message(prepared(), 1.0)
        c.on_message({"event": "levelStarted"}, 1.01)
        c.on_message(tick(effects={"shield": 6000}), 1.1)
        d = c.on_message(super_eaten(X3, 0, [None, None, None]), 1.15)
        self.assertIsNone(d.key)
        self.assertIn("no fatal cell in reach (helmet)", d.reason)
        # a bar in the row ahead: straight on into it, no key
        c2 = self.ctrl()
        c2.on_message(out_prepare(), 1.0, outgoing=True)
        c2.on_message(prepared(obstacles=[(9, 7)]), 1.0)
        c2.on_message({"event": "levelStarted"}, 1.01)
        c2.on_message(tick(effects={"shield": 6000}), 1.1)
        d2 = c2.on_message(super_eaten(X3, 0, [None, None, None]), 1.15)
        self.assertIsNone(d2.key)
        self.assertIn("straight on into a fatal cell in 4 moves", d2.reason)

    def test_no_key_while_one_is_in_flight(self):
        c = self.ctrl()
        started(c)
        c.note_pressed("u", 1.3)
        c.on_message(super_eaten(X3, 0, [None, None, None]), 1.31)
        d = c.on_message(tick([(6, 7), (5, 7), (4, 7)]), 1.4)
        self.assertIsNone(d.key)
        self.assertIn("key in flight", d.reason)

    def test_new_round_gets_a_new_verdict(self):
        c = self.ctrl()
        started(c)
        c.on_message(super_eaten(X3, 0, [None, None, None]), 2.0)
        self.assertEqual(c.verdict[1], "abandon")
        c.on_message({"event": "levelEnded", "totalScore": 0, "winner": 0}, 3.0)
        c.on_message(prepared(), 12.0)
        c.on_message({"event": "levelStarted"}, 12.1)
        d = c.on_message(tick(), 12.2)
        self.assertNotIn("restart gate", d.reason)
        c.on_message(super_eaten(X50, 400, [X50, None, None]), 13.0)
        c.on_message(super_eaten(X3, 1200, [X50, None, None]), 13.1)
        self.assertEqual([v[1] for v in c.verdicts], ["abandon", "keep"])


# ---------------------------------------------------------------------------------------------- fake server
class GateServer:
    """The game rules the gate needs: food +1, extra50 +50, extra10 +10, a triple x3, the x2 combo on the round's
    first three extras when all three are one kind. ``items``: the powerups spawned, in order, one per food eaten
    while none is on the board. Death on a wall, bar or body cell; levelEnded at the clock."""

    def __init__(self, items, seed=1, tick_ms=150, duration_s=60.0):
        self.rng = random.Random(seed)
        self.items = list(items)
        self.snake = list(SNAKE)
        self.dir, self.pending = "right", None
        self.tick_ms, self.duration_s, self.t = tick_ms, duration_s, 0.0
        self.score, self.slots, self.item = 0, [None, None, None], None
        self.dead, self.eaten, self.triple_tick, self.ticks, self.s0 = False, [], None, 0, None
        self.item = None
        self.food = self._free()

    def _free(self):
        while True:
            c = (self.rng.randrange(COLS), self.rng.randrange(ROWS))
            item = getattr(self, "item", None)
            if c not in self.snake and c != getattr(self, "food", None) and (item is None or c != item[0]):
                return c

    def start(self):
        return [prepared(self.snake, self.food, duration_ms=int(self.duration_s * 1000)), {"event": "levelStarted"}]

    def step(self):
        if self.pending and self.pending != OPP[self.dir]:
            self.dir = self.pending
        self.pending = None
        dx, dy = STEP[self.dir]
        h = (self.snake[0][0] + dx, self.snake[0][1] + dy)
        grow = h == self.food or (self.item is not None and h == self.item[0])
        body = self.snake if grow else self.snake[:-1]
        if not (0 <= h[0] < COLS and 0 <= h[1] < ROWS) or h in body:
            self.dead = True
            return [{"event": "levelEnded", "totalScore": self.score, "direction": self.dir, "winner": 0}]
        self.snake = [h] + body
        self.t += self.tick_ms / 1000.0
        self.ticks += 1
        out = [tick(self.snake, self.dir, tick_ms=self.tick_ms)]
        if h == self.food:
            self.score += 1
            self.food = self._free()
            m = food(self.score, self.snake, self.food)
            if self.item is None and self.items:
                self.item = (self._free(), self.items.pop(0))
                m["superFood"] = {"x": self.item[0][0], "y": self.item[0][1], "type": self.item[1]}
            out.append(m)
        elif self.item is not None and h == self.item[0]:
            kind = self.item[1]
            self.item = None
            self.eaten.append(kind)
            if kind == X3:
                if self.s0 is None:
                    self.s0 = self.score
                self.score *= 3
                if self.triple_tick is None:
                    self.triple_tick = self.ticks
            else:
                v = 50 if kind == X50 else 10
                n = sum(1 for s in self.slots if s)
                if n < 3:
                    self.slots[n] = kind
                    self.score = 2 * (self.score + v) if n == 2 and len(set(self.slots)) == 1 else self.score + v
                else:
                    self.score += v
            out.append(super_eaten(kind, self.score, self.slots, self.snake))
        if self.t >= self.duration_s:
            out.append({"event": "levelEnded", "totalScore": self.score, "direction": self.dir, "nextLevel": 2})
        return out


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def play(srv, ticks, restarter=None, said=None):
    clock = Clock()
    presses = []

    class Sender:
        def tap(self, letter):
            presses.append(letter)

    runner = DirectRunner(type("S", (), {"observes_outgoing": True})(), Sender(), clock=clock,
                          say=(said.append if said is not None else (lambda s: None)), restarter=restarter)
    runner.handle(Event(clock(), True, out_prepare(1)))
    for m in srv.start():
        runner.handle(Event(clock(), False, m))
    for _ in range(ticks):
        msgs = srv.step()
        clock.t += srv.tick_ms / 1000.0
        for m in msgs:
            n0 = len(presses)
            runner.handle(Event(clock(), False, m))
            for letter in presses[n0:]:
                runner.handle(Event(clock(), True, {"type": "changeDirection", "direction": NAMES[letter]}))
                srv.pending = NAMES[letter]
        if srv.dead or runner.flow.state.phase != "running":
            break
    return runner, clock


class TestGateEndToEnd(_Settings, unittest.TestCase):
    def test_low_t1_round_is_ended_within_seconds(self):
        srv = GateServer([X3], seed=3)
        said = []
        runner, _ = play(srv, 600, said=said)
        self.assertIn(X3, srv.eaten)
        self.assertTrue(srv.dead, "the abandoned round must end")
        self.assertLessEqual(srv.ticks - srv.triple_tick, 25)
        self.assertEqual(runner.flow.verdict[1], "abandon")
        self.assertTrue(any("abandoned (restart gate)" in s for s in said), said[-3:])
        self.assertTrue(any(s.startswith("Restart gate: abandon") for s in said))

    def test_kept_round_plays_on(self):
        self.threshold(0)
        srv = GateServer([X3, X50], seed=3)
        runner, _ = play(srv, 400)
        self.assertIn(X3, srv.eaten)
        self.assertFalse(srv.dead)
        self.assertEqual(runner.flow.verdict[1], "keep")

    def test_x50_combo_round_projection(self):
        # three extra50 then the triple: the x2 combo fired, s0 = 2 (s + 50)
        self.threshold(150)
        srv = GateServer([X50, X50, X50, X3], seed=5)
        runner, _ = play(srv, 1200)
        st = runner.flow.state
        self.assertIsNotNone(st.t1, srv.eaten)
        self.assertEqual(st.t1[2], "done")
        self.assertEqual(st.t1[1], srv.s0)
        self.assertEqual(runner.flow.verdict[1], "keep" if st.t1[1] >= 150 else "abandon")

    def test_recorder_notes_replay_cleanly(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "r.jsonl")
        rec = Recorder(path)
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, recorder=rec)
        r.handle(Event(1.0, True, out_prepare(1)))
        for m in (prepared(), {"event": "levelStarted"}, tick(), super_eaten(X3, 0, [None, None, None])):
            r.handle(Event(1.1, False, m))
        rec.key("d", 1.2, "restart gate")
        rec.close()
        with open(path) as f:
            lines = [json.loads(x) for x in f]
        self.assertTrue(any(x.get("note") == "restart_gate" and x.get("verdict") == "abandon" for x in lines))
        with open(path) as f:
            evs = list(ReplaySource(f).events())
        self.assertEqual(len(evs), 5)               # the 5 messages; key and note lines are skipped


# ---------------------------------------------------------------------------------------------- auto restart
BG = (40, 52, 56)


def result_card(w=1600, h=1200, cx=800, button_y=760):
    """The Snake result card after a death: "... nu ai completat nivelul." above a light "Începe din nou" pill
    (as tests/test_flow_v12_restart.py)."""
    img = np.empty((h, w, 3), np.uint8)
    img[:] = BG
    th, tw = 32, 260
    pw, ph = tw + 2 * th, int(th * 2.4)
    px, py = cx - pw // 2, button_y - ph // 2
    r = ph // 2
    fill = (244, 244, 246)
    cv2.rectangle(img, (px + r, py), (px + pw - 1 - r, py + ph - 1), fill, cv2.FILLED)
    for x in (px + r, px + pw - 1 - r):
        cv2.circle(img, (x, py + r), r, fill, cv2.FILLED)
    cv2.putText(img, "Incepe din nou", (cx - tw // 2, button_y + th // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 1.05,
                (28, 28, 32), 3, cv2.LINE_AA)
    boxes = [TextBox("Începe din nou", (cx - tw / 2, button_y - th / 2, tw, th), 0.95),
             TextBox("Deși ai obținut un scor bun, nu ai completat nivelul.", (cx - 380, button_y - 260, 760, 36),
                     1.0)]
    return img, boxes, (px + pw / 2, py + ph / 2)


class Screen:
    """One 1600 x 1200 display at scale 1. ``card``: the result card is shown. Captures crop the screen; the fake
    OCR reader returns the card's text boxes shifted into the crop. ``click`` hides the card (the page remounts)."""

    def __init__(self):
        self.img, self.boxes, self.button = result_card()
        self.blank = np.empty_like(self.img)
        self.blank[:] = BG
        self.card = False
        self.front = True
        self.clicks = []
        self.captures = []
        self.origin = (0, 0)
        self.on_click = None

    def displays(self):
        return [Rect(0, 0, 1600, 1200)]

    def target_window_bounds(self):
        return (0, 0, 1600, 1200)       # v19.13 WINDOW_ONLY: the Chrome window fills the display

    def capture(self, bounds, native=False):
        x, y, w, h = map(int, bounds)
        self.captures.append((x, y, w, h))
        self.origin = (x, y)
        src = self.img if self.card else self.blank
        return np.ascontiguousarray(src[y:y + h, x:x + w])

    def read(self, rgb):
        if not self.card:
            return []
        ox, oy = self.origin
        h, w = rgb.shape[:2]
        out = []
        for b in self.boxes:
            bx, by, bw, bh = b.rect
            if bx - ox >= 0 and by - oy >= 0 and bx - ox + bw <= w and by - oy + bh <= h:
                out.append(TextBox(b.text, (bx - ox, by - oy, bw, bh), b.confidence))
        return out

    def frontmost(self):
        return self.front

    def emergency_pressed(self):
        return False

    def release_all(self):
        pass

    def click(self, x, y):
        self.clicks.append((x, y))
        self.captures_at_click = list(self.captures)
        self.card = False
        if self.on_click:
            self.on_click()
        return True


def restarter(screen, roi=None, clock=None):
    scan = ScriptButtonScan(enabled=True, game="flow", reader=screen, detector=find_game_button)
    return ScriptRestart(screen, roi, automation=scan, clock=clock or Clock())


class TestAutoRestart(_Settings, unittest.TestCase):
    def round_over(self, r, clock, msg=None):
        r.handle(Event(clock(), True, out_prepare(1)))
        r.handle(Event(clock(), False, prepared()))
        r.handle(Event(clock(), False, {"event": "levelStarted"}))
        r.handle(Event(clock(), False, tick()))
        r.handle(Event(clock(), False, msg or {"event": "levelEnded", "totalScore": 4, "winner": 0}))

    def advance(self, r, clock, seconds, step=0.25):
        n = int(round(seconds / step))
        for _ in range(n):
            clock.t += step
            r.tick_restart()

    def test_death_card_clicked_once_then_new_round(self):
        clock, screen = Clock(), Screen()
        rs = restarter(screen, clock=clock)
        said = []
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, clock=clock, say=said.append,
                         restarter=rs)
        self.round_over(r, clock)
        self.assertTrue(rs.armed)
        self.advance(r, clock, 0.75)                 # before the card: no scan at all
        self.assertEqual(screen.captures, [])
        self.advance(r, clock, 1.25)                 # the card shows 2 s after onLose
        screen.card = True
        self.advance(r, clock, 2.0)
        self.assertEqual(len(screen.clicks), 1)
        bx, by = screen.clicks[0]
        self.assertLess(abs(bx - screen.button[0]) + abs(by - screen.button[1]), 4)
        self.assertTrue(any("Restart clicked" in s for s in said), said)
        self.advance(r, clock, 3.0)                  # the page remounts: no second click
        self.assertEqual(len(screen.clicks), 1)
        r.handle(Event(clock(), False, prepared()))  # the new round (no outgoing frame needed after a seen end)
        self.assertFalse(rs.armed)
        self.assertEqual(rs.rounds_started, 1)
        self.assertIs(r.flow.state.from_start, True)
        n = len(screen.captures)
        self.advance(r, clock, 2.0)
        self.assertEqual(len(screen.captures), n)    # no scans while a round runs

    def test_quick_scan_with_a_calibrated_board(self):
        clock, screen = Clock(), Screen()
        rs = restarter(screen, roi=[600, 500, 420, 280], clock=clock)
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, clock=clock, restarter=rs)
        self.round_over(r, clock)
        screen.card = True
        self.advance(r, clock, 2.0)
        self.assertEqual(len(screen.clicks), 1)
        before = screen.captures_at_click
        self.assertEqual(len(before), 2)                       # two quick-scan sightings, then the click
        self.assertNotIn((0, 0, 1600, 1200), before)           # no full-window scan was needed

    def test_no_click_without_chrome_in_front(self):
        clock, screen = Clock(), Screen()
        screen.front = False
        rs = restarter(screen, clock=clock)
        said = []
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, clock=clock, say=said.append,
                         restarter=rs)
        self.round_over(r, clock)
        screen.card = True
        self.advance(r, clock, 4.0)
        self.assertEqual(screen.clicks, [])
        self.assertTrue(any("waits for Chrome in front" in s for s in said), said)
        screen.front = True
        self.advance(r, clock, 2.0)
        self.assertEqual(len(screen.clicks), 1)

    def test_level_end_with_next_level_and_session_replaced_do_not_arm(self):
        clock, screen = Clock(), Screen()
        rs = restarter(screen, clock=clock)
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, clock=clock, restarter=rs)
        self.round_over(r, clock, {"event": "levelEnded", "totalScore": 40, "nextLevel": 2})
        self.assertFalse(rs.armed)
        r.handle(Event(clock(), False, {"event": "sessionReplaced", "message": "x"}))
        self.assertFalse(rs.armed)
        screen.card = True
        self.advance(r, clock, 4.0)
        self.assertEqual(screen.clicks, [])

    def test_win_card_scanned_at_once_and_kill_switch(self):
        clock, screen = Clock(), Screen()
        rs = restarter(screen, clock=clock)
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, clock=clock, restarter=rs)
        self.round_over(r, clock, {"event": "levelEnded", "totalScore": 9, "winner": 1})
        screen.card = True
        self.advance(r, clock, 1.0)                  # no card delay after a clear: two sightings 0.5 s apart
        self.assertEqual(len(screen.clicks), 1)
        saved = ScriptRestart.AUTO_RESTART
        try:
            ScriptRestart.AUTO_RESTART = False
            clock2, screen2 = Clock(), Screen()
            rs2 = restarter(screen2, clock=clock2)
            r2 = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, clock=clock2, restarter=rs2)
            self.round_over(r2, clock2)
            screen2.card = True
            self.advance(r2, clock2, 4.0)
            self.assertEqual(screen2.clicks, [])
        finally:
            ScriptRestart.AUTO_RESTART = saved

    def test_user_clicked_first(self):
        clock, screen = Clock(), Screen()
        rs = restarter(screen, clock=clock)
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, clock=clock, restarter=rs)
        self.round_over(r, clock)
        r.handle(Event(clock(), False, prepared()))  # the user pressed it before the scan
        self.assertFalse(rs.armed)
        screen.card = True
        self.advance(r, clock, 4.0)
        self.assertEqual(screen.clicks, [])

    def test_notice_when_no_button_appears(self):
        saved = ScriptRestart.SCAN_BUDGET_V1913
        ScriptRestart.SCAN_BUDGET_V1913 = False      # v19.13 stops at MAX_SCANS (about 20 s) before this notice
        try:
            self._notice_when_no_button_appears()
        finally:
            ScriptRestart.SCAN_BUDGET_V1913 = saved

    def _notice_when_no_button_appears(self):
        clock, screen = Clock(), Screen()
        rs = restarter(screen, clock=clock)
        said = []
        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), None, clock=clock, say=said.append,
                         restarter=rs)
        self.round_over(r, clock)
        self.advance(r, clock, ScriptRestart.NOTICE_S + 1.0, step=0.5)
        self.assertTrue(any("No new round after" in s for s in said))
        self.assertEqual(screen.clicks, [])

    def test_abandon_then_restart_end_to_end(self):
        """The gate ends a low round; the server's levelEnded arms the restart; one click; the next round runs."""
        clock, screen = Clock(), Screen()
        rs = restarter(screen, clock=clock)
        srv = GateServer([X3], seed=3)
        presses, said = [], []

        class Sender:
            def tap(self, letter):
                presses.append(letter)

        r = DirectRunner(type("S", (), {"observes_outgoing": True})(), Sender(), clock=clock, say=said.append,
                         restarter=rs)
        r.handle(Event(clock(), True, out_prepare(1)))
        for m in srv.start():
            r.handle(Event(clock(), False, m))
        for _ in range(600):
            msgs = srv.step()
            clock.t += srv.tick_ms / 1000.0
            for m in msgs:
                n0 = len(presses)
                r.handle(Event(clock(), False, m))
                for letter in presses[n0:]:
                    srv.pending = NAMES[letter]
            if srv.dead:
                break
        self.assertTrue(srv.dead)
        self.assertTrue(rs.armed)
        nxt = GateServer([], seed=4)
        screen.on_click = lambda: setattr(self, "_pending_round", nxt)
        self._pending_round = None
        self.advance(r, clock, 1.75)
        screen.card = True
        for _ in range(16):
            clock.t += 0.25
            r.tick_restart()
            if self._pending_round is not None:
                for m in self._pending_round.start():
                    r.handle(Event(clock(), False, m))
                self._pending_round = None
        self.assertEqual(len(screen.clicks), 1)
        self.assertFalse(rs.armed)
        self.assertEqual(r.flow.state.phase, "running")
        self.assertEqual(r.flow.state.round_no, 2)
        self.assertEqual(r.rounds[-1][1], srv.score)

    def test_run_script_glue_with_restarter(self):
        from arena_bot.direct.app_glue import run_script
        cancel = threading.Event()
        clock_screen = Screen()
        rs = restarter(clock_screen, clock=lambda: self._t)
        self._t = 50.0
        batches = [[Event(0, True, out_prepare(1)), Event(0, False, prepared()),
                    Event(0, False, {"event": "levelStarted"}), Event(0, False, tick())],
                   [Event(0, False, {"event": "levelEnded", "totalScore": 2, "winner": 0})]]
        polls = {"n": 0}
        test = self

        class Src:
            observes_outgoing = True
            status = "fake"
            meta = {}

            def poll(self, t):
                polls["n"] += 1
                test._t += 0.25
                if polls["n"] == 8:
                    clock_screen.card = True
                if clock_screen.clicks or polls["n"] > 60:
                    cancel.set()
                if batches:
                    b = batches.pop(0)
                    for e in b:
                        e.at = test._t
                    return b
                return []

            def close(self):
                pass
        said = []
        self.assertEqual(run_script("flow", False, "extension", cancel, said.append, record=False,
                                    built=(Src(), None), restarter=rs), "Stopped")
        self.assertEqual(len(clock_screen.clicks), 1)

    def test_glue_restarter_uses_the_key_senders_io(self):
        from arena_bot.direct import app_glue, autorestart
        made = []

        class NoScan:                                # no OCR warm-up thread in a unit test
            def __init__(self, **kw):
                self.gate = None

        class Io:
            pass

        class Snd:
            io = Io()
        saved, saved_scan = ScriptRestart.AUTO_RESTART, autorestart.ScriptButtonScan
        autorestart.ScriptButtonScan = NoScan
        try:
            rs = app_glue.build_restarter(Snd(), make_io=lambda: made.append(1))
            self.assertIs(rs.io, Snd.io)             # the extension's key sender's DesktopIO, not a new one
            self.assertEqual(made, [])
            ScriptRestart.AUTO_RESTART = False
            self.assertIsNone(app_glue.build_restarter(Snd()))
        finally:
            ScriptRestart.AUTO_RESTART = saved
            autorestart.ScriptButtonScan = saved_scan


if __name__ == "__main__":
    unittest.main()
