"""maze-script: the Maze bot played from the game's WebSocket messages.

The messages here are synthetic, in the schema the game client reads. No Qt, no screen, no
keyboard, no network beyond 127.0.0.1.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

from arena_bot import appinfo  # noqa: E402
from arena_bot.direct import maze_bot, wsproto  # noqa: E402
from arena_bot.direct.autorestart import ScriptRestart  # noqa: E402
from arena_bot.direct.maze_bot import MazeScriptSession, Outcome, PassiveCapture, run_maze_script  # noqa: E402
from arena_bot.direct.maze_state import KIND_TO_VISION, MazeDirectState, ScriptMazeTracker  # noqa: E402
from arena_bot.direct.sources import BridgeSource, Event, Recorder  # noqa: E402
from arena_bot.maze import MazeState  # noqa: E402
from arena_bot.maze_motion import MotionMazeState  # noqa: E402
from arena_bot.model import Direction  # noqa: E402


# ------------------------------------------------------------------------------------------------- fixtures
def small_level(**kw):
    """7x5 board: a ring corridor around a 3x1 block, tunnel row 2."""
    walls = ["1111111",
             "1000001",
             "0011100",
             "1000001",
             "1111111"]
    m = {"event": "maze:levelPrepared", "level": 1, "totalLevels": 5, "levelDuration": 90000, "lives": 3,
         "maxLives": 3, "totalScore": 0, "totalPellets": 9, "levelConfig": {"cols": 7, "rows": 5, "tick_ms": 160},
         "tunnelRows": [2], "walls": walls,
         "pellets": [{"x": x, "y": 1, "t": "normal"} for x in (2, 3, 4, 5)] +
                    [{"x": x, "y": 3, "t": "normal"} for x in (1, 2, 3, 4)] + [{"x": 5, "y": 3, "t": "mystery"}],
         "player": {"x": 1, "y": 1, "dir": "right"},
         "ghosts": [{"id": 0, "x": 5, "y": 3, "released": True}, {"id": 1, "x": 5, "y": 3, "released": False}]}
    m.update(kw)
    return m


def tick(px, py, ghosts=(), **kw):
    m = {"event": "maze:tick", "player": {"x": px, "y": py, "dir": kw.pop("dir", "right")},
         "ghosts": [dict({"released": True, "frightened": False, "eaten": False}, **g) for g in ghosts],
         "effects": kw.pop("effects", {}), "paused": 0, "score": 0, "totalScore": 0, "lives": 3,
         "timeRemaining": kw.pop("timeRemaining", 80000)}
    m.update(kw)
    return m


class FakeIO:
    def __init__(self):
        self.taps, self.front, self.esc, self.clicks = [], True, False, []

    def tap(self, d, hold=None):
        self.taps.append(d)
        return True

    def frontmost(self):
        return self.front

    def emergency_pressed(self):
        return self.esc

    def release_all(self):
        pass

    def click(self, x, y):
        self.clicks.append((x, y))
        return True


class FakeSource:
    def __init__(self):
        self.q, self.clients, self.frames, self.meta, self.status = [], 1, 0, {}, "fake"
        self.lock = threading.Lock()

    def push(self, at, msg, out=False):
        with self.lock:
            self.q.append(Event(at, out, msg))
            self.frames += 1

    def poll(self, timeout=0.0):
        with self.lock:
            out, self.q = self.q, []
        if not out and timeout:
            time.sleep(min(timeout, 0.005))
        return out

    def close(self):
        pass


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeRestarter:
    def __init__(self):
        self.log = []

    def round_over(self, at, won=False):
        self.log.append(("over", won))

    def level_prepared(self, at):
        self.log.append(("prepared",))
        return None

    def cancel(self, at, why):
        self.log.append(("cancel", why))

    def tick(self, cancelled=lambda: False, now=None):
        return None


# ------------------------------------------------------------------------------------------------- parser
class TestParser(unittest.TestCase):
    def test_level_prepared_to_vision_state(self):
        s = MazeDirectState()
        s.feed(small_level(), 1.0)
        st = s.maze_state(1.0)
        self.assertIsInstance(st, MazeState)
        self.assertEqual((st.width, st.height, st.player, st.wrap, st.direction), (7, 5, (1, 1), True,
                                                                                    Direction.RIGHT))
        self.assertEqual(st.bonuses, frozenset({(5, 3)}))
        # vision parity: pellets = white dots | orbs
        self.assertEqual(st.pellets, frozenset({(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (3, 3), (4, 3),
                                                (5, 3)}))
        self.assertEqual(st.enemies, frozenset({(5, 3)}))        # the unreleased flame is not drawn
        self.assertEqual((st.frozen_enemies, st.hazards), (frozenset(), frozenset()))
        self.assertTrue(s.synced)
        self.assertEqual(s.phase, "prepared")

    def test_kinds_in_vision_vocabulary(self):
        self.assertEqual(KIND_TO_VISION["shield"], "utility")
        self.assertEqual(KIND_TO_VISION["triple"], "goldRush")
        self.assertEqual(KIND_TO_VISION["frenzy"], "flameHunter")
        s = MazeDirectState()
        s.feed(small_level(), 1.0)
        s.feed({"event": "maze:powerSpawned", "power": "triple", "x": 5, "y": 1, "expiresIn": 8000}, 1.1)
        st = s.maze_state(1.2)
        self.assertEqual(dict(st.powerup_kinds), {(5, 1): "goldRush"})
        self.assertEqual(s.extras(1.2)["power"]["kind"], "triple")
        self.assertAlmostEqual(s.extras(1.2)["power"]["left_s"], 7.9, places=3)

    def test_diamond_cell_is_never_a_dot(self):
        """maze-diamond-miss (b): a diamond on a dot cell must not also be emitted as a dot (or an orb)."""
        s = MazeDirectState()
        s.feed(small_level(), 1.0)
        s.feed({"event": "maze:levelStarted", "startTime": 0}, 1.05)
        s.feed({"event": "maze:powerSpawned", "power": "goldRush", "x": 3, "y": 1, "expiresIn": 8000}, 1.1)
        s.feed(tick(1, 1, [{"id": 0, "x": 5, "y": 3}],
                    powerItem={"power": "goldRush", "x": 5, "y": 3, "expiresIn": 8000}), 1.2)   # moved onto an orb
        s.feed({"event": "maze:powerSpawned", "power": "goldRush", "x": 3, "y": 1, "expiresIn": 8000}, 1.3)
        for at in (1.1, 1.25, 1.35):
            st = s.maze_state(at)
            icons = set(st.powerups)
            self.assertTrue(icons)
            self.assertFalse(icons & set(st.pellets), at)
            self.assertFalse(icons & set(st.bonuses), at)
            for c in icons:
                self.assertEqual(dict(st.powerup_kinds)[c], "goldRush")
        # the dot is still there for the server: it comes back once the icon is gone
        s.feed({"event": "maze:powerExpired"}, 1.4)
        self.assertIn((3, 1), s.maze_state(1.4).pellets)

    def test_flames_edible_frightened_and_freeze(self):
        s = MazeDirectState()
        s.feed(small_level(), 1.0)
        s.feed(tick(1, 1, [{"id": 0, "x": 4, "y": 3, "frightened": True}], effects={"flameHunter": 6000}), 1.2)
        st = s.maze_state(1.2)
        self.assertEqual((st.enemies, st.edible_enemies), (frozenset(), frozenset({(4, 3)})))
        self.assertAlmostEqual(s.effect_left_s("flameHunter", 1.7), 5.5)
        # freeze: every live flame turquoise -> edible (vision parity), never frozen_enemies
        s.feed(tick(1, 1, [{"id": 0, "x": 4, "y": 3}], effects={"freeze": 3000}), 1.4)
        st = s.maze_state(1.4)
        self.assertEqual((st.enemies, st.edible_enemies, st.frozen_enemies), (frozenset(), frozenset({(4, 3)}),
                                                                              frozenset()))
        # eaten flames are not drawn
        s.feed(tick(1, 1, [{"id": 0, "x": 4, "y": 3, "eaten": True}]), 1.6)
        self.assertEqual(s.maze_state(1.6).enemies | s.maze_state(1.6).edible_enemies, frozenset())

    def test_fractional_flame_covers_two_cells_and_heading(self):
        s = MazeDirectState()
        s.feed(small_level(), 1.0)
        s.feed(tick(1, 1, [{"id": 0, "x": 4.5, "y": 3}]), 1.2)
        self.assertEqual(s.maze_state(1.2).enemies, frozenset({(4, 3), (5, 3)}))
        s.feed(tick(1, 1, [{"id": 0, "x": 4.0, "y": 3}]), 1.36)
        g = s.ghosts[0]
        self.assertEqual(g.heading, Direction.LEFT)
        self.assertEqual(s.extras(1.4)["flames"][0]["heading"], "left")

    def test_player_heading_from_motion_and_tunnel(self):
        s = MazeDirectState()
        s.feed(small_level(), 1.0)
        s.feed(tick(0, 2, dir="left"), 1.2)
        s.feed(tick(6, 2, dir="left"), 1.36)            # through the tunnel: one step left, not 6 right
        self.assertEqual(s.heading, Direction.LEFT)
        self.assertEqual(s.maze_state(1.4).direction, Direction.LEFT)

    def test_late_pellet_event_consumed_at_player(self):
        """The snake lesson: the tick and the pellet event of one step arrive ms apart, in either order."""
        s = MazeDirectState()
        s.feed(small_level(), 1.0)
        s.feed(tick(2, 1, pelletsEaten=0), 1.2)                          # tick first ...
        self.assertNotIn((2, 1), s.maze_state(1.2).pellets)
        s.feed({"event": "maze:pelletEaten", "x": 2, "y": 1, "type": "normal", "value": 10}, 1.203)   # ... event late
        self.assertTrue(s.synced)
        s.feed({"event": "maze:pelletEaten", "x": 3, "y": 1, "type": "normal", "value": 10}, 1.357)   # event first
        s.feed(tick(3, 1, pelletsEaten=2), 1.36)
        self.assertNotIn((3, 1), s.maze_state(1.36).pellets)
        self.assertTrue(s.synced, s.sync_reason)
        self.assertEqual(s.dots_since_spawn, 2)

    def test_missed_pellet_event_unsyncs_until_next_level(self):
        s = MazeDirectState()
        s.feed(small_level(), 1.0)
        s.feed(tick(1, 1, pelletsEaten=0), 1.2)
        for i, at in enumerate((1.36, 1.52, 1.68, 1.84)):
            s.feed(tick(1, 1, pelletsEaten=3 + i), at)       # the server ate dots we never heard of
        self.assertFalse(s.synced)
        self.assertIsNone(ScriptMazeTracker(s).observe(None, 1.9).state)
        s.feed(small_level(level=2), 3.0)
        self.assertTrue(s.synced)

    def test_time_left_lives_and_level_end(self):
        s = MazeDirectState()
        s.feed(small_level(), 1.0)
        s.feed({"event": "maze:levelStarted", "startTime": 1}, 1.1)
        s.feed(tick(1, 1, timeRemaining=50000), 2.0)
        self.assertAlmostEqual(s.time_left_s(2.5), 49.5)
        s.feed({"event": "maze:playerCaught", "lives": 2}, 2.1)
        self.assertEqual(s.lives, 2)
        s.feed({"event": "maze:levelEnded", "nextLevel": 2, "totalScore": 500}, 3.0)
        self.assertEqual((s.phase, s.level, s.total_score), ("ended", 2, 500))
        s.feed({"event": "maze:levelEnded", "totalScore": 900, "reason": "caught"}, 9.0)
        self.assertEqual(s.phase, "over")

    def test_malformed_messages_do_not_raise(self):
        s = MazeDirectState()
        for m in ({"event": "maze:tick", "player": "x"}, {"event": "maze:levelPrepared", "walls": 5},
                  {"event": "maze:pelletEaten"}, {"event": "maze:somethingNew"}, "junk", {"no": "event"}):
            s.feed(m, 1.0)
        self.assertEqual(s.unknown_events.get("maze:somethingNew"), 1)
        self.assertIsNone(ScriptMazeTracker(s).observe(None, 1.0).state)


# ------------------------------------------------------------------------------------------------- session
def make_session(**kw):
    src, io, clock = FakeSource(), FakeIO(), Clock()
    kw.setdefault("sleep", lambda s: setattr(clock, "t", clock.t + s))
    sess = MazeScriptSession(src, io, clock=clock, **kw)
    return sess, src, io, clock


class TestSession(unittest.TestCase):


    def test_tick_seeded_from_level_config(self):
        sess, src, io, clock = make_session()
        sess.handle(Event(clock.t, False, small_level()))
        sess.handle(Event(clock.t, False, {"event": "maze:levelStarted"}))
        clock.t += 0.16
        sess.handle(Event(clock.t, False, tick(1, 1, [{"id": 0, "x": 5, "y": 3}])))
        sess.decide()
        self.assertEqual(sess.ctrl.current.timing.tick_ms, 160.0)
        self.assertEqual(sess.ctrl.current.timing.delay_ms, maze_bot.SCRIPT_INPUT_DELAY_MS)
        self.assertEqual(sess.ctrl.current.timing.horizon, 0)    # a key now acts on the next tick: no lead

    def test_no_decision_on_events_between_ticks(self):
        sess, src, io, clock = make_session()
        sess.handle(Event(clock.t, False, small_level()))
        sess.handle(Event(clock.t, False, {"event": "maze:levelStarted"}))
        sess.handle(Event(clock.t, False, {"event": "maze:pelletEaten", "x": 2, "y": 1, "type": "normal"}))
        self.assertIsNone(sess.decide())
        self.assertEqual(sess.decisions, 0)

    def test_stale_tick_gets_no_key(self):
        sess, src, io, clock = make_session()
        sess.handle(Event(clock.t, False, small_level()))
        sess.handle(Event(clock.t, False, {"event": "maze:levelStarted"}))
        clock.t += 0.16
        sess.handle(Event(clock.t, False, tick(1, 1, [{"id": 0, "x": 5, "y": 3}])))
        clock.t += 0.5                   # the loop was stuck: this tick is old news
        sess.decide()
        self.assertEqual(io.taps, [])


    def test_prekey_once_per_level(self):
        sess, src, io, clock = make_session()
        sess.handle(Event(clock.t, False, small_level()))
        self.assertIsNone(sess.prekey_tick())
        clock.t += 0.6
        plan = sess.prekey_tick()
        self.assertIsNotNone(plan)
        self.assertEqual(len(io.taps), 1)
        clock.t += 0.3
        self.assertIsNone(sess.prekey_tick())
        self.assertEqual(len(io.taps), 1)
        self.assertIn(io.taps[0], (Direction.RIGHT, Direction.DOWN))   # open moves from (1, 1)

    def test_game_over_arms_restart_and_new_game_disarms(self):
        r = FakeRestarter()
        sess, src, io, clock = make_session(restarter=r)
        sess.handle(Event(clock.t, False, small_level()))
        sess.handle(Event(clock.t, False, {"event": "maze:levelEnded", "totalScore": 70, "reason": "caught"}))
        self.assertEqual(r.log[-1], ("over", False))
        self.assertEqual(sess.rounds[-1][1], 70)
        sess.handle(Event(clock.t + 6, False, small_level()))
        self.assertEqual(r.log[-1], ("prepared",))

    def test_auto_switch_to_snake(self):
        sess, src, io, clock = make_session(auto=True)
        src.push(clock.t, {"event": "levelPrepared", "level": 1})
        out = sess.play(threading.Event())
        self.assertEqual((out.kind, out.game), ("switch", "flow"))


class TestFallback(unittest.TestCase):
    def test_feed_drop_in_running_level(self):
        sess, src, io, clock = make_session()
        sess.handle(Event(clock.t, False, small_level()))
        sess.handle(Event(clock.t, False, {"event": "maze:levelStarted"}))
        sess.handle(Event(clock.t + 0.16, False, tick(1, 1)))
        clock.t += 0.5
        self.assertIsNone(sess.health())
        clock.t += 1.0
        self.assertIn("no game ticks", sess.health())
        out = sess.play(threading.Event())
        self.assertEqual(out.kind, "fallback")

    def test_hidden_page_is_not_a_drop(self):
        sess, src, io, clock = make_session()
        sess.handle(Event(clock.t, False, small_level()))
        sess.handle(Event(clock.t, False, {"event": "maze:levelStarted"}))
        sess.handle(Event(clock.t + 0.16, False, tick(1, 1)))
        src.meta["vis"] = "hidden"
        clock.t += 3.0
        self.assertIsNone(sess.health())

    def test_no_extension_at_start(self):
        sess, src, io, clock = make_session()
        src.clients, src.frames = 0, 0
        clock.t += 9.0
        self.assertEqual(sess.health(), "the extension is not connected")

    def test_unsynced_level(self):
        sess, src, io, clock = make_session()
        sess.handle(Event(clock.t, False, small_level()))
        sess.handle(Event(clock.t, False, {"event": "maze:levelStarted"}))
        for i in range(5):
            clock.t += 0.16
            sess.handle(Event(clock.t, False, tick(1, 1, pelletsEaten=0 if i == 0 else 5 + i)))
        clock.t += 0.1
        self.assertIsNone(sess.health())              # a short grace first
        clock.t += 0.5
        self.assertIn("out of sync", sess.health())

    def test_vision_fallback_and_resume(self):
        """run_maze_script: feed drops -> vision(resume) runs while the socket is still read in the background ->
        a new level in sync hands back to script play."""
        src, io, clock = FakeSource(), FakeIO(), time.monotonic
        cancel = threading.Event()
        calls = []

        def vision(resume):
            calls.append(resume)
            t0 = time.monotonic()
            src.push(time.monotonic(), small_level(level=2))
            src.push(time.monotonic(), {"event": "maze:levelStarted"})
            for i in range(4):
                src.push(time.monotonic(), tick(1, 1))
            while time.monotonic() - t0 < 3.0:
                if resume():
                    cancel.set()          # end the test after the hand-back
                    return maze_bot.RESUME_REASON
                time.sleep(0.01)
            return "vision timed out"

        src.push(time.monotonic(), small_level())
        src.push(time.monotonic(), {"event": "maze:levelStarted"})
        src.push(time.monotonic() - 5.0, tick(1, 1))          # an old tick and then silence: the feed dropped
        said = []
        out = run_maze_script(True, "extension", cancel, said.append, built=(src, io), record=False,
                              vision=vision, restarter=FakeRestarter())
        self.assertEqual(len(calls), 1)
        self.assertEqual(out.kind, "stop")
        self.assertTrue(any("playing by vision" in s for s in said), said)
        self.assertTrue(any("back" in s for s in said), said)

    def test_port_busy_plays_vision(self):
        busy = BridgeSource(port=0)
        try:
            ran = []
            # BridgeSource on a busy port raises OSError inside run_maze_script: vision plays instead
            import arena_bot.direct.sources as sources
            old = sources.BRIDGE_PORT
            sources.BRIDGE_PORT = busy.port
            cancel = threading.Event()
            guard = threading.Timer(3.0, cancel.set)    # if the patch ever failed: stop within 3 s, fake keys only
            guard.start()
            try:
                out = run_maze_script(False, "extension", cancel, lambda s: None, make_io=FakeIO,
                                      vision=lambda resume: ran.append(resume) or "Stopped", record=False)
            finally:
                guard.cancel()
                sources.BRIDGE_PORT = old
            self.assertEqual(ran, [None])
            self.assertEqual(out.kind, "stop")
        finally:
            busy.close()


# ------------------------------------------------------------------------------------------------- restart / app
class TestRestartAndSettings(unittest.TestCase):
    def test_lost_game_card_with_button_is_not_no_attempts(self):
        """Every lost game's card title is "Ai rămas fără încercări..." (both clients): with the restart button
        shown the bot clicks it instead of stopping."""
        io = FakeIO()
        meta = {"btn": {"t": "Începe din nou", "x": 300, "y": 400, "w": 160, "h": 44, "iw": 1200, "ih": 800,
                        "dpr": 2, "at": 1}, "card": "noattempts"}
        r = ScriptRestart(io, None, meta=lambda: meta, window_rect=lambda _io: (0, 0, 1200, 880), game="maze",
                          clock=lambda: 0.0)
        self.assertEqual(r.auto.game, "maze")
        r.round_over(0.0)
        r.tick(now=2.0)
        meta["btn"] = dict(meta["btn"], at=2)
        msg = r.tick(now=3.0)
        self.assertEqual(len(io.clicks), 1, msg)
        # no button with it: really no attempts left
        r2 = ScriptRestart(io, None, meta=lambda: {"btn": 0, "card": "noattempts"}, game="maze",
                           window_rect=lambda _io: (0, 0, 1200, 880))
        r2.round_over(0.0)
        self.assertIn("No attempts", r2.tick(now=2.0))

    def test_source_per_game(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "settings.json")
            self.assertEqual(appinfo.remembered_source(p, game="maze"), "vision")
            appinfo.remember_source("script", p)                       # Snake's old key
            self.assertEqual(appinfo.remembered_source(p, game="flow"), "script")
            self.assertEqual(appinfo.remembered_source(p, game="maze"), "vision")
            appinfo.remember_source("script", p, game="maze")
            self.assertEqual(appinfo.remembered_source(p, game="maze"), "script")
            self.assertFalse(appinfo.maze_capture_enabled(p))          # opt-in
            appinfo.save_settings({"maze_capture": True}, p)
            self.assertEqual(appinfo.maze_capture_enabled(p), appinfo.script_supported())
        self.assertEqual(appinfo.effective_source("script", "maze"), "script")

    def test_passive_capture_records_maze_frames(self):
        with tempfile.TemporaryDirectory() as d:
            cap = PassiveCapture.start(port=0, directory=__import__("pathlib").Path(d))
            self.assertIsNotNone(cap)
            try:
                conn = wsproto.client_connect("127.0.0.1", cap.source.port, "/arena-direct",
                                              origin="chrome-extension://abcdefghijklmnop")
                for m in (small_level(), tick(1, 1)):
                    conn.send_text(json.dumps({"k": "in", "u": "wss://prod-iqos-club-arena.gft-dev.ro",
                                               "t": time.time() * 1000, "d": json.dumps(m)}))
                t0 = time.monotonic()
                while cap.frames < 2 and time.monotonic() - t0 < 3.0:
                    time.sleep(0.02)
                conn.close()
            finally:
                cap.stop()
            self.assertEqual(cap.frames, 2)
            self.assertEqual(cap.state.phase, "running")
            files = os.listdir(d)
            self.assertEqual(len(files), 1)
            with open(os.path.join(d, files[0])) as f:
                lines = [json.loads(x) for x in f]
            self.assertEqual([x["msg"]["event"] for x in lines], ["maze:levelPrepared", "maze:tick"])


if __name__ == "__main__":
    unittest.main()
