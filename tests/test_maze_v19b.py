"""maze-v19b: Maze input timing and the vision blind spot.

1. Script mode: keys only inside the on-time window after a tick (SEND_WINDOW_V19B), late ticks rolled back
   (LATE_TICK_V19B, TickPhase).
2. Vision blind spot at the top / bottom centre: dead reckoning of the hidden player (iqos_maze BLIND_DR_V19B), the
   controller's turn hint and no guessed keys while blind (Controller.BLIND_V19B), flames kept alive under a label or
   score popup (Controller.FLAME_HOLD_V19B).
3. Faster retry at a visible wall stop (Controller.FAST_RETRY_V19B).

Every input path is a fake: no bridge, no port 47811, no native key or mouse sender, no Qt, no planner sims.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot.direct import maze_bot  # noqa: E402
from arena_bot.direct.maze_bot import MazeScriptSession, TickPhase  # noqa: E402
from arena_bot.direct.sources import Event  # noqa: E402
from arena_bot.model import Direction  # noqa: E402

from tests.test_maze_script import FakeIO, make_session, small_level, tick  # noqa: E402


def _assert_fake(sess):
    assert isinstance(sess.io, FakeIO), "maze-v19b tests use fake keys only"


# ------------------------------------------------------------------------------------------- 1. Script timing
class TestTickPhase(unittest.TestCase):
    def test_envelope_and_next_arrival(self):
        p = TickPhase(window=8)
        self.assertIsNone(p.next_earliest())
        for i, late in enumerate([0.010, 0.002, 0.030, 0.000, 0.012]):
            p.tick(100 + i, 50.0 + i * 0.16 + late, 0.16)
        # envelope = the earliest arrival (index 103, 0 ms late): next (105) earliest = 50.0 + 5 * 0.16
        self.assertAlmostEqual(p.next_earliest(), 50.0 + 5 * 0.16, places=6)
        self.assertAlmostEqual(p.delay(), 0.012, places=6)

    def test_new_level_resets(self):
        p = TickPhase()
        for i in range(5):
            p.tick(200 + i, 10.0 + i * 0.16, 0.16)
        p.tick(1, 30.0, 0.15)                       # tickIndex restarts on a new level
        self.assertAlmostEqual(p.next_earliest(), 30.15, places=6)
        self.assertEqual(p.delay(), 0.0)


def started(sess, clock, tick_ms=160):
    sess.handle(Event(clock.t, False, small_level(levelConfig={"cols": 7, "rows": 5, "tick_ms": tick_ms})))
    sess.handle(Event(clock.t, False, {"event": "maze:levelStarted"}))


class TestScriptSendWindow(unittest.TestCase):
    def setUp(self):                        # the v19b path: v22's pilot has its own window (test_maze_v22.py)
        old = MazeScriptSession.EXACT_V22
        MazeScriptSession.EXACT_V22 = False
        self.addCleanup(setattr, MazeScriptSession, "EXACT_V22", old)

    def one_tick(self, delay_s, **kw):
        sess, src, io, clock = make_session(**kw)
        _assert_fake(sess)
        started(sess, clock)
        clock.t += 0.16
        sess.handle(Event(clock.t, False, tick(1, 1, [{"id": 0, "x": 5, "y": 3}], tickIndex=1)))
        clock.t += delay_s                  # decision + tap time after the tick arrived
        sess.decide()
        return sess, io

    def test_key_inside_the_window(self):
        sess, io = self.one_tick(0.030)
        self.assertEqual(len(io.taps), 1)
        self.assertEqual(sess.stale_skipped, 0)

    def test_no_key_past_the_window(self):
        # 60 ms after a 160 ms tick: v19.13 sent it (0.75 tick = 120 ms) and it acted a tick late
        sess, io = self.one_tick(0.060)
        self.assertEqual(io.taps, [])
        self.assertEqual(sess.stale_skipped, 1)
        old, old_io = self.one_tick(0.060)
        self.assertEqual(old_io.taps, [])

    def test_switch_off_is_v1913(self):
        saved = MazeScriptSession.SEND_WINDOW_V19B, MazeScriptSession.LATE_TICK_V19B
        MazeScriptSession.SEND_WINDOW_V19B = MazeScriptSession.LATE_TICK_V19B = False
        try:
            sess, io = self.one_tick(0.060)
            self.assertEqual(len(io.taps), 1)
            sess, io = self.one_tick(0.130)
            self.assertEqual(io.taps, [])
        finally:
            MazeScriptSession.SEND_WINDOW_V19B, MazeScriptSession.LATE_TICK_V19B = saved

    def test_throttle_wait_never_crosses_the_window(self):
        slept = []
        sess, src, io, clock = make_session()
        sess.sleep = lambda s: (slept.append(s), setattr(clock, "t", clock.t + s))
        started(sess, clock)
        clock.t += 0.16
        sess.handle(Event(clock.t, False, tick(1, 1, [{"id": 0, "x": 5, "y": 3}], tickIndex=1)))
        clock.t += 0.020
        sess.last_tap = (clock.t - 0.020, Direction.LEFT)       # 20 ms ago: 50 ms throttle wait > 48 ms window
        sess.decide()
        self.assertEqual(io.taps, [])
        self.assertEqual(slept, [])
        self.assertEqual(sess.deferred, 1)
        # a short wait that stays inside the window is still taken
        sess2, src2, io2, clock2 = make_session()
        slept2 = []
        sess2.sleep = lambda s: (slept2.append(s), setattr(clock2, "t", clock2.t + s))
        started(sess2, clock2)
        clock2.t += 0.16
        sess2.handle(Event(clock2.t, False, tick(1, 1, [{"id": 0, "x": 5, "y": 3}], tickIndex=1)))
        clock2.t += 0.010
        sess2.last_tap = (clock2.t - 0.060, Direction.LEFT)     # 12 ms wait, ends 22 ms after the tick
        sess2.decide()
        self.assertEqual(len(io2.taps), 1)
        self.assertEqual(len(slept2), 1)


class TestLateTick(unittest.TestCase):
    def setUp(self):                        # the v19b path: v22's pilot has its own window (test_maze_v22.py)
        old = MazeScriptSession.EXACT_V22
        MazeScriptSession.EXACT_V22 = False
        self.addCleanup(setattr, MazeScriptSession, "EXACT_V22", old)

    def test_deadline_from_the_envelope(self):
        sess, src, io, clock = make_session()
        started(sess, clock)
        for i in range(1, 6):
            sess.handle(Event(100.0 + i * 0.16, False, tick(1, 1, tickIndex=i)))
        at = 100.0 + 6 * 0.16 + 0.075                     # tick 6 arrives 75 ms late
        sess.handle(Event(at, False, tick(1, 1, tickIndex=6)))
        dl, late = sess.send_deadline(at, 0.16)
        self.assertTrue(late)
        self.assertAlmostEqual(dl, 100.0 + 7 * 0.16 - MazeScriptSession.ONTIME_MARGIN_S, places=6)
        self.assertLess(dl, at + 0.016)                     # even a 16 ms decision would act a tick late
        # an on-time tick keeps the plain window
        at2 = 100.0 + 7 * 0.16 + 0.002
        sess.handle(Event(at2, False, tick(1, 1, tickIndex=7)))
        dl2, late2 = sess.send_deadline(at2, 0.16)
        self.assertFalse(late2)
        self.assertAlmostEqual(dl2, at2 + 0.3 * 0.16, places=6)

    def test_late_tick_rolled_back_never_twice_in_a_row(self):
        sess, src, io, clock = make_session()
        started(sess, clock)
        for i in range(1, 6):
            sess.handle(Event(100.0 + i * 0.16, False, tick(1, 1, tickIndex=i)))
        sess._late_index = 6
        at = 100.0 + 7 * 0.16 + 0.080
        sess.handle(Event(at, False, tick(1, 1, tickIndex=7)))
        dl, late = sess.send_deadline(at, 0.16)
        self.assertFalse(late)                              # the previous tick was already rolled back
        sess._late_index = 5
        dl, late = sess.send_deadline(at, 0.16)
        self.assertTrue(late)

    def test_rollback_counts_and_note(self):
        notes = []

        class Rec:
            def event(self, ev):
                pass

            def key(self, *a):
                pass

            def note(self, at, what, **f):
                notes.append(what)
        sess, src, io, clock = make_session(recorder=Rec())
        started(sess, clock)
        for i in range(1, 6):
            sess.handle(Event(clock.t + i * 0.16, False, tick(1, 1, [{"id": 0, "x": 5, "y": 3}], tickIndex=i)))
        at = clock.t + 6 * 0.16 + 0.07
        sess.handle(Event(at, False, tick(1, 1, [{"id": 0, "x": 5, "y": 3}], tickIndex=6)))
        clock.t = at + 0.016
        sess.decide()
        self.assertEqual(io.taps, [])
        self.assertEqual(sess.late_deferred, 1)
        self.assertIn("maze_late_tick", notes)


# ------------------------------------------------------------------------------------------- 2. blind spot
from types import SimpleNamespace  # noqa: E402

from arena_bot.controller import Controller  # noqa: E402
from arena_bot.iqos_maze import IQOSMazeTracker, blind_walk  # noqa: E402
from arena_bot.maze import MazeState  # noqa: E402
from arena_bot.maze_motion import MotionMazeState, MotionTrack  # noqa: E402
from arena_bot.maze_timing import MazeInputTiming  # noqa: E402

# a live level 1: the "+3020" popup stop at (11,13)
L1_1602 = ["111111111111111111111", "100000000000001000001", "101111111011101011101", "101000001000101000101",
           "101010101010101010101", "101010100010101010001", "101010111110101011101", "000000000000000000000",
           "101110101011111110101", "101000000010000000101", "101010111110111111101", "101000100010100000101",
           "101111101010101110101", "100000001000100000001", "111111111111111111111"]
W, H = 21, 15
WALLS = frozenset((x, y) for y, row in enumerate(L1_1602) for x, ch in enumerate(row) if ch == "1")
POPUP = frozenset((x, y) for x in range(7, 14) for y in (13, 14))    # toast at bottom centre + its side band


def passable(x, y):
    return 0 <= y < H and (x % W, y) not in WALLS


def neighbor(c, d):
    dx, dy = d.delta
    return ((c[0] + dx) % W, c[1] + dy)


class TestBlindWalk(unittest.TestCase):
    def test_straight_to_the_wall(self):
        cell, d, n = blind_walk((9, 13), Direction.RIGHT, 0.08, 0.17, 2.0, [], passable, neighbor, POPUP)
        self.assertEqual((cell, n), ((11, 13), 2))         # (12,13) is a wall: it stops there
        cell, d, n = blind_walk((9, 13), Direction.RIGHT, 0.08, 0.17, 0.05, [], passable, neighbor, POPUP)
        self.assertEqual(cell, (9, 13))                      # no cell change yet

    def test_the_16_02_stop(self):
        """Last seen at (9,13) moving DOWN (blocked); the bot's RIGHT key acts ~0.03 s later: it runs to (11,13).
        kept it at (9,13) for 1.3 s and the watchdog guessed UP."""
        hints = [(Direction.RIGHT, 0.03)]
        cell, d, n = blind_walk((9, 13), Direction.DOWN, 0.08, 0.17, 0.5, hints, passable, neighbor, POPUP)
        self.assertEqual((cell, d), ((11, 13), Direction.RIGHT))

    def test_buffered_key_waits_for_a_legal_cell(self):
        # right along row 13 from (14,13) with an early UP key: (14..16,12) are walls, (17,12) is open, so the
        # game keeps UP buffered and turns at (17,13) (85 of 85 such keys in the capture)
        cover = frozenset((x, 13) for x in range(13, 20)) | {(17, 12), (17, 11)}
        hints = [(Direction.UP, 0.0)]
        cell, d, n = blind_walk((14, 13), Direction.RIGHT, 0.08, 0.17, 0.45, hints, passable, neighbor, cover)
        self.assertEqual((cell, d), ((17, 13), Direction.RIGHT))
        cell, d, n = blind_walk((14, 13), Direction.RIGHT, 0.08, 0.17, 0.65, hints, passable, neighbor, cover)
        self.assertEqual((cell, d), ((17, 12), Direction.UP))

    def test_newest_key_wins(self):
        hints = [(Direction.UP, 0.0), (Direction.RIGHT, 0.05)]
        cell, d, n = blind_walk((9, 13), Direction.LEFT, 0.08, 0.17, 0.5, hints, passable, neighbor, POPUP)
        self.assertEqual((cell, d), ((11, 13), Direction.RIGHT))

    def test_coming_into_view_unseen_is_not_found(self):
        hints = [(Direction.UP, 0.0)]
        # from (11,13) UP leads to (11,12), outside the popup cover: in view one cell time later -> None
        self.assertIsNotNone(blind_walk((11, 13), Direction.RIGHT, 0.08, 0.17, 0.2, hints, passable, neighbor, POPUP))
        self.assertIsNone(blind_walk((11, 13), Direction.RIGHT, 0.08, 0.17, 0.5, hints, passable, neighbor, POPUP))


class TestHiddenPlayerV19b(unittest.TestCase):
    def tracker(self, pos=(9.0, 13.0), direction=Direction.DOWN, seen=10.0):
        t = IQOSMazeTracker()
        t.wrap = True
        t._player_pos, t._player_ts, t._direction = pos, seen, direction
        t._hidden_since = None
        return t

    def test_estimate_follows_the_key(self):
        t = self.tracker()
        t.set_motion_hint(Direction.RIGHT, 10.03, 0.17)
        cells = []
        for k in range(1, 9):
            sp = t._hidden_player_v19b(POPUP, passable, 10.0 + 0.06 * k, W, H)
            cells.append((int(sp.center[0]), int(sp.center[1])))
        self.assertEqual(cells[0], (9, 13))
        self.assertEqual(cells[-1], (11, 13))
        self.assertIn((10, 13), cells)

    def test_repeat_of_the_same_key_keeps_the_first_time(self):
        t = self.tracker()
        t.set_motion_hint(Direction.RIGHT, 10.03, 0.17)
        t.set_motion_hint(Direction.RIGHT, 10.20, 0.17)
        self.assertEqual(t._turn_hints, [(Direction.RIGHT, 10.03)])
        t.set_motion_hint(Direction.UP, 10.25, 0.17)
        self.assertEqual(len(t._turn_hints), 2)

    def test_switch_off_is_rt6(self):
        t = self.tracker()
        t.set_motion_hint(Direction.RIGHT, 10.03, 0.17)
        saved = IQOSMazeTracker.BLIND_DR_V19B
        IQOSMazeTracker.BLIND_DR_V19B = False
        try:
            sp = t._hidden_player(POPUP, passable, 10.5, W, H)
            self.assertEqual((int(sp.center[0]), int(sp.center[1])), (9, 13))   # heading DOWN, wall stop
        finally:
            IQOSMazeTracker.BLIND_DR_V19B = saved

    def test_far_from_the_cover_is_not_estimated(self):
        t = self.tracker(pos=(1.0, 5.0), direction=Direction.UP)
        self.assertIsNone(t._hidden_player_v19b(POPUP, passable, 10.2, W, H))

    def test_big_cover_is_a_dialog_not_a_label(self):
        t = self.tracker()
        big = frozenset((x, y) for x in range(W) for y in range(H))
        self.assertIsNone(t._hidden_player_v19b(big, passable, 10.2, W, H))


class FakeTracker:
    def __init__(self):
        self.hints = []
        self.last_player_estimated = False
        self.last_covered_cells = frozenset()

    def set_motion_hint(self, d, act, cell_s):
        self.hints.append((d, act, cell_s))

    def observe(self, frame, timestamp=None):
        raise AssertionError("not used")

    def reset(self):
        pass


def maze_ctrl(tracker=None, delay=290.0, tick=160.0):
    c = Controller(None, kind="maze", tracker=tracker or FakeTracker(), input_delay_ms=delay)
    c.timing.seed_tick(tick)
    return c


class TestControllerBlind(unittest.TestCase):
    def test_key_sent_becomes_a_motion_hint(self):
        trk = FakeTracker()
        c = maze_ctrl(trk)
        c.state = MazeState(W, H, (9, 12), walls=WALLS, wrap=True)
        c.command_sent(Direction.RIGHT, now=20.0)
        self.assertEqual(len(trk.hints), 1)
        d, act, cell_s = trk.hints[0]
        self.assertIs(d, Direction.RIGHT)
        self.assertAlmostEqual(act, 20.0 + (290.0 - 0.5 * 160.0) / 1000.0)
        self.assertAlmostEqual(cell_s, 0.16)
        saved = Controller.BLIND_V19B
        Controller.BLIND_V19B = False
        try:
            c.command_sent(Direction.UP, now=21.0)
            self.assertEqual(len(trk.hints), 1)
        finally:
            Controller.BLIND_V19B = saved

    def test_no_timing_samples_from_an_estimate(self):
        t = MazeInputTiming(290.0)
        t.seed_tick(160.0)
        s0 = MazeState(W, H, (1, 13), walls=WALLS, wrap=True)
        t.observe(s0, 1.0)
        t.observe(MazeState(W, H, (2, 13), walls=WALLS, wrap=True), 1.16)
        before = list(t._tick_samples)
        t.no_learn = True
        t.observe(MazeState(W, H, (3, 13), walls=WALLS, wrap=True), 1.40)
        self.assertEqual(list(t._tick_samples), before)       # still the 160 ms seed
        self.assertTrue(t.tick_seeded)
        t.no_learn = False
        t.observe(MazeState(W, H, (4, 13), walls=WALLS, wrap=True), 1.57)
        self.assertFalse(t.tick_seeded)
        self.assertAlmostEqual(t.tick_ms, 170.0, places=3)

    def watchdog_case(self, blind):
        c = maze_ctrl()
        st = MazeState(W, H, (11, 13), walls=WALLS, wrap=True, direction=Direction.RIGHT)
        c.state = st
        c.retry_budget = 0
        c.player_since = 9.0
        c._blind_frame = blind
        c.timing = SimpleNamespace(pending_direction=Direction.RIGHT, pending_since=9.2, tick_ms=160.0,
                                   pipelined_key=None, pending_pipelined=False, heading=Direction.RIGHT,
                                   delay_samples=(290.0,), delay_ms=290.0, timed_out=lambda now: True,
                                   pending=True, clear_pending=lambda: None)
        c.maze_planner = SimpleNamespace(last_candidates=[("right", -80.0, 0, 1.0), ("up", -90.0, 0, 1.0)])
        return c._maze_timeout(st, 10.0, False)

    def test_watchdog_guess_only_when_seen(self):
        d = self.watchdog_case(blind=False)
        self.assertTrue(d.reason.startswith("Watchdog"), d.reason)
        self.assertIs(d.plan.direction, Direction.UP)
        d = self.watchdog_case(blind=True)
        self.assertIsNone(d.plan)
        self.assertIn("not acknowledged", d.reason)


def hold_state(enemies=(), player=(3, 13), tracks=(), edible=(), t=0.0):
    return MotionMazeState(width=W, height=H, player=player, walls=WALLS, enemies=frozenset(enemies), wrap=True,
                           timestamp=t, motion_tracks=tuple(tracks), edible_enemies=frozenset(edible))


class TestFlameHold(unittest.TestCase):
    def ctrl(self, cover=POPUP):
        trk = FakeTracker()
        trk.last_covered_cells = cover
        return maze_ctrl(trk, tick=160.0)

    def test_flame_under_the_popup_stays_and_moves_on(self):
        """16:02 L3 +4.5 s: a flame heading left vanished under "+250"; the bot ran into it."""
        c = self.ctrl()
        tr = MotionTrack(frozenset({(11, 13)}), (11, 13), Direction.LEFT, frozenset())
        c._flame_hold(hold_state({(11, 13)}, tracks=[tr]), 10.0)
        s1 = c._flame_hold(hold_state(), 10.06)
        self.assertEqual(s1.enemies, frozenset({(11, 13)}))
        s2 = c._flame_hold(hold_state(), 10.40)                # 2 cells at 1.1 x 160 ms
        self.assertEqual(s2.enemies, frozenset({(9, 13)}))
        s3 = c._flame_hold(hold_state(), 11.10)                # older than FLAME_HOLD_S
        self.assertEqual(s3.enemies, frozenset())

    def test_seen_again_or_edible_flicker_is_no_ghost(self):
        c = self.ctrl()
        tr = MotionTrack(frozenset({(11, 13)}), (11, 13), Direction.LEFT, frozenset())
        c._flame_hold(hold_state({(11, 13)}, tracks=[tr]), 10.0)
        s = c._flame_hold(hold_state(edible={(11, 13)}), 10.06)  # an edible flame flickering: still drawn
        self.assertEqual(s.enemies, frozenset())
        c = self.ctrl()
        c._flame_hold(hold_state({(11, 13)}, tracks=[tr]), 10.0)
        c._flame_hold(hold_state(), 10.06)
        s = c._flame_hold(hold_state({(9, 12)}), 10.2)         # back in view near it: the real one rules
        self.assertEqual(s.enemies, frozenset({(9, 12)}))

    def test_only_next_to_the_label_or_popup(self):
        c = self.ctrl()
        c._flame_hold(hold_state({(1, 5)}), 10.0)
        s = c._flame_hold(hold_state(), 10.06)
        self.assertEqual(s.enemies, frozenset())
        c = self.ctrl(cover=frozenset())                       # script mode / no label: never
        c._flame_hold(hold_state({(11, 13)}), 10.0)
        self.assertEqual(c._flame_hold(hold_state(), 10.06).enemies, frozenset())


# ------------------------------------------------------------------------------------------- 3. fast retry
class TestFastRetry(unittest.TestCase):
    def case(self, now=10.36, since=10.11, retry_budget=1, blind=False, follow=None, switch=True):
        c = maze_ctrl()
        st = MazeState(W, H, (11, 13), walls=WALLS, wrap=True, direction=Direction.RIGHT)  # (12,13) is a wall
        c.state = st
        c.retry_budget = retry_budget
        c.player_since = since
        c._blind_frame = blind
        c.timing = SimpleNamespace(pending_direction=Direction.UP, pending_since=10.0, tick_ms=160.0,
                                   pipelined_key=follow, pending_pipelined=follow is not None,
                                   heading=Direction.RIGHT, delay_samples=(270.0, 290.0, 310.0), delay_ms=290.0)
        saved = Controller.FAST_RETRY_V19B
        Controller.FAST_RETRY_V19B = switch
        try:
            return c._pending_lost(st, now)
        finally:
            Controller.FAST_RETRY_V19B = saved

    def test_stopped_at_the_wall_one_tick_plus_50ms(self):
        self.assertTrue(self.case())                           # v19.13 bound: 0.31 + 0.16 + 0.05 = 0.52 s
        self.assertFalse(self.case(switch=False))
        self.assertTrue(self.case(now=10.53, switch=False))

    def test_not_too_early(self):
        self.assertFalse(self.case(since=10.2))                # at the wall only 0.16 s
        self.assertFalse(self.case(now=10.33, since=10.0))     # key 0.33 s old < delay + 50 ms

    def test_only_the_first_retry_and_not_blind(self):
        self.assertFalse(self.case(retry_budget=0))           # the watchdog keeps the full bound
        self.assertFalse(self.case(blind=True))
        self.assertFalse(self.case(follow=(Direction.LEFT, 10.1, (11, 13))))


class TestBlindThroughTheController(unittest.TestCase):
    def test_estimated_frames_plan_but_teach_nothing(self):
        from arena_bot.maze import MazeObservation
        trk = FakeTracker()
        c = maze_ctrl(trk)
        pellets = frozenset({(x, 7) for x in range(1, 20)})
        cells = [(9, 13), (10, 13), (11, 13)]
        decisions = []
        for k, cell in enumerate(cells):
            trk.last_player_estimated = k > 0                  # first frame seen, then the popup hides it
            st = MazeState(W, H, cell, pellets=pellets, walls=WALLS, wrap=True, direction=Direction.RIGHT,
                           timestamp=10.0 + 0.17 * k)
            decisions.append(c._process_observation(MazeObservation(st, "ok"), 10.0 + 0.17 * k))
        self.assertTrue(c._blind_active())
        self.assertEqual(getattr(c, "blind_frames", 0), 2)
        self.assertTrue(c.timing.tick_seeded)                  # no tick sample from the estimated moves
        self.assertEqual(c.state.player, (11, 13))
        self.assertTrue(all(d is not None for d in decisions))


class TestHiddenPlayerInView(unittest.TestCase):
    def test_standing_in_view_unseen_is_not_found(self):
        t = IQOSMazeTracker()
        t.wrap = True
        t._player_pos, t._player_ts, t._direction = (6.0, 13.0), 10.0, Direction.UP   # (6,12) wall: standing
        t._hidden_since = None
        cover = frozenset({(7, 13), (8, 13)})
        self.assertIsNotNone(t._hidden_player_v19b(cover, passable, 10.1, W, H))      # may be half under it
        self.assertIsNone(t._hidden_player_v19b(cover, passable, 10.5, W, H))
